"""Gagan's voice as an HTTP API on Modal.

  MODAL_PROFILE=gagan modal deploy modal/api.py
  MODAL_PROFILE=gagan modal run modal/api.py --text "Hello there." --out hello.wav   # test without HTTP

  curl -X POST "$URL" -H "Modal-Key: $KEY" -H "Modal-Secret: $SECRET" \
       -H "Content-Type: application/json" -d '{"text": "So, um, hi."}' -o out.wav

Body: {"text": str, "variant": "1000" (default) | "1500", "wps": 3.2 (0 = model's own pace), "seed": int}
Returns a 48 kHz mono wav. The endpoint needs a Modal proxy auth token (Modal-Key / Modal-Secret headers).
The container sleeps after 5 idle minutes, so the first call after that takes extra time.
"""
import io
import os
import pathlib
import subprocess
import sys
import tempfile

import modal

ROOT = pathlib.Path(__file__).resolve().parent.parent
VOXCPM_COMMIT = "300e4260b509066151d623dc9c0aa922cf82232b"
REPOS = {"1000": "Eunice-Labs/gagan-voice-voxcpm2-1000",   # default: run 2, step 1000
         "1500": "Eunice-Labs/gagan-voice-voxcpm2-1500"}   # run 3, step 1500
GPU = os.environ.get("GPU", "L4")
V = "/vol"
vol = modal.Volume.from_name("voice-finetune")

image = (modal.Image.debian_slim(python_version="3.11").apt_install("ffmpeg", "git")
         .env({"HF_HOME": f"{V}/hf", "HF_XET_HIGH_PERFORMANCE": "1"})
         .uv_pip_install(requirements=[str(ROOT / "modal/voxcpm-requirements.txt")])
         .run_commands(f"git clone https://github.com/OpenBMB/VoxCPM.git /VoxCPM && "
                       f"git -C /VoxCPM checkout {VOXCPM_COMMIT}", "pip install --no-deps -e /VoxCPM")
         .add_local_file(ROOT / "eval/pace.py", "/app/pace.py"))
app = modal.App("gagan-voice")
MAX_CHARS = 2000


@app.cls(image=image, gpu=GPU, volumes={V: vol}, secrets=[modal.Secret.from_name("huggingface")],
         scaledown_window=300, timeout=600)
class Voice:
    @modal.enter()
    def load(self):
        from huggingface_hub import snapshot_download
        from voxcpm.core import VoxCPM
        sys.path.insert(0, "/app")
        self.lora = {k: snapshot_download(r) for k, r in REPOS.items()}
        self.model = VoxCPM.from_pretrained(f"{V}/models/VoxCPM2", load_denoiser=False, optimize=False,
                                            lora_weights_path=self.lora["1000"])
        self.variant = "1000"

    def _use(self, variant):
        if variant != self.variant:
            self.model.load_lora(self.lora[variant])
            self.variant = variant

    @modal.method()
    def speak(self, text: str, variant: str = "1000", wps: float = 3.2, seed: int = 2000) -> bytes:
        import soundfile as sf
        from pace import pace
        text = text.strip()
        if not text or len(text) > MAX_CHARS:
            raise ValueError(f"text must be 1 to {MAX_CHARS} characters")
        variant = str(variant)
        if variant not in REPOS:
            raise ValueError("variant must be '1000' or '1500'")
        self._use(variant)
        wav = self.model.generate(text=text, cfg_value=2.0, inference_timesteps=10, seed=seed)
        with tempfile.TemporaryDirectory() as d:
            raw, out = pathlib.Path(d, "raw.wav"), pathlib.Path(d, "out.wav")
            sf.write(raw, wav, self.model.tts_model.sample_rate)
            if wps:
                pace(raw, out, text, wps)
            else:
                out = raw
            return out.read_bytes()

    def _http(self, body: dict, variant: str):
        from fastapi import HTTPException
        from fastapi.responses import Response
        try:
            audio = self.speak.local(body.get("text", ""), variant,
                                     float(body.get("wps", 3.2)), int(body.get("seed", 2000)))
        except ValueError as e:
            raise HTTPException(400, str(e))
        return Response(audio, media_type="audio/wav")

    @modal.fastapi_endpoint(method="POST", requires_proxy_auth=True)
    def tts(self, body: dict):
        """Default model (run 2, step 1000), or the other via body["variant"] = "1500"."""
        return self._http(body, body.get("variant", "1000"))

    @modal.fastapi_endpoint(method="POST", requires_proxy_auth=True)
    def tts_1500(self, body: dict):
        """Always the run 3, step 1500 model."""
        return self._http(body, "1500")


@app.local_entrypoint()
def main(text: str, out: str = "out.wav", variant: str = "1000", wps: float = 3.2):
    pathlib.Path(out).write_bytes(Voice().speak.remote(text, variant, wps))
    print("wrote", out)


@app.local_entrypoint()
def takes(lines: str, out: str, seeds: str = "1,2,3,4,5,6", variant: str = "1000", wps: float = 0.0,
          prefix: str = "", first: int = 1):
    """Several takes per line: lines is a TSV of id<TAB>text; writes <out>/vid_<id>_<n>.wav.
    prefix is put in front of the text (VoxCPM2 reads a leading "(...)" as a style instruction)."""
    rows = [r.split("\t", 1) for r in pathlib.Path(lines).read_text().splitlines() if r.strip()]
    jobs = [(i, t, int(s), first + k) for i, t in rows for k, s in enumerate(seeds.split(","))]
    pathlib.Path(out).mkdir(parents=True, exist_ok=True)
    res = Voice().speak.starmap([(prefix + t, variant, wps, s) for _, t, s, _ in jobs])
    for (i, _, _, n), audio in zip(jobs, res):
        pathlib.Path(out, f"vid_{i}_{n}.wav").write_bytes(audio)
    print("wrote", len(jobs), "takes to", out)
