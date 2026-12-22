"""Run the whole experiment on Modal.

  modal run modal/app.py                  upload data, zero-shot, 4 LoRAs, bake-off, scores
  modal run modal/app.py --only zeroshot  one stage: upload, zeroshot, bakeoff, train, score
  modal volume get voice-finetune outputs ./outputs    copy results back

Everything lives in the Modal volume "voice-finetune": model weights, data, checkpoints and
samples. Delete it with `modal volume delete voice-finetune` when you are done.
"""
import os
import pathlib
import subprocess

import modal

ROOT = pathlib.Path(__file__).resolve().parent.parent
VOXCPM_COMMIT = "300e4260b509066151d623dc9c0aa922cf82232b"
GPU = os.environ.get("GPU", "L40S")       # 48 GB, enough headroom for batch 2 x 8
SIZES = ["5", "10", "20", "full"]

vol = modal.Volume.from_name("voice-finetune", create_if_missing=True)
V = "/vol"
CODE = ["eval", "gpu", "conf", "scripts"]


def with_code(image):
    for d in CODE:
        image = image.add_local_dir(ROOT / d, f"/repo/{d}")
    return image


base = modal.Image.debian_slim(python_version="3.11").apt_install("ffmpeg", "git").env(
    {"HF_HOME": f"{V}/hf", "HF_XET_HIGH_PERFORMANCE": "1"})
voxcpm_image = with_code(
    base.uv_pip_install(requirements=str(ROOT / "modal/voxcpm-requirements.txt"))
    .run_commands(f"git clone https://github.com/OpenBMB/VoxCPM.git /VoxCPM && git -C /VoxCPM checkout {VOXCPM_COMMIT}",
                  "pip install --no-deps -e /VoxCPM")
)
qwen_image = with_code(modal.Image.debian_slim(python_version="3.12").apt_install("ffmpeg", "sox")
                       .env({"HF_HOME": f"{V}/hf"}).uv_pip_install("qwen-tts", "soundfile"))
zonos_image = with_code(modal.Image.debian_slim(python_version="3.12").apt_install("ffmpeg", "git")
                        .env({"HF_HOME": f"{V}/hf"})
                        .uv_pip_install("git+https://github.com/huggingface/transformers", "zyphra-textnorm",
                                        "torch", "torchaudio", "accelerate", "soundfile", "librosa"))
app = modal.App("voice-finetune")


def sh(cmd, **env):
    """Run from a work dir laid out like the repo, with data and outputs on the volume."""
    work = pathlib.Path("/work")
    work.mkdir(exist_ok=True)
    for d in CODE:
        if not (work / d).exists():
            (work / d).symlink_to(f"/repo/{d}")
    for d in ("data", "models", "outputs"):
        pathlib.Path(V, d).mkdir(parents=True, exist_ok=True)
        if not (work / d).exists():
            (work / d).symlink_to(f"{V}/{d}")
    print("+", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True, cwd=work,
                   env={**os.environ, "PY": "python", "VOXCPM": "/VoxCPM", **env})
    vol.commit()


@app.function(image=voxcpm_image, volumes={V: vol}, timeout=3600)
def download():
    vol.reload()
    if not pathlib.Path(f"{V}/models/VoxCPM2/model.safetensors").exists():
        sh(f"hf download openbmb/VoxCPM2 --local-dir {V}/models/VoxCPM2")


@app.function(image=voxcpm_image, gpu=GPU, volumes={V: vol}, timeout=3600)
def zeroshot():
    vol.reload()
    sh("python eval/generate.py zeroshot")


@app.function(image=voxcpm_image, gpu=GPU, volumes={V: vol}, timeout=3 * 3600)
def train(size: str):
    vol.reload()
    sh(f"bash gpu/train.sh {size} && python eval/generate.py lora --run outputs/lora_{size} --limit 6")


@app.function(image=qwen_image, gpu=GPU, volumes={V: vol}, timeout=3600)
def bakeoff_qwen():
    vol.reload()
    sh("python eval/bakeoff.py qwen")


@app.function(image=zonos_image, gpu=GPU, volumes={V: vol}, timeout=3600)
def bakeoff_zonos():
    vol.reload()
    sh("python eval/bakeoff.py zonos")


@app.function(image=voxcpm_image, gpu=GPU, volumes={V: vol}, timeout=3600)
def score():
    vol.reload()
    sh("python eval/score.py")


def upload():
    """Clips, manifests and held-out audio only. Raw recordings stay on the Mac."""
    with vol.batch_upload(force=True) as b:
        for d in ("data/clips", "data/manifests", "data/heldout"):
            for f in (ROOT / d).iterdir():
                if f.suffix in (".wav", ".jsonl", ".json"):
                    b.put_file(f, f"/{d}/{f.name}")
    print("uploaded data")


@app.local_entrypoint()
def main(only: str = ""):
    stages = [only] if only else ["upload", "zeroshot", "bakeoff", "train", "score"]
    if "upload" in stages:
        upload()
        download.remote()
    calls = []
    if "zeroshot" in stages:
        calls.append(zeroshot.spawn())
    if "bakeoff" in stages:
        calls += [bakeoff_qwen.spawn(), bakeoff_zonos.spawn()]
    if "train" in stages:
        calls += [train.spawn(s) for s in SIZES if (ROOT / f"data/manifests/train_{s}.jsonl").exists()]
    errors = []
    for c in calls:          # one stage failing should not throw away the others
        try:
            c.get()
        except Exception as e:
            errors.append(e)
            print("FAILED:", repr(e))
    if "score" in stages:
        score.remote()
    print("done" if not errors else f"{len(errors)} stage(s) failed, see above")
