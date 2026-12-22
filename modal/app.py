"""Run the whole experiment on Modal.

  modal run --detach modal/app.py         upload data, zero-shot, 4 LoRAs, bake-off, scores
  modal run modal/app.py --only zeroshot  one stage: upload, zeroshot, bakeoff, train, score
  modal volume get voice-finetune outputs ./outputs    copy results back

Run with MODAL_PROFILE=gagan so it lands in gagan's own workspace. LoRA checkpoints are pushed
to the private Hugging Face repo HF_REPO as they are saved; that needs a Modal secret named
"huggingface" holding HF_TOKEN (a write token). Recordings never go to Hugging Face.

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
HF_REPO = os.environ.get("HF_REPO", "Eunice-Labs/voice-finetune-lora")   # private; "" to skip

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
    base.uv_pip_install(requirements=[str(ROOT / "modal/voxcpm-requirements.txt")])
    .run_commands(f"git clone https://github.com/OpenBMB/VoxCPM.git /VoxCPM && git -C /VoxCPM checkout {VOXCPM_COMMIT}",
                  "pip install --no-deps -e /VoxCPM")
)
qwen_image = with_code(modal.Image.debian_slim(python_version="3.12").apt_install("ffmpeg", "sox")
                       .env({"HF_HOME": f"{V}/hf"}).uv_pip_install("qwen-tts", "soundfile"))
zonos_image = with_code(modal.Image.debian_slim(python_version="3.12").apt_install("ffmpeg", "git")
                        .env({"HF_HOME": f"{V}/hf"})
                        .uv_pip_install("git+https://github.com/huggingface/transformers", "zyphra-textnorm",
                                        "torch", "torchaudio", "accelerate", "soundfile", "librosa"))
judge_image = with_code(modal.Image.debian_slim(python_version="3.11").apt_install("ffmpeg", "git")
                        .env({"HF_HOME": f"{V}/hf"})
                        .uv_pip_install("torch==2.8.0", "torchaudio==2.8.0", "transformers==5.3.0", "accelerate",
                                        "speechbrain==1.1.2", "librosa", "soundfile", "numpy<2.3")
                        .uv_pip_install("git+https://github.com/sarulab-speech/UTMOSv2.git"))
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


def push_checkpoints(size, repo, stop):
    """Upload each new LoRA checkpoint (weights + config only) while training runs."""
    import threading
    from huggingface_hub import HfApi

    api, done = HfApi(), set()

    def sweep():
        ckpt = pathlib.Path(f"{V}/outputs/lora_{size}/ckpt")
        for d in sorted(ckpt.glob("step_*")) if ckpt.exists() else []:
            if d.name in done or not (d / "training_state.json").exists():
                continue       # training_state.json is written last, so the step is complete
            api.upload_folder(repo_id=repo, folder_path=str(d), path_in_repo=f"lora_{size}/{d.name}",
                              allow_patterns=["lora_weights.safetensors", "lora_config.json",
                                              "training_state.json"],
                              commit_message=f"lora_{size} {d.name}")
            done.add(d.name)
        cfg = pathlib.Path(f"{V}/outputs/lora_{size}/config.yaml")
        if cfg.exists() and "config" not in done:
            api.upload_file(path_or_fileobj=str(cfg), path_in_repo=f"lora_{size}/config.yaml", repo_id=repo)
            done.add("config")

    def loop():
        while not stop.wait(60):
            try:
                sweep()
            except Exception as e:      # a failed upload must never stop training
                print("upload failed, will retry:", e, flush=True)
    t = threading.Thread(target=loop, daemon=True)
    t.start()
    return sweep


@app.function(image=voxcpm_image, gpu=GPU, volumes={V: vol}, timeout=3 * 3600,
              secrets=[modal.Secret.from_name("huggingface")])
def train(size: str, repo: str, conf: str = "conf/lora.yaml", gen: str = "--limit 6",
          samples: str = "outputs/samples"):
    import threading
    vol.reload()
    stop = threading.Event()
    final_sweep = push_checkpoints(size, repo, stop) if repo else None
    try:
        sh(f"bash gpu/train.sh {size}", CONF=conf)
    finally:
        stop.set()
        if final_sweep:
            final_sweep()
    sh(f"python eval/generate.py lora --run outputs/lora_{size} {gen}", SAMPLES=samples)


@app.function(image=voxcpm_image, gpu=GPU, volumes={V: vol}, timeout=3600)
def say(text: str, name: str, lora: str = "outputs/lora_full_noref/ckpt/step_0001000"):
    vol.reload()
    p = pathlib.Path(V, "data/say", f"{name}.txt")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    sh(f"python eval/say.py --lora {lora} --text data/say/{name}.txt --out outputs/say/{name}")


@app.function(image=voxcpm_image, gpu=GPU, volumes={V: vol}, timeout=3600)
def gen_lora(args: str, samples: str):
    vol.reload()
    sh(f"python eval/generate.py lora {args}", SAMPLES=samples)


@app.function(image=qwen_image, gpu=GPU, volumes={V: vol}, timeout=3600)
def bakeoff_qwen(samples: str = "outputs/samples"):
    vol.reload()
    sh("python eval/bakeoff.py qwen", SAMPLES=samples)


@app.function(image=voxcpm_image, gpu=GPU, volumes={V: vol}, timeout=3600)
def zeroshot_items(items: str, samples: str):
    """Base VoxCPM2 zero-shot (same reference clip and settings as the bake-off) on a TSV of lines."""
    vol.reload()
    sh("python eval/generate.py zeroshot", SAMPLES=samples, ITEMS=items)


@app.function(image=qwen_image, gpu=GPU, volumes={V: vol}, timeout=3600)
def qwen_items(items: str, samples: str):
    vol.reload()
    sh("python eval/bakeoff.py qwen", SAMPLES=samples, ITEMS=items)


@app.local_entrypoint()
def oneoff(items: str = "eval/opening.tsv", samples: str = "outputs/samples_oneoff"):
    """modal run modal/app.py::oneoff  ->  <samples>/zeroshot_ref_text and <samples>/zeroshot_qwen on the volume"""
    a, b = zeroshot_items.spawn(items, samples), qwen_items.spawn(items, samples)
    a.get(); b.get()


@app.function(image=zonos_image, gpu=GPU, volumes={V: vol}, timeout=3600)
def bakeoff_zonos():
    vol.reload()
    sh("python eval/bakeoff.py zonos")


@app.function(image=voxcpm_image, gpu=GPU, volumes={V: vol}, timeout=3600)
def score():
    vol.reload()
    sh("python eval/score.py")


@app.function(image=judge_image, gpu="L4", volumes={V: vol}, timeout=3600)
def judge(args: str = "", samples: str = "outputs/samples"):
    vol.reload()
    sh(f"python eval/judge.py {args}", SAMPLES=samples)


R2 = "outputs/samples_r2"


@app.function(image=voxcpm_image, timeout=10 * 3600)
def run2(repo: str):
    """No-reference LoRAs on 10 and 23 min, scored on the 20 never-spoken sentences against
    gagan's real voice, beside run 1's anchors (A: LoRA 10 min + clip, C: Qwen3 + clip, F: LoRA no clip)."""
    calls = [(f"lora_{s}", train.spawn(s, repo, "conf/lora_run2.yaml", "--new-only --noref-only", R2))
             for s in ("10_noref", "full_noref")]
    calls += [("anchor A", gen_lora.spawn("--run outputs/lora_10 --steps 300 --new-only --ref-only", R2)),
              ("anchor F", gen_lora.spawn("--run outputs/lora_full --steps 300 --new-only --noref-only", R2)),
              ("anchor C", bakeoff_qwen.spawn(R2))]
    failed = []
    for name, c in calls:
        try:
            c.get()
            print("finished", name, flush=True)
        except Exception as e:
            failed.append(name)
            print("FAILED", name, repr(e), flush=True)
    judge.remote(f"--items new_ --out {R2}/judge.json", R2)
    print("done" if not failed else f"failed: {failed}")


@app.function(image=voxcpm_image, secrets=[modal.Secret.from_name("huggingface")])
def hub_repo(repo: str):
    from huggingface_hub import HfApi
    api = HfApi()
    print("Hugging Face user:", api.whoami()["name"])
    api.create_repo(repo, private=True, exist_ok=True)
    if not api.repo_info(repo).private:
        raise SystemExit(f"{repo} exists and is public; refusing to upload a voice clone to it")


def upload():
    """Clips, manifests and held-out audio only. Raw recordings stay on the Mac.
    Small batches with retries and progress, since one big batch stalled on a home connection."""
    import time
    files = [(f, f"/{d}/{f.name}") for d in ("data/clips", "data/manifests", "data/heldout")
             for f in sorted((ROOT / d).iterdir()) if f.suffix in (".wav", ".jsonl", ".json")]
    total, sent = sum(f.stat().st_size for f, _ in files), 0
    for i in range(0, len(files), 15):
        chunk = files[i:i + 15]
        for attempt in range(4):
            try:
                with vol.batch_upload(force=True) as b:
                    for f, dst in chunk:
                        b.put_file(f, dst)
                break
            except Exception as e:
                print(f"batch {i // 15} failed ({e!r}), retrying", flush=True)
                time.sleep(5 * (attempt + 1))
        else:
            raise SystemExit("upload kept failing")
        sent += sum(f.stat().st_size for f, _ in chunk)
        print(f"uploaded {sent / 1e6:.0f} of {total / 1e6:.0f} MB", flush=True)
    print("uploaded data", flush=True)


@app.function(image=voxcpm_image, timeout=8 * 3600)
def pipeline(stages: list, sizes: list, repo: str):
    """Runs on Modal, so the Mac can sleep once the data is uploaded."""
    if "upload" in stages or "download" in stages:
        download.remote()
    if "train" in stages and repo:
        hub_repo.remote(repo)
    calls = []
    if "zeroshot" in stages:
        calls.append(("zeroshot", zeroshot.spawn()))
    if "bakeoff" in stages:
        calls += [("qwen", bakeoff_qwen.spawn()), ("zonos", bakeoff_zonos.spawn())]
    if "train" in stages:
        calls += [(f"lora_{s}", train.spawn(s, repo)) for s in sizes]
    failed = []
    for name, c in calls:          # one stage failing should not throw away the others
        try:
            c.get()
            print("finished", name, flush=True)
        except Exception as e:
            failed.append(name)
            print("FAILED", name, repr(e), flush=True)
    if "score" in stages:
        score.remote()
    print("done" if not failed else f"failed: {failed}")


R3 = "outputs/samples_r3"


@app.function(image=voxcpm_image, timeout=10 * 3600)
def run3(repo: str):
    """2000-step no-clip LoRA on 23 min, paced to 3.2 words/s, judged on new sentences and paragraphs
    beside run 2's step 1000 (the current best) and Qwen3 with a clip."""
    calls = [("lora_full_noref_r3", train.spawn("full_noref_r3", repo, "conf/lora_run3.yaml",
                                                 "--new-only --noref-only --wps 3.2", R3)),
             ("run 2 step 1000", gen_lora.spawn("--run outputs/lora_full_noref --steps 1000 --new-only "
                                                "--noref-only --wps 3.2", R3)),
             ("qwen", bakeoff_qwen.spawn(R3))]
    failed = []
    for name, c in calls:
        try:
            c.get()
            print("finished", name, flush=True)
        except Exception as e:
            failed.append(name)
            print("FAILED", name, repr(e), flush=True)
    judge.remote(f"--items new_ para_ --out {R3}/judge.json", R3)
    print("done" if not failed else f"failed: {failed}")


@app.local_entrypoint()
def third():
    """modal run --detach modal/app.py::third"""
    with vol.batch_upload(force=True) as b:
        b.put_file(ROOT / "data/manifests/train_full_noref.jsonl", "/data/manifests/train_full_noref_r3.jsonl")
    call = run3.spawn(HF_REPO)
    print(f"Started run 3 on Modal ({call.object_id}). The Mac can sleep now.")


@app.local_entrypoint()
def speak(file: str, name: str = "test", lora: str = "outputs/lora_full_noref/ckpt/step_0001000"):
    """modal run modal/app.py::speak --file data/say/test.txt --name test [--lora ...]"""
    say.remote((ROOT / file).read_text(), name, lora)


@app.local_entrypoint()
def second():
    """modal run --detach modal/app.py::second"""
    for s in ("10_noref", "full_noref"):
        with vol.batch_upload(force=True) as b:
            b.put_file(ROOT / f"data/manifests/train_{s}.jsonl", f"/data/manifests/train_{s}.jsonl")
    call = run2.spawn(HF_REPO)
    print(f"Started run 2 on Modal ({call.object_id}). The Mac can sleep now.")


@app.local_entrypoint()
def main(only: str = "", skip_upload: bool = False):
    stages = [only] if only else ["upload", "zeroshot", "bakeoff", "train", "score"]
    if skip_upload and "upload" in stages:
        stages.remove("upload")
        stages.insert(0, "download")
    if "upload" in stages:
        upload()
    sizes = [s for s in SIZES if (ROOT / f"data/manifests/train_{s}.jsonl").exists()]
    call = pipeline.spawn(stages, sizes, HF_REPO)
    print(f"Started on Modal ({call.object_id}). With --detach the Mac can sleep now.")
