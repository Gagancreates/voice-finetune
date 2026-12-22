#!/usr/bin/env python3
"""Say arbitrary text with a LoRA checkpoint, no reference clip. One wav per line of the text file.

  say.py --lora outputs/lora_full_noref/ckpt/step_0000500 --text lines.txt --out outputs/say/test
"""
import argparse, pathlib
import soundfile as sf
from voxcpm.core import VoxCPM

ap = argparse.ArgumentParser()
ap.add_argument("--lora", required=True)
ap.add_argument("--text", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--model", default="models/VoxCPM2")
ap.add_argument("--wps", type=float, default=3.2, help="target pace in words/s; 0 keeps the model's own")
a = ap.parse_args()
model = VoxCPM.from_pretrained(a.model, load_denoiser=False, optimize=False, lora_weights_path=a.lora)
out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
for i, line in enumerate(t for t in pathlib.Path(a.text).read_text().splitlines() if t.strip()):
    wav = model.generate(text=line, cfg_value=2.0, inference_timesteps=10, seed=2000 + i)
    raw = out / f"{i:02d}_raw.wav"
    sf.write(raw, wav, model.tts_model.sample_rate)
    if a.wps:
        from pace import pace
        pace(raw, out / f"{i:02d}.wav", line, a.wps)
    else:
        raw.rename(out / f"{i:02d}.wav")
    print("said", i, flush=True)
