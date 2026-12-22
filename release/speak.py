#!/usr/bin/env python3
"""Speak text in gagan's voice. No reference clip needed.

  pip install voxcpm soundfile librosa   # plus ffmpeg on PATH
  python speak.py "Okay, so, um, here's the thing." out.wav
  python speak.py "..." out.wav --variant run2-step1000
  python speak.py "..." out.wav --wps 0          # model's own pace (faster)
"""
import argparse, pathlib, tempfile

import soundfile as sf
from huggingface_hub import snapshot_download
from voxcpm.core import VoxCPM

from pace import pace

ap = argparse.ArgumentParser()
ap.add_argument("text")
ap.add_argument("out")
ap.add_argument("--variant", default="", help="'' for the default (run 3, step 1500) or 'run2-step1000'")
ap.add_argument("--wps", type=float, default=3.2, help="target words per second; 0 keeps the model's own pace")
ap.add_argument("--seed", type=int, default=2000)
a = ap.parse_args()

here = pathlib.Path(__file__).parent
base = snapshot_download("openbmb/VoxCPM2")
model = VoxCPM.from_pretrained(base, load_denoiser=False, optimize=False,
                               lora_weights_path=str(here / a.variant) if a.variant else str(here))
wav = model.generate(text=a.text, cfg_value=2.0, inference_timesteps=10, seed=a.seed)
if not a.wps:
    sf.write(a.out, wav, model.tts_model.sample_rate)
else:
    with tempfile.NamedTemporaryFile(suffix=".wav") as raw:
        sf.write(raw.name, wav, model.tts_model.sample_rate)
        pace(raw.name, a.out, a.text, a.wps)
