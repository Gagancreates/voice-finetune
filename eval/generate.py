#!/usr/bin/env python3
"""Generate the eval sentences with VoxCPM2.

  generate.py zeroshot                            base model, two cloning modes
  generate.py lora --run outputs/lora_full        every checkpoint in the run
  generate.py lora --run outputs/lora_full --steps 75    one checkpoint, all sentences

LoRA systems are generated with and without the reference clip. Files that already exist
are skipped. The seed is fixed per sentence so systems differ only by model.
"""
import argparse, pathlib

import soundfile as sf
from voxcpm.core import VoxCPM

from common import SAMPLES, items, reference


PACE = None


def run(model, system, todo, **kw):
    for i, (name, text) in enumerate(todo):
        dst = SAMPLES / system / f"{name}.wav"
        if dst.exists():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        wav = model.generate(text=text, cfg_value=2.0, inference_timesteps=10, seed=1000 + i, **kw)
        sf.write(dst, wav, model.tts_model.sample_rate)
        if PACE:
            from pace import pace
            out = SAMPLES / f"{system}_paced" / f"{name}.wav"
            out.parent.mkdir(parents=True, exist_ok=True)
            pace(dst, out, text, PACE)
    print("done", system, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["zeroshot", "lora"])
    ap.add_argument("--run", type=pathlib.Path)
    ap.add_argument("--steps", type=int, nargs="*")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--model", default="models/VoxCPM2")
    ap.add_argument("--new-only", action="store_true", help="only the never-spoken sentences")
    ap.add_argument("--noref-only", action="store_true")
    ap.add_argument("--ref-only", action="store_true")
    ap.add_argument("--wps", type=float, help="also write a copy paced to this many words/s")
    a = ap.parse_args()
    global PACE
    PACE = a.wps
    ref, todo = reference(), items(a.limit)
    if a.new_only:
        todo = [t for t in items() if t[0].startswith(("new_", "para_"))][:a.limit]
    if a.mode == "zeroshot":
        model = VoxCPM.from_pretrained(a.model, load_denoiser=False, optimize=False)
        run(model, "zeroshot_ref", todo, reference_wav_path=ref["audio"])
        run(model, "zeroshot_ref_text", todo, reference_wav_path=ref["audio"],
            prompt_wav_path=ref["audio"], prompt_text=ref["text"])
        return
    if not a.run:
        ap.error("lora needs --run")
    ckpts = sorted(p for p in (a.run / "ckpt").glob("step_*") if (p / "lora_config.json").exists())
    ckpts = [c for c in ckpts if int(c.name.split("_")[1]) > 0
             and (not a.steps or int(c.name.split("_")[1]) in a.steps)]
    if not ckpts:
        raise SystemExit(f"no checkpoints in {a.run}/ckpt")
    model = VoxCPM.from_pretrained(a.model, load_denoiser=False, optimize=False,
                                   lora_weights_path=str(ckpts[0]))
    for c in ckpts:
        _, skipped = model.load_lora(str(c))
        if skipped:
            raise SystemExit(f"{c}: {len(skipped)} LoRA weights did not load")
        name = f"{a.run.name}_s{int(c.name.split('_')[1]):04d}"
        if not a.ref_only:
            run(model, name, todo)
        if not a.noref_only:
            run(model, name + "_ref", todo, reference_wav_path=ref["audio"])


if __name__ == "__main__":
    main()
