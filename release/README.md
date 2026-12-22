---
base_model: openbmb/VoxCPM2
library_name: voxcpm
pipeline_tag: text-to-speech
language: en
tags: [lora, voice-cloning, tts, indian-english]
---

# Gagan's voice: VoxCPM2 LoRA (Run 2, step 1000)

A LoRA on [VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) that speaks in Gagan's voice, accent (Indian English) and delivery.
**No reference clip is needed at inference:** the voice is in the weights.

## This model

Run 2, step 1000. Blind rating 8.5 / 10, auto-eval likeness 0.853. Preferred by ear on long, casual speech (won twice); the recommended default.

Sibling model: [Eunice-Labs/gagan-voice-voxcpm2-1500](https://huggingface.co/Eunice-Labs/gagan-voice-voxcpm2-1500).

Meant to be used **paced to 3.2 words/s** (see below). For reference, Qwen3-TTS zero-shot *with* a reference clip
scored 7.5 / 10 and 0.892 likeness in the same test.

## Use

```bash
pip install voxcpm soundfile librosa huggingface_hub   # and ffmpeg on PATH
python speak.py "So, um, last weekend I finally fixed the old bike." out.wav
```

Or directly:

```python
from voxcpm.core import VoxCPM
model = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False, optimize=False,
                               lora_weights_path="path/to/this/repo")
wav = model.generate(text="...", cfg_value=2.0, inference_timesteps=10)   # 48 kHz
```

## Pace

VoxCPM2 has no speed control and speaks at ~3.5 to 3.7 words/s; Gagan speaks at ~2.7. `pace.py` measures each clip and
time-stretches it (pitch unchanged) to a target, 3.2 words/s by default. In a blind test pacing lifted the same model
from 7 to 8.5 / 10.

## Fillers

The model says exactly what's written. It does **not** add "um", "uh" or "like" on its own; write them into the text.

## Training

- **Data:** ~23 min of Gagan reading a script plus free talk, recorded at 48 kHz, lightly denoised (highpass 70 Hz + `afftdn`), Whisper-transcribed and hand-checked.
- **LoRA:** r = 32, alpha = 32, on q/k/v/o of both the LM and the DiT. lr 2e-4, warmup 50, batch as in the VoxCPM LoRA recipe.
- **No reference audio in training,** so the model learns the voice itself rather than copying a prompt clip.
- **Run 2:** 1000 steps. **Run 3:** 2000 steps, checkpoints every 250; step 1500 scored best on auto-eval, later steps slightly worse.
- **Why step 1000 is the default:** the two tied in blind tests on scripted paragraphs, but on Gagan's own long, casual text step 1000 won by ear twice. Auto-eval scores short and scripted lines and missed this.

## Evaluation

Scored on 20 sentences and 3 paragraphs Gagan never recorded:

- **voice:** ECAPA speaker similarity to the real recordings, ÷ real-vs-real similarity (0.883)
- **accent:** P(Indian English) from a CommonAccent classifier, ÷ the real clips' value
- **likeness:** mean of the two; real recordings = 1.0
- plus blind 1 to 10 ratings by Gagan on paragraph-length samples

## Limits

- Private, personal voice. Don't share or use it to impersonate.
- English only. Very long inputs are best split into sentences or short paragraphs.
