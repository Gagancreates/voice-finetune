# voice-finetune

LoRA fine-tune of VoxCPM2 on one speaker, matching voice, Indian English accent and pacing.

## Data plan

| Part | Length | Use |
|---|---|---|
| Free talk | 35 min | train, with 2 min held out |
| Conversation | 10 min | train |
| Read script (`notes/reading-script.md`, part 1) | 10 min | train |
| Emotion lines (part 2) | 5 min | train |

The Meet recording is a small extra: 17 min long, about 100 s of usable clips.

## Layout

- `data/raw/` original recordings, never edited
- `data/clips/` cut clips and manifests
- `data/heldout/` 2 min of free talk, never trained on
- `scripts/` data prep
- `notes/` reading script and decisions

Audio is git-ignored.

## Audio rules (from the VoxCPM docs)

- 16 kHz mono WAV. The VoxCPM2 encoder takes 16 kHz; its decoder outputs 48 kHz.
- 3–30 s per clip is the documented range. We cap at 15 s.
- Trailing silence under 0.5 s, or generation may not stop.
- Transcripts must match the audio exactly, fillers included.
- JSONL manifest with `audio` and `text`; `ref_audio` on 30–50% of rows.

Source: https://voxcpm.readthedocs.io/en/latest/finetuning/finetune.html

## Steps

1. `python3 scripts/make_clips.py data/raw/<file> data/clips`
2. Transcribe with Whisper, then correct by ear
3. Build the train manifest
4. Train the LoRA and compare against held-out audio
