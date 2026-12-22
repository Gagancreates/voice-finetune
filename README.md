# voice-finetune

Fine-tune VoxCPM2 on one voice (Indian English, natural pacing) with LoRA, and measure how
much it adds over zero-shot cloning and how much audio that takes.

## 1. Record

| File in `data/raw/` | What | Length |
|---|---|---|
| `free*.m4a` | talking freely, no script | 35 min |
| `convo*.m4a` | your side of a conversation | 10 min |
| `script*.m4a` | `notes/reading-script.md` part 1 | 10 min |
| `emotion_excited.m4a`, `emotion_calm.m4a`, `emotion_annoyed.m4a` | part 2, one file per mood | 5 min total |

## 2. Prepare (Mac)

```bash
scripts/get_whisper.sh      # once, 3.1 GB
python3 scripts/prep.py     # cut, transcribe, hold out 2 min, write manifests
python3 scripts/review.py   # fix transcripts at http://localhost:8765
python3 scripts/prep.py     # rebuild manifests with the fixes
```

Needs ffmpeg, whisper.cpp and numpy. Audio never leaves the machine in this step.

## 3. Train on Modal (default)

```bash
MODAL_PROFILE=gagan modal run modal/app.py
MODAL_PROFILE=gagan modal volume get voice-finetune outputs ./outputs
```

Runs zero-shot, the bake-off, four LoRAs in parallel and scoring on L40S GPUs. LoRA checkpoints
(weights and config only) go to the private Hugging Face repo `Eunice-Labs/voice-finetune-lora`
as they are saved; that needs a Modal secret `huggingface` with `HF_TOKEN`.

## 3b. Train on any rented GPU (24 GB, e.g. RTX 4090)

Copy the repo with `data/clips`, `data/manifests` and `data/heldout` to the box, then:

```bash
gpu/setup.sh --bakeoff      # drop --bakeoff to skip Qwen3-TTS and ZONOS3-Mini
gpu/run_all.sh --bakeoff
```

This makes zero-shot samples, trains on 5, 10, 20 and all minutes with identical settings,
samples every checkpoint and prints a score table. Copy `outputs/` back and shut the box down.

## 4. Judge

Listen to `outputs/samples/`, pick the best checkpoint, then build a blind test for friends:

```bash
python3 eval/blind_test.py build zeroshot_ref_text lora_full_s0075_ref
```

The blind test decides. `eval/score.py` (speaker similarity, WER, words per second) is a check.
Picking a checkpoint and scoring it on the same sentences flatters the LoRA a little, so judge
the final comparison on sentences you did not use to pick.

## Choices

- **16 kHz clips:** the VoxCPM2 encoder takes 16 kHz and its decoder outputs 48 kHz.
- **3-15 s clips, trailing silence under 0.5 s:** the docs give 3-30 s, and long trailing
  silence is the usual cause of speech that never stops.
- **Rank 32, 300 steps, checkpoint every 25:** 32 is the docs' value for speaker cloning. They
  suggest 1-3 epochs and warn of early overfitting, so expect an early checkpoint to win.
- **Emotion clips** are labelled `(excited)text`, VoxCPM2's own style syntax.
- **Audio and models are git-ignored.**

Docs: https://voxcpm.readthedocs.io/en/latest/finetuning/finetune.html
