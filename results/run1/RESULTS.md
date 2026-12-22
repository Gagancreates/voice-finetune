# Run 1 (2026-12-22)

Modal L40S, 4 LoRAs (5/10/20/23 min), r=32, 300 steps, lr 1e-4, batch 2x8, 40% rows with ref_audio.
Clips: 48 kHz 24-bit, cleanup B. Checkpoints: HF Eunice-Labs/voice-finetune-lora.

## Blind ranking by ear (best first)
1. LoRA 10 min (with ref clip)
2. Qwen3-TTS zero-shot ≈ VoxCPM2 zero-shot
4. LoRA 5 min
5. LoRA 23 min
6. LoRA 20 min
7. ZONOS zero-shot, LoRA 23 min without ref clip (worst)

Without a ref clip the LoRA has the right timbre but a generic US accent.

## Metrics (speaker sim / WER / words per s)
- real: 0.991 / 0.054 / 2.61
- VoxCPM2 zero-shot: 0.979 / 0.028 / 2.67
- best LoRA + ref: ~0.98 / ~0.03 / ~3.3
- LoRA no ref: ~0.84 / ~0.02 / ~3.3
Full table: scores.json
