# Run 2 (2026-12-22)

No reference clips in training, 1000 steps, lr 2e-4, checkpoint every 100, LoRA r=32. 10 and 23 min.
Scored with eval/judge.py on 20 never-spoken sentences, no clip, against gagan's held-out recordings.

- No-clip LoRA went from 0.57 likeness with a US accent (run 1, F) to 0.87 with an Indian accent.
- Best no-clip: lora_full_noref step 500 (0.870), lora_10_noref step 300 (0.869).
- Still behind the clip-based anchors: A (LoRA 10 min + clip) 0.915, C (Qwen3 + clip) 0.892.
- Scores plateau from ~300 steps and drift down slightly after: mild overfitting, no collapse.
- Still too fast: 3.4-3.6 words/s vs gagan's 2.67.
