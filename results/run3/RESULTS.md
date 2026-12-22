# Run 3

All 23 min, no clip, 2000 steps (lr 2e-4, r=32), checkpoints every 250. Every clip also stretched to ~3.2 words/s (eval/pace.py).
Scored on 20 new sentences + 3 paragraphs. Likeness = mean(voice, accent), real = 1.0.

| System | likeness (paced) | voice | accent | words/s |
|---|---|---|---|---|
| Qwen3 + clip | 0.892 (unpaced) | 0.784 | 1.000 | 3.14 |
| run 3 s1500 | 0.883 | 0.797 | 0.969 | 3.10 |
| run 3 s1250 | 0.875 | 0.788 | 0.961 | 3.15 |
| run 3 s2000 | 0.872 | 0.801 | 0.943 | 3.05 |
| run 3 s1000 | 0.864 | 0.808 | 0.921 | 3.18 |
| run 2 s1000 | 0.853 | 0.790 | 0.915 | 3.19 |

Pacing slightly raises the accent score at every checkpoint and leaves voice unchanged.
Blind page: outputs/blind_page3, key in outputs/runs/run3/blind_key.json.

## gagan's blind ratings (two samples, average)
Run 2 s1000 paced 8.5 · Run 3 s1500 paced 8.5 · Qwen3 + clip 7.5 · Run 3 s1250 paced 7.5 · Run 2 s1000 natural 7 · Run 3 s2000 paced 7.
Pacing to 3.2 added 1.5 points to the same model. New default: run 3 s1500 + pace 3.2 (tied by ear, ahead on auto-eval).
