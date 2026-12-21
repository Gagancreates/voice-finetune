#!/usr/bin/env python3
"""Score every system in outputs/samples. These are secondary to the blind test.

  similarity   cosine to the held-out recordings (WavLM speaker model), higher is better.
               The "real" row is held-out audio against the rest of itself: the ceiling.
  WER          Whisper large-v3 transcript against the input text, lower is better
  words/s      pacing; closest to the "real" row is best
"""
import json, re

import librosa
import torch
from transformers import AutoFeatureExtractor, WavLMForXVector, pipeline

from common import SAMPLES, heldout, items

DEV = "cuda" if torch.cuda.is_available() else "cpu"
FILLERS = {"um", "umm", "uh", "uhh", "hmm", "mm", "ah", "er"}


def words(t):
    t = re.sub(r"^\([a-z ]+\)", "", t.lower()).replace("’", "'")
    return [w for w in re.sub(r"[^a-z0-9' ]+", " ", t).split() if w not in FILLERS]


def errors(ref, hyp):
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, row[0] = row[0], i
        for j, h in enumerate(hyp, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (r != h))
    return row[-1]


def main():
    fx = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus-sv")
    sv = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv").to(DEV).eval()
    asr = pipeline("automatic-speech-recognition", model="openai/whisper-large-v3", device=DEV,
                   dtype=torch.float16 if DEV == "cuda" else torch.float32)

    def embed(x):
        with torch.no_grad():
            e = sv(**fx(x, sampling_rate=16000, return_tensors="pt").to(DEV)).embeddings[0]
        return torch.nn.functional.normalize(e, dim=0)

    def measure(files):
        """[(path, text)] -> embeddings, WER, words per second"""
        embs, err, n, spoken, secs = [], 0, 0, 0, 0.0
        for path, text in files:
            x, _ = librosa.load(path, sr=16000)
            x, _ = librosa.effects.trim(x, top_db=40)
            embs.append(embed(x))
            ref = words(text)
            hyp = words(asr({"raw": x, "sampling_rate": 16000},
                            generate_kwargs={"language": "en", "task": "transcribe"})["text"])
            err, n, spoken, secs = err + errors(ref, hyp), n + len(ref), spoken + len(ref), secs + len(x) / 16000
        return torch.stack(embs), err / max(1, n), spoken / secs

    real, wer, wps = measure([(r["audio"], r["text"]) for r in heldout()])
    loo = [real[i] @ torch.nn.functional.normalize(real[torch.arange(len(real)) != i].mean(0), dim=0)
           for i in range(len(real))] if len(real) > 1 else [torch.tensor(1.0)]
    table = [{"system": "real", "n": len(real), "similarity": float(torch.stack(loo).mean()),
              "wer": wer, "words_per_s": wps}]
    centre, text = torch.nn.functional.normalize(real.mean(0), dim=0), dict(items())
    for d in sorted(p for p in SAMPLES.iterdir() if p.is_dir()):
        files = [(w, text[w.stem]) for w in sorted(d.glob("*.wav")) if w.stem in text]
        if files:
            e, wer, wps = measure(files)
            table.append({"system": d.name, "n": len(files), "similarity": float((e @ centre).mean()),
                          "wer": wer, "words_per_s": wps})
    table[1:] = sorted(table[1:], key=lambda r: -r["similarity"])
    (SAMPLES / "scores.json").write_text(json.dumps(table, indent=1))
    print(f"{'system':32} {'n':>3} {'similarity':>10} {'WER':>6} {'words/s':>8}")
    for r in table:
        print(f"{r['system']:32} {r['n']:3d} {r['similarity']:10.3f} {r['wer']:6.1%} {r['words_per_s']:8.2f}")


if __name__ == "__main__":
    main()
