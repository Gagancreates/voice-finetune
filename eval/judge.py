#!/usr/bin/env python3
"""How much each system sounds like gagan, judged from audio alone.

The answer key is gagan's real held-out recordings, which training never sees.

  voice     speaker similarity (ECAPA) to the mean of the real clips, as a share of how
            similar the real clips are to each other
  accent    P(Indian English) from a CommonAccent classifier, as a share of the real clips' value
  delivery  closeness to the real clips on words per second, mean pause and pitch movement
  likeness  mean of voice and accent, each 0..1: the one number to rank by. Calibrated on run 1
            against gagan's blind ranking: it put his top picks (A, C) in the top three, ZONOS
            second-worst and the no-clip LoRA last. Delivery is reported beside it, not in it:
            pitch movement ranked his favourite near the bottom, so it does not get a vote.
  wer       Whisper word error rate with fillers ignored: a guard against mumbled audio
  mos       UTMOSv2 predicted naturalness (1-5), when it loads: a guard against glitchy audio

  judge.py                                   every system in outputs/samples
  judge.py --systems a b --items held_00 new_00 --sentences old.txt
"""
import argparse, json, math, pathlib, re

import librosa
import numpy as np
import torch

from common import SAMPLES, heldout

DEV = "cuda" if torch.cuda.is_available() else "cpu"
FILLERS = {"um", "umm", "uh", "uhh", "hmm", "mm", "ah", "er", "erm"}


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


def pauses(x):
    """Mean pause length (s) between stretches of speech."""
    iv = librosa.effects.split(x, top_db=30, frame_length=512, hop_length=128)
    gaps = [(b - a) / 16000 for (_, a), (b, _) in zip(iv[:-1], iv[1:]) if (b - a) / 16000 >= 0.12]
    return float(np.mean(gaps)) if gaps else 0.0


def pitch_movement(x):
    """Standard deviation of voiced pitch in semitones: flat speech is low, lively speech high."""
    f0, voiced, _ = librosa.pyin(x, fmin=60, fmax=350, sr=16000, frame_length=1024)
    f0 = f0[voiced & ~np.isnan(f0)]
    return float(np.std(12 * np.log2(f0 / np.median(f0)))) if len(f0) > 10 else 0.0


def close(x, ref):
    return max(0.0, 1 - abs(x - ref) / ref) if ref else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", nargs="*")
    ap.add_argument("--items", nargs="*", help="item names to score, e.g. new_00 held_03")
    ap.add_argument("--sentences", default="eval/sentences.txt", help="text of the new_* items")
    ap.add_argument("--out", default=str(SAMPLES / "judge.json"))
    ap.add_argument("--no-asr", action="store_true")
    ap.add_argument("--match", help="regex on system names")
    a = ap.parse_args()

    from speechbrain.inference.classifiers import EncoderClassifier
    from speechbrain.inference.speaker import EncoderClassifier as Speaker
    cache = pathlib.Path("models/speechbrain")
    spk = Speaker.from_hparams("speechbrain/spkrec-ecapa-voxceleb", savedir=str(cache / "spk"),
                               run_opts={"device": DEV})
    acc = EncoderClassifier.from_hparams("Jzuluaga/accent-id-commonaccent_ecapa", savedir=str(cache / "acc"),
                                         run_opts={"device": DEV})
    labels = [acc.hparams.label_encoder.decode_ndim(i) for i in range(16)]
    indian = labels.index("indian")
    asr = None
    if not a.no_asr:
        from transformers import pipeline
        asr = pipeline("automatic-speech-recognition", model="openai/whisper-large-v3", device=DEV,
                       dtype=torch.float16 if DEV == "cuda" else torch.float32)
    mos = None
    try:
        import utmosv2
        mos = utmosv2.create_model(pretrained=True, device=DEV)
    except Exception as e:      # naturalness is a nice-to-have
        print("UTMOSv2 unavailable:", repr(e)[:200], flush=True)

    new_text = {f"new_{i:02d}": t for i, t in
                enumerate(t for t in pathlib.Path(a.sentences).read_text().splitlines() if t.strip())}
    pf = pathlib.Path("eval/paragraphs.txt")
    new_text.update({f"para_{i:02d}": t for i, t in
                     enumerate(t for t in (pf.read_text().splitlines() if pf.exists() else []) if t.strip())})
    held = heldout()
    held_text = {f"held_{i:02d}": r["text"] for i, r in enumerate(held)}

    def measure(files):
        """[(path, text)] -> per-clip features"""
        out = []
        for path, text in files:
            x, _ = librosa.load(str(path), sr=16000)
            x, _ = librosa.effects.trim(x, top_db=40)
            if len(x) < 8000:
                continue
            t = torch.tensor(x)[None].to(DEV)
            with torch.no_grad():
                e = torch.nn.functional.normalize(spk.encode_batch(t)[0, 0], dim=0).cpu()
                probs = acc.classify_batch(t)[0][0].exp().cpu()
            f = {"emb": e, "indian": float(probs[indian] / probs.sum()),
                 "top_accent": labels[int(probs.argmax())],
                 "wps": len(words(text)) / (len(x) / 16000), "pause": pauses(x), "pitch": pitch_movement(x)}
            if asr:
                hyp = words(asr({"raw": x, "sampling_rate": 16000},
                                generate_kwargs={"language": "en", "task": "transcribe"})["text"])
                f["err"], f["n"] = errors(words(text), hyp), len(words(text))
            if mos:
                try:
                    f["mos"] = float(mos.predict(input_path=str(path), device=DEV))
                except Exception:
                    pass
            out.append(f)
        return out

    def summary(feats):
        s = {k: float(np.mean([f[k] for f in feats])) for k in ("indian", "wps", "pause", "pitch")}
        if asr:
            s["wer"] = sum(f["err"] for f in feats) / max(1, sum(f["n"] for f in feats))
        if any("mos" in f for f in feats):
            s["mos"] = float(np.mean([f["mos"] for f in feats if "mos" in f]))
        s["top_accent"] = max(set(f["top_accent"] for f in feats), key=[f["top_accent"] for f in feats].count)
        s["n"] = len(feats)
        return s

    real = measure([(r.get("original", r["audio"]), r["text"]) for r in held])
    E = torch.stack([f["emb"] for f in real])
    centroid = torch.nn.functional.normalize(E.mean(0), dim=0)
    loo = float(np.mean([float(E[i] @ torch.nn.functional.normalize(
        E[torch.arange(len(E)) != i].mean(0), dim=0)) for i in range(len(E))]))
    R = summary(real)
    R["voice_sim"] = loo
    results = {"real": {**R, "voice": 1.0, "accent": 1.0, "delivery": 1.0, "likeness": 1.0}}

    systems = a.systems or sorted(p.name for p in SAMPLES.iterdir() if p.is_dir()
                                  and (not a.match or re.search(a.match, p.name)))
    for s in systems:
        files = []
        for w in sorted((SAMPLES / s).glob("*.wav")):
            if a.items and not any(w.stem.startswith(i) for i in a.items):
                continue
            text = new_text.get(w.stem) or held_text.get(w.stem)
            if text:
                files.append((w, text))
        feats = measure(files)
        if not feats:
            continue
        S = summary(feats)
        S["voice_sim"] = float(np.mean([float(f["emb"] @ centroid) for f in feats]))
        S["voice"] = min(1.0, max(0.0, S["voice_sim"] / loo))
        S["accent"] = min(1.0, S["indian"] / R["indian"]) if R["indian"] else 0.0
        S["delivery"] = float(np.mean([close(S[k], R[k]) for k in ("wps", "pause", "pitch")]))
        S["likeness"] = float(np.mean([S["voice"], S["accent"]]))
        results[s] = S
        print(f"{s:28} likeness {S['likeness']:.3f}", flush=True)

    pathlib.Path(a.out).write_text(json.dumps(results, indent=1))
    cols = ["likeness", "voice", "accent", "delivery", "voice_sim", "indian", "wps", "pause", "pitch", "wer", "mos"]
    print(f"\n{'system':28}" + "".join(f"{c[:8]:>9}" for c in cols) + "  top accent")
    for s, r in sorted(results.items(), key=lambda kv: -kv[1]["likeness"]):
        print(f"{s:28}" + "".join(f"{r[c]:9.3f}" if c in r else f"{'-':>9}" for c in cols) + f"  {r['top_accent']}")


if __name__ == "__main__":
    main()
