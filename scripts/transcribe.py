#!/usr/bin/env python3
"""Draft verbatim transcripts with whisper.cpp large-v3 (local, nothing is uploaded).

usage: transcribe.py data/clips/foo.segments.jsonl

Writes foo.draft.jsonl. min_p is the lowest token probability in a clip, so low values
are the ones to check first. Whisper drops some fillers, so check drafts in review.py.
"""
import json, pathlib, subprocess, sys, tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODEL = ROOT / "models" / "ggml-large-v3.bin"
# A disfluent prompt nudges Whisper into keeping fillers and repeats.
PROMPT = "Um, so, uh, yeah, I- I was like, hmm, you know, uh, let me, let me think, umm, okay."


def echoed(text):
    """True when Whisper returned the prompt instead of the audio, which happens on some clips."""
    words = [w.strip(",.?!-").lower() for w in text.split()]
    prompt = {w.strip(",.?!-").lower() for w in PROMPT.split()}
    return bool(words) and sum(w in prompt for w in words) / len(words) > 0.8


def run(rows, idx, tmp, prompt):
    for k in range(0, len(idx), 50):
        cmd = ["whisper-cli", "-m", str(MODEL), "-l", "en", "-bs", "5", "-bo", "5", "-ojf", "-np"]
        if prompt:
            cmd += ["--prompt", PROMPT]
        for i in idx[k:k + 50]:
            cmd += ["-f", rows[i]["audio"], "-of", f"{tmp}/{i}"]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for i in idx:
        r = rows[i]
        parts = json.loads(pathlib.Path(f"{tmp}/{i}.json").read_text(errors="replace"))["transcription"]
        r["text"] = " ".join(p["text"].strip() for p in parts).strip()
        ps = [t["p"] for p in parts for t in p["tokens"] if not t["text"].startswith("[_")]
        r["min_p"] = round(min(ps), 3) if ps else 0.0


def transcribe(segments):
    seg = pathlib.Path(segments)
    rows = [json.loads(line) for line in seg.read_text().splitlines()]
    out = seg.with_name(seg.name.replace(".segments.", ".draft."))
    with tempfile.TemporaryDirectory() as tmp:
        run(rows, list(range(len(rows))), tmp, prompt=True)
        bad = [i for i, r in enumerate(rows) if echoed(r["text"])]
        if bad:
            run(rows, bad, tmp, prompt=False)
            print(f"redid {len(bad)} clips where Whisper echoed its prompt")
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(f"{out.name}: {len(rows)} drafts")
    return out


if __name__ == "__main__":
    transcribe(sys.argv[1])
