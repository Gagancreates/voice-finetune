#!/usr/bin/env python3
"""Draft verbatim transcripts for clips with whisper.cpp large-v3.

usage: transcribe.py data/clips/foo.segments.jsonl

Writes foo.draft.jsonl next to it, with audio, text, duration and min_p (the lowest
token probability in the clip). Whisper tends to drop fillers, so every row still
has to be checked by ear before training.
"""
import json, pathlib, subprocess, sys, tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODEL = ROOT / "models" / "ggml-large-v3.bin"
# A disfluent prompt nudges Whisper into keeping fillers and repeats.
PROMPT = "Um, so, uh, yeah, I- I was like, hmm, you know, uh, let me, let me think, umm, okay."


def main():
    seg = pathlib.Path(sys.argv[1])
    rows = [json.loads(line) for line in seg.read_text().splitlines()]
    with tempfile.TemporaryDirectory() as tmp:
        cmd = ["whisper-cli", "-m", str(MODEL), "-l", "en", "-bs", "5", "-bo", "5",
               "--prompt", PROMPT, "-ojf", "-np"]
        for i, r in enumerate(rows):
            cmd += ["-f", r["audio"], "-of", f"{tmp}/{i}"]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        out = seg.with_name(seg.name.replace(".segments.", ".draft."))
        with open(out, "w") as f:
            for i, r in enumerate(rows):
                raw = pathlib.Path(f"{tmp}/{i}.json").read_text(errors="replace")
                parts = json.loads(raw)["transcription"]
                text = " ".join(p["text"].strip() for p in parts).strip()
                ps = [t["p"] for p in parts for t in p["tokens"]
                      if not t["text"].startswith("[_")]
                row = {"audio": r["audio"], "text": text, "duration": r["duration"],
                       "min_p": round(min(ps), 2) if ps else 0}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                print(f"{pathlib.Path(r['audio']).stem[-3:]} {r['duration']:5.1f}s p={row['min_p']:.2f}  {text}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
