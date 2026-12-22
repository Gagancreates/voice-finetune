#!/usr/bin/env python3
"""Recordings in, training manifests out.

usage: prep.py            uses data/raw/{free,convo,script,emotion_<mood>}*
       prep.py --test     dry run on data/raw/meet*, writes to data/test/

Rerun it any time: a recording is only cut and transcribed again if its file changed,
and corrections made in review.py are always used over the drafts.

Writes to data/manifests:
  train_5.jsonl, train_10.jsonl, train_20.jsonl, train_full.jsonl   nested subsets
  val.jsonl        the held-out clips in the trainer's format
  heldout.jsonl    the last ~2 min of free talk, never trained on
  reference.json   the 8-15 s clip every zero-shot system gets
"""
import argparse, json, os, pathlib, random, re, subprocess, sys

from make_clips import CLEAN, cut
from transcribe import transcribe

EXT = {".m4a", ".wav", ".mov", ".mp4", ".aac", ".flac", ".qta", ".mp3", ".aif", ".aiff", ".aifc", ".caf"}
SIZES = (5, 10, 20)
REF_SHARE = 0.4          # the docs recommend 30-50% of rows with ref_audio


def load(clips, stem):
    rows = {r["audio"]: r for r in map(json.loads, (clips / f"{stem}.draft.jsonl").read_text().splitlines())}
    final = clips / f"{stem}.final.jsonl"
    if final.exists():
        for r in map(json.loads, final.read_text().splitlines()):
            if r["audio"] in rows:
                rows[r["audio"]] = r
    return list(rows.values())


def usable(r):
    words = len(r["text"].split())
    # Outside this range the text almost certainly doesn't match the audio.
    return not r.get("drop") and words >= 2 and 0.5 <= words / r["duration"] <= 6.5


def dump(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    args = ap.parse_args()
    raw = pathlib.Path("data/raw")
    clips = pathlib.Path("data/test/clips" if args.test else "data/clips")
    out = pathlib.Path("data/test/manifests" if args.test else "data/manifests")
    held_dir = pathlib.Path("data/test/heldout" if args.test else "data/heldout")
    for d in (clips, out, held_dir):
        d.mkdir(parents=True, exist_ok=True)
    pat = r"^(meet)" if args.test else r"^(free|convo|script|emotion_[a-z]+)"
    srcs = [p for p in sorted(raw.iterdir()) if p.suffix.lower() in EXT and re.match(pat, p.name)]
    if not srcs:
        sys.exit("No recordings found. Name them free*, convo*, script* or emotion_<mood>* in data/raw.")
    first = "meet" if args.test else "free"
    if not any(p.name.startswith(first) for p in srcs):
        sys.exit("Need at least one free* recording, because the held-out set comes from it.")

    train, free = [], []
    for p in srcs:
        seg = clips / f"{p.stem}.segments.jsonl"
        draft = clips / f"{p.stem}.draft.jsonl"
        if not seg.exists() or seg.stat().st_mtime < p.stat().st_mtime:
            final = clips / f"{p.stem}.final.jsonl"
            if final.exists():
                sys.exit(f"{p.name} changed, but {final} has your corrections. Move it away first.")
            for old in clips.glob(f"{p.stem}_[0-9][0-9][0-9].wav"):
                old.unlink()
            draft.unlink(missing_ok=True)
            cut(p, clips, squeeze=bool(re.match(r"(script|emotion_)", p.name)))
        if not draft.exists():
            transcribe(seg)
        rows = load(clips, p.stem)
        ok = [r for r in rows if usable(r)]
        if len(ok) < len(rows):
            print(f"{p.name}: skipped {len(rows) - len(ok)} clips (dropped, empty, or text doesn't fit)")
        mood = re.match(r"emotion_([a-z]+)", p.name)
        for r in ok:
            r["src"] = str(p)
            if mood:      # VoxCPM2's own style syntax: "(style)text"
                r["text"] = f"({mood[1]}){r['text']}"
        (free if p.name.startswith(first) else train).extend(ok)

    want = 20 if args.test else 120
    held, total = [], 0.0
    while free and total < want:
        held.insert(0, free.pop())
        total += held[0]["duration"]
    train += free
    if not train:
        sys.exit("Nothing left to train on after the held-out split.")

    pool = [r for r in free if 8 <= r["duration"] <= 15] or sorted(train, key=lambda r: -r["duration"])[:3]
    ref = max(pool, key=lambda r: (r.get("reviewed", False), r["min_p"]))
    (out / "reference.json").write_text(json.dumps({"audio": ref["audio"], "text": ref["text"]}, ensure_ascii=False))

    # Held-out clips at the recording's own quality, for the listening test.
    for old in held_dir.glob("*.wav"):
        old.unlink()
    for r in held:
        dst = held_dir / pathlib.Path(r["audio"]).name
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(r["start"]), "-t", str(r["duration"]),
                        "-i", r["src"], "-af", CLEAN, "-ac", "1", "-ar", "48000", str(dst)], check=True)
        r["original"] = str(dst)
    dump(out / "heldout.jsonl", [{k: r[k] for k in ("audio", "text", "duration", "original")} for r in held])
    # The trainer resolves audio paths against the manifest's own folder.
    rel = lambda r: os.path.relpath(r["audio"], out)
    dump(out / "val.jsonl", [{"audio": rel(r), "text": r["text"], "duration": r["duration"]} for r in held])

    rng = random.Random(0)
    rng.shuffle(train)
    secs, minutes = 0.0, sum(r["duration"] for r in train) / 60
    subsets = {}
    for i, r in enumerate(train, 1):
        secs += r["duration"]
        for m in SIZES:
            if m not in subsets and secs >= m * 60:
                subsets[m] = train[:i]
    subsets["full"] = train
    for name, rows in subsets.items():
        lines = []
        for r in rows:
            row = {"audio": rel(r), "text": r["text"], "duration": r["duration"]}
            others = [o for o in rows if o is not r and "/emotion_" not in o["audio"]]
            if others and rng.random() < REF_SHARE:      # refs come from the same subset
                o = rng.choice(others)
                row.update(ref_audio=rel(o), ref_duration=o["duration"])
            lines.append(row)
        dump(out / f"train_{name}.jsonl", lines)
        print(f"train_{name}: {len(rows)} clips, {sum(r['duration'] for r in rows) / 60:.1f} min")
    todo = sum(not r.get("reviewed") for r in train + held)
    print(f"held out: {len(held)} clips, {total:.0f}s. Training pool: {minutes:.1f} min.")
    if todo:
        print(f"{todo} transcripts are unchecked Whisper drafts. Run scripts/review.py, then this again.")


if __name__ == "__main__":
    main()
