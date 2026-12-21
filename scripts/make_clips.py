#!/usr/bin/env python3
"""Cut a mostly-silent recording into speech clips for VoxCPM2.

usage: make_clips.py data/raw/foo.m4a data/clips [--thr -40]

Speech regions come from ffmpeg silencedetect. Regions separated by short gaps are
merged into one clip, so natural pauses survive, up to MAX_LEN. Clips are written as
16 kHz mono PCM WAV, the VoxCPM2 encoder input rate.
"""
import argparse, json, pathlib, re, subprocess

MIN_REGION = 0.25   # shorter blips are clicks or noise
MERGE_GAP = 1.2     # keep pauses up to this long inside a clip
MIN_LEN, MAX_LEN = 3.0, 15.0
PAD = 0.15          # kept on each side; the docs want trailing silence < 0.5 s


def speech_regions(path, thr):
    err = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-i", path, "-af",
         f"silencedetect=noise={thr}dB:d=0.3", "-f", "null", "-"],
        capture_output=True, text=True, check=True).stderr
    total = float(subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
        capture_output=True, text=True, check=True).stdout)
    regions, pos = [], 0.0
    for kind, t in re.findall(r"silence_(start|end): (-?[0-9.]+)", err):
        t = max(0.0, float(t))
        if kind == "start":
            regions.append((pos, t))
            pos = total
        else:
            pos = t
    regions.append((pos, total))
    return [(a, b) for a, b in regions if b - a >= MIN_REGION], total


def group(regions):
    out = []
    for a, b in regions:
        if out and a - out[-1][1] <= MERGE_GAP and b - out[-1][0] <= MAX_LEN:
            out[-1][1] = b
        else:
            out.append([a, b])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("outdir")
    ap.add_argument("--thr", type=float, default=-40)
    args = ap.parse_args()
    out = pathlib.Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    stem = pathlib.Path(args.src).stem

    regions, total = speech_regions(args.src, args.thr)
    groups = group(regions)
    rows, short = [], []
    for a, b in groups:
        a, b = max(0.0, a - PAD), min(total, b + PAD)
        if b - a < MIN_LEN:
            short.append(b - a)
            continue
        dst = out / f"{stem}_{len(rows):03d}.wav"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", args.src, "-ss", f"{a:.3f}",
                        "-t", f"{b - a:.3f}", "-ac", "1", "-ar", "16000",
                        "-c:a", "pcm_s16le", str(dst)], check=True)
        rows.append({"audio": str(dst), "start": round(a, 2), "duration": round(b - a, 2)})
    with open(out / f"{stem}.segments.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    for r in rows:
        print(f"{r['audio']}  start={r['start']:.1f}  {r['duration']:.1f}s")
    print(f"kept {len(rows)} clips, {sum(r['duration'] for r in rows):.0f}s; "
          f"dropped {len(short)} under {MIN_LEN}s, {sum(short):.0f}s; source {total:.0f}s")


if __name__ == "__main__":
    main()
