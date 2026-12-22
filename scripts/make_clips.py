#!/usr/bin/env python3
"""Cut a recording into 3-15 s speech clips (48 kHz mono WAV, at the recording's full quality).

usage: make_clips.py data/raw/foo.m4a data/clips

Speech is found from frame energy, with a threshold set from the file's own noise floor
and speech level. Pauses up to MERGE_GAP stay inside a clip so pacing survives. Speech
with no usable pause is split at its quietest point. One gain per file brings it to a
common loudness without changing its dynamics.
"""
import argparse, json, pathlib, re, subprocess, wave

import numpy as np

SR, HOP = 16000, 320            # analysis rate, 20 ms frames
OUT_SR = 48000                  # clips keep full quality; VoxCPM2's loader resamples to 16 kHz itself
K = OUT_SR // SR
# Light cleanup gagan picked (version B, 2026-12-22): rumble filter + gentle noise reduction.
CLEAN = "highpass=f=70,afftdn=nr=8:nf=-60:tn=1"
MIN_REGION, MIN_PAUSE = 0.2, 0.3
MERGE_GAP = 1.2
MIN_LEN, MAX_LEN = 3.0, 15.0
SQUEEZE_GAP = 4.0                 # longest pause squeeze will join across
PAD = 0.15                      # the docs want trailing silence < 0.5 s
TARGET_LUFS, PEAK_CEIL = -23.0, 0.89


def load(path, sr=SR, af="anull"):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(sr), "-af", af,
                          "-f", "f32le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32)


def loudness(path):
    err = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-af", "ebur128",
                          "-f", "null", "-"], capture_output=True, text=True, check=True).stderr
    return float(re.findall(r"I:\s+(-?[0-9.]+) LUFS", err)[-1])


def frame_db(x):
    n = len(x) // HOP
    rms = np.sqrt((x[:n * HOP].reshape(n, HOP).astype(np.float64) ** 2).mean(1))
    return 20 * np.log10(rms + 1e-6)


def threshold(db):
    speech = np.percentile(db[db > db.max() - 40], 80)
    floor = np.percentile(db, 10)
    return float(np.clip(floor + 10, speech - 30, speech - 15))


def regions(db, thr):
    """Frame ranges of speech, bridging gaps under MIN_PAUSE and dropping blips."""
    edges = np.flatnonzero(np.diff(np.r_[0, (db > thr).astype(int), 0]))
    out = []
    for a, b in edges.reshape(-1, 2):
        if out and (a - out[-1][1]) * HOP / SR < MIN_PAUSE:
            out[-1][1] = int(b)
        else:
            out.append([int(a), int(b)])
    return [r for r in out if (r[1] - r[0]) * HOP / SR >= MIN_REGION]


def split_long(a, b, db):
    limit = int((MAX_LEN - 2 * PAD) * SR / HOP)
    if b - a <= limit:
        return [[a, b]]
    lo = a + int(MIN_LEN * SR / HOP)
    hi = min(a + limit, b - int(MIN_LEN * SR / HOP))
    smooth = np.convolve(db, np.ones(5) / 5, "same")
    cut = lo + int(np.argmin(smooth[lo:hi]))
    return [[a, cut]] + split_long(cut, b, db)


def segment(db):
    pieces = [p for a, b in regions(db, threshold(db)) for p in split_long(a, b, db)]
    limit, gap = (MAX_LEN - 2 * PAD) * SR / HOP, MERGE_GAP * SR / HOP
    out = []
    for a, b in pieces:
        if out and a - out[-1][1] <= gap and b - out[-1][0] <= limit:
            out[-1][1] = b
        else:
            out.append([a, b])
    return out


def cut(src, outdir, squeeze=False):
    """Write the clips and <stem>.segments.jsonl. Returns the rows.

    squeeze joins lines that are too short on their own (script and emotion reads, with
    their 2 s pauses) into one clip with a natural 0.3 s gap. Free talk is left as spoken.
    """
    out, stem = pathlib.Path(outdir), pathlib.Path(src).stem
    out.mkdir(parents=True, exist_ok=True)
    x = load(src)
    hq = load(src, OUT_SR, CLEAN)     # cut points still come from the untouched audio
    db = frame_db(x)
    segs, pad = segment(db), int(PAD * SR)
    gain = 10 ** ((TARGET_LUFS - loudness(src)) / 20)
    spans, prev_end = [], 0
    for i, (a, b) in enumerate(segs):
        nxt = segs[i + 1][0] * HOP if i + 1 < len(segs) else len(x)
        # Pad, but never past the midpoint of the gap, so neighbours don't share audio.
        spans.append((max(a * HOP - pad, (prev_end + a * HOP) // 2), min(b * HOP + pad, (b * HOP + nxt) // 2)))
        prev_end = b * HOP
    groups = []
    for s, e in spans:
        g = groups[-1] if groups else None
        size = sum(b - a for a, b in g) if g else 0
        if (squeeze and g and size < (MIN_LEN + 1) * SR and s - g[-1][1] <= SQUEEZE_GAP * SR
                and size + e - s <= MAX_LEN * SR):
            g.append((s, e))
        else:
            groups.append([(s, e)])
    rows, short = [], 0.0
    for g in groups:
        clip = np.concatenate([hq[s * K:e * K] for s, e in g]) * gain
        dur = len(clip) / OUT_SR
        if dur < MIN_LEN:
            short += dur
            continue
        peak = np.abs(clip).max()
        if peak > PEAK_CEIL:
            clip = clip * (PEAK_CEIL / peak)
        path = out / f"{stem}_{len(rows):03d}.wav"
        with wave.open(str(path), "wb") as w:
            w.setparams((1, 3, OUT_SR, 0, "NONE", ""))
            pcm = np.round(clip * 8388607).astype("<i4")      # 24-bit
            w.writeframes(pcm.view(np.uint8).reshape(-1, 4)[:, :3].tobytes())
        row = {"audio": str(path), "start": round(g[0][0] / SR, 3), "duration": round(dur, 3)}
        if len(g) > 1:
            row["joined"] = len(g)
        rows.append(row)
    with open(out / f"{stem}.segments.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    kept = sum(r["duration"] for r in rows)
    print(f"{stem}: {len(rows)} clips, {kept / 60:.1f} min kept, {short:.0f}s of fragments "
          f"under {MIN_LEN:.0f}s dropped, source {len(x) / SR / 60:.1f} min, "
          f"threshold {threshold(db):.0f} dB, clipped samples {(np.abs(x) > 0.999).sum()}")
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("outdir")
    ap.add_argument("--squeeze", action="store_true")
    a = ap.parse_args()
    cut(a.src, a.outdir, a.squeeze)
