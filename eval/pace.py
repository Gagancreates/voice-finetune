"""Pitch-preserving pace control: stretch a clip so it speaks at a target words per second.
VoxCPM2 has no speed setting and talks faster than gagan (about 3.5 vs 2.7 words/s); he picked 3.2."""
import re, subprocess

import librosa

FILLERS = {"um", "umm", "uh", "uhh", "hmm", "mm", "ah", "er", "erm"}


def words(t):
    t = re.sub(r"^\([a-z ]+\)", "", t.lower()).replace("’", "'")
    return [w for w in re.sub(r"[^a-z0-9' ]+", " ", t).split() if w not in FILLERS]


def wps(path, text):
    x, sr = librosa.load(str(path), sr=16000)
    x, _ = librosa.effects.trim(x, top_db=40)
    return len(words(text)) / (len(x) / 16000)


def pace(src, dst, text, target=3.2, lo=0.7, hi=1.1):
    """Returns the tempo used. Never speeds up by more than 10% or slows by more than 30%."""
    t = min(hi, max(lo, target / wps(src, text)))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-af", f"atempo={t:.4f}", str(dst)], check=True)
    return t
