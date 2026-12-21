#!/usr/bin/env python3
"""Build one HTML file for a blind A/B test to send to friends.

  blind_test.py build zeroshot_ref_text lora_full_s0075_ref
  blind_test.py tally CODE [CODE ...]

Listeners hear a real clip, then pick which of two generated clips sounds more like you.
At the end the page shows a short code to send back. Which side is which is stored only
in outputs/blind/key.json. The page holds recordings of your voice, so share it with care.
"""
import base64, json, math, pathlib, random, subprocess, sys

from common import SAMPLES, heldout

OUT = pathlib.Path("outputs/blind")
PAGE = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width">
<title>Which one sounds more like them?</title><style>body{font:18px/1.5 system-ui;max-width:560px;
margin:2rem auto;padding:0 1rem}audio{width:100%}button{font:inherit;padding:.6rem 1.2rem;margin:.5rem .5rem 0 0}
</style><h1>Which one sounds more like them?</h1><div id=m></div><script>const D=__DATA__;let i=0,s="";
function el(t,p){return Object.assign(document.createElement(t),p)}
function show(){m.replaceChildren();if(i==D.length){m.append(el("p",{textContent:"Thanks! Send this code back:"}),
el("h2",{textContent:s}));return}const q=D[i];m.append(el("p",{textContent:(i+1)+" of "+D.length+
". Listen to the real person, then to A and B. Judge the voice and the way they talk, not the words."}));
for(const [n,k] of [["Real person","r"],["A","a"],["B","b"]])m.append(el("p",{textContent:n}),
el("audio",{controls:true,src:"data:audio/mp4;base64,"+q[k]}));for(const c of "AB")
m.append(el("button",{textContent:c+" is closer",onclick(){s+=c;i++;show()}}))}show()</script>"""


def b64(path):
    # Same rate, loudness and codec for all clips, so nothing but the voice gives them away.
    tmp = OUT / "tmp.m4a"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(path), "-af", "loudnorm=I=-20:TP=-2",
                    "-ac", "1", "-ar", "24000", "-c:a", "aac", "-b:a", "96k", str(tmp)], check=True)
    data = base64.b64encode(tmp.read_bytes()).decode()
    tmp.unlink()
    return data


def build(x, y):
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random()
    names = sorted({p.name for p in (SAMPLES / x).glob("*.wav")} & {p.name for p in (SAMPLES / y).glob("*.wav")})
    if not names:
        sys.exit("The two systems have no sentences in common.")
    rng.shuffle(names)
    real = heldout()
    data, key = [], []
    for i, n in enumerate(names[:12]):
        pair = [x, y]
        rng.shuffle(pair)
        # Never play the real version of the sentence being judged.
        choices = [r for j, r in enumerate(real) if n != f"held_{j:02d}.wav"] or real
        data.append({"r": b64(choices[i % len(choices)]["original"]),
                     "a": b64(SAMPLES / pair[0] / n), "b": b64(SAMPLES / pair[1] / n)})
        key.append({"item": n, "A": pair[0], "B": pair[1]})
    (OUT / "test.html").write_text(PAGE.replace("__DATA__", json.dumps(data)))
    (OUT / "key.json").write_text(json.dumps(key, indent=1))
    print(f"{OUT}/test.html, {len(key)} questions")


def tally(codes):
    key = json.loads((OUT / "key.json").read_text())
    wins = {key[0]["A"]: 0, key[0]["B"]: 0}
    for c in codes:
        c = c.strip().upper()
        if len(c) != len(key) or set(c) - {"A", "B"}:
            sys.exit(f"bad code: {c}")
        for ch, k in zip(c, key):
            wins[k[ch]] += 1
    n, top = sum(wins.values()), max(wins.values())
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(top, n + 1)) / 2 ** n)
    for s, w in wins.items():
        print(f"{s}: {w}/{n} ({w / n:.0%})")
    print(f"sign test p = {p:.3f} (treats answers as independent, so read it as optimistic)")


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "build":
        build(*sys.argv[2:])
    elif len(sys.argv) > 2 and sys.argv[1] == "tally":
        tally(sys.argv[2:])
    else:
        sys.exit(__doc__)
