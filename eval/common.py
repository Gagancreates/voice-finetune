"""Shared by the generation, scoring and blind-test scripts. Run them from the repo root."""
import json, os, pathlib

MANIFESTS = pathlib.Path(os.environ.get("MANIFESTS", "data/manifests"))
SAMPLES = pathlib.Path(os.environ.get("SAMPLES", "outputs/samples"))   # <system>/<item>.wav


def heldout():
    return [json.loads(x) for x in (MANIFESTS / "heldout.jsonl").read_text().splitlines()]


def reference():
    return json.loads((MANIFESTS / "reference.json").read_text())


def items(limit=None):
    """(id, text). New sentences and held-out lines are interleaved so a limit gets both.
    ITEMS=path/to/file.tsv (id<TAB>text per line) replaces them, for one-off clips."""
    if os.environ.get("ITEMS"):
        rows = pathlib.Path(os.environ["ITEMS"]).read_text().splitlines()
        return [tuple(r.split("\t", 1)) for r in rows if r.strip()][:limit]
    new = [(f"new_{i:02d}", t) for i, t in
           enumerate(pathlib.Path("eval/sentences.txt").read_text().splitlines()) if t.strip()]
    held = [(f"held_{i:02d}", r["text"]) for i, r in enumerate(heldout())][:12]
    para_file = pathlib.Path("eval/paragraphs.txt")
    paras = [(f"para_{i:02d}", t) for i, t in
             enumerate(para_file.read_text().splitlines() if para_file.exists() else []) if t.strip()]
    mixed = []
    for i in range(max(len(new), len(held))):
        mixed += new[i:i + 1] + held[i:i + 1]
    return (mixed + paras)[:limit]
