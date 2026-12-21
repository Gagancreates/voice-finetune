#!/usr/bin/env python3
"""Listen to each clip and fix its transcript in the browser.

usage: review.py [clips_dir]      then open http://localhost:8765

Saves to <recording>.final.jsonl after every edit. Drafts are never changed. Clips are
listed least confident first. "Drop" removes a clip from training.
"""
import http.server, json, pathlib, sys

DIR = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "data/clips").resolve()
PAGE = """<!doctype html><meta charset=utf-8><title>Transcript review</title>
<style>body{font:16px/1.5 system-ui;max-width:820px;margin:2rem auto;padding:0 1rem}
.c{border-bottom:1px solid #8884;padding:1rem 0}.c.done{opacity:.5}textarea{width:100%;font:inherit;
box-sizing:border-box}audio{width:100%}small{color:#888}</style>
<h1>Transcript review</h1><p>Type exactly what you hear, ums and repeats included.
Tab out of the box to save. <b id=n></b></p><div id=l></div><script>
let R=[];const left=()=>n.textContent=R.filter(r=>!r.reviewed).length+" of "+R.length+" left";
async function save(r,d){await fetch("save",{method:"POST",headers:{"X-Review":"1"},body:JSON.stringify(r)});
r.reviewed=true;d.className="c done";left()}
fetch("rows").then(r=>r.json()).then(x=>{R=x;left();for(const r of R){const d=document.createElement("div");
d.className="c"+(r.reviewed?" done":"");const a=document.createElement("audio");a.controls=true;
a.preload="none";a.src="wav/"+r.name;const t=document.createElement("textarea");t.rows=2;t.value=r.text;
t.onchange=()=>{r.text=t.value.trim();save(r,d)};const ok=document.createElement("button");
ok.textContent="Correct";ok.onclick=()=>{r.text=t.value.trim();r.drop=false;save(r,d)};
const no=document.createElement("button");no.textContent="Drop";no.onclick=()=>{r.drop=true;save(r,d)};
const s=document.createElement("small");s.textContent=" "+r.name+"  confidence "+r.min_p;
d.append(a,t,ok," ",no,s);l.append(d)}})</script>"""


def rows():
    out = {}
    for kind in ("draft", "final"):           # final overrides draft
        for f in sorted(DIR.glob(f"*.{kind}.jsonl")):
            for line in f.read_text().splitlines():
                r = json.loads(line)
                r["name"] = pathlib.Path(r["audio"]).name
                r["set"] = f.name.split(f".{kind}.")[0]
                out[r["name"]] = r
    return out


class H(http.server.BaseHTTPRequestHandler):
    def send(self, body, ctype, code=200):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            self.send(PAGE.encode(), "text/html")
        elif self.path == "/rows":
            rs = sorted(rows().values(), key=lambda r: (r.get("reviewed", False), r["min_p"]))
            self.send(json.dumps(rs).encode(), "application/json")
        elif self.path.startswith("/wav/") and self.path[5:] in rows():
            self.send((DIR / self.path[5:]).read_bytes(), "audio/wav")
        else:
            self.send(b"not found", "text/plain", 404)

    def do_POST(self):
        if self.headers.get("X-Review") != "1":   # blocks cross-site form posts
            return self.send(b"no", "text/plain", 403)
        new = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        cur = rows().get(new.get("name"))
        if not cur:
            return self.send(b"unknown clip", "text/plain", 404)
        f = DIR / f"{cur['set']}.final.jsonl"
        done = {}
        if f.exists():
            done = {json.loads(x)["audio"]: json.loads(x) for x in f.read_text().splitlines()}
        keep = {k: cur[k] for k in ("audio", "start", "duration", "min_p")}
        done[cur["audio"]] = {**keep, "text": new["text"], "drop": bool(new.get("drop")), "reviewed": True}
        f.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in done.values()))
        self.send(b"ok", "text/plain")

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    print(f"{len(rows())} clips. Open http://localhost:8765")
    http.server.HTTPServer(("127.0.0.1", 8765), H).serve_forever()
