"""Serve the CrossWatch pipeline explorer on this machine only.

    python3 demo/app/serve.py            # then open http://127.0.0.1:8000  (standard library only: any Python 3)
    python3 demo/app/serve.py --port 8080

Serves demo/app/static/ (the app) and data/demo_app/ (clips made by build.py), plus a small JSON API:
    GET  /api/videos             test videos (set03), whether the raw video is on disk, and the clips already built
    GET  /api/video?v=set03/...  every pedestrian with predictions in that video: frames, label, models right/total
    GET  /api/build              state of the running / last build (log tail)
    POST /api/build              {"video", "start", "seconds", "title"}: build a new clip with build.py
"""
import argparse
import csv
import json
import re
import subprocess
import sys
import threading
from functools import lru_cache
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

APP = Path(__file__).resolve().parent
ROOT = APP.parents[1]
sys.path.insert(0, str(ROOT))
from crosswatch import config as C  # noqa: E402

STATIC = APP / "static"
OUT = C.ROOT / "data" / "demo_app"
RUNS = {"pcpa": "pcpa", "tf": "opt_transformer_motion-depth_ens", "gru": "opt_gru_ped-ctx-scene-motion-depth_ens"}
# the traffic-light model, as demo/app/build.py picks it: the team's cloud runs, else the CPU retrain
_tfc = next((r for r in ("cloud_final_ens", "cpu_final_ens") if (C.RUNS_DIR / r / "test_preds.csv").exists()), None)
if _tfc:
    RUNS["tfc"] = _tfc
BUILD = {"proc": None, "id": None, "log": OUT / "_build.log", "lock": threading.Lock()}


@lru_cache(maxsize=1)
def predictions():
    """{(vid_id, pid): {"label", "frames": [last_frame...], "pcpa"/"tf"/"gru": number right}} from the test CSVs."""
    out = {}
    for k, run in RUNS.items():
        with open(C.RUNS_DIR / run / "test_preds.csv", newline="") as f:
            for row in csv.DictReader(f):
                if row["set_id"] != "set03":
                    continue
                e = out.setdefault((row["vid_id"], row["pid"]), {"label": int(row["label"]), "frames": set(),
                                                                  **{m: 0 for m in RUNS}})
                e["frames"].add(int(row["last_frame"]))
                e[k] += (float(row["prob"]) > 0.5) == (row["label"] == "1")
    return out


def videos():
    built = {}
    for p in OUT.glob("*/clip.json"):
        c = json.loads(p.read_text())
        built.setdefault(c["video"], []).append(c["id"])
    per_vid = {}
    for (vid, _), e in predictions().items():
        d = per_vid.setdefault(vid, [0, 0])
        d[0] += 1; d[1] += len(e["frames"])
    return [dict(video=f"set03/{vid}", local=C.clip_path("set03", vid).exists(), peds=n, samples=m,
                 built=built.get(f"set03/{vid}", [])) for vid, (n, m) in sorted(per_vid.items())]


def video_events(v):
    if not re.fullmatch(r"set03/video_\d{4}", v or ""):
        return None
    vid = v.split("/")[1]
    ev = [dict(pid=pid, first=min(e["frames"]), last=max(e["frames"]), label=e["label"], n=len(e["frames"]),
               **{k: e[k] for k in RUNS}) for (vd, pid), e in predictions().items() if vd == vid]
    return sorted(ev, key=lambda e: e["first"])


def build_python():
    """build.py needs torch & co.: use the demo env when it exists, whatever Python runs this server."""
    venv = C.ROOT / ".venv-demo" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    return str(venv) if venv.exists() else sys.executable


def build_state():
    p = BUILD["proc"]
    tail = BUILD["log"].read_text().splitlines()[-30:] if BUILD["log"].exists() else []
    return dict(running=p is not None and p.poll() is None, returncode=None if p is None else p.poll(),
                id=BUILD["id"], log=tail)


def start_build(body):
    v, title = str(body.get("video", "")), str(body.get("title", ""))[:120]
    try:
        start, seconds = int(body["start"]), float(body.get("seconds", 4))
    except (KeyError, TypeError, ValueError):
        return 400, {"error": "start (frame) and seconds are required"}
    if not re.fullmatch(r"set03/video_\d{4}", v) or start < 0 or not 1 <= seconds <= 12:
        return 400, {"error": "video must be set03/video_XXXX, start >= 0, seconds 1-12"}
    with BUILD["lock"]:
        if BUILD["proc"] is not None and BUILD["proc"].poll() is None:
            return 409, {"error": "a build is already running"}
        cid = f"{v.split('/')[1].replace('video_', 'v')}_{start}"
        OUT.mkdir(parents=True, exist_ok=True)
        cmd = [build_python(), str(APP / "build.py"), "--video", v, "--start", str(start), "--seconds", str(seconds),
               "--id", cid, "--title", title or f"{v} @ frame {start}"]
        log = open(BUILD["log"], "w")
        BUILD["proc"] = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=str(C.ROOT))
        BUILD["id"] = cid
    return 202, {"id": cid}


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(STATIC), **kw)

    def log_message(self, fmt, *args):                       # quiet: only errors
        if args and str(args[1])[:1] in "45":
            super().log_message(fmt, *args)

    def translate_path(self, path):
        p = urlparse(path).path
        if p.startswith("/data/"):
            rel = Path(p[len("/data/"):])
            if ".." in rel.parts:
                return str(STATIC / "__nope__")
            return str(OUT / rel)
        return super().translate_path(path)

    def end_headers(self):
        p = urlparse(self.path).path
        if p.endswith((".json", ".html", ".js", ".css")) or p.startswith("/api/"):
            self.send_header("Cache-Control", "no-store")
        else:
            self.send_header("Cache-Control", "max-age=3600")
        super().end_headers()

    def send_json(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        u = urlparse(self.path)
        if u.path == "/api/videos":
            return self.send_json(200, videos())
        if u.path == "/api/video":
            ev = video_events(parse_qs(u.query).get("v", [""])[0])
            return self.send_json(200 if ev is not None else 400, ev if ev is not None else {"error": "bad video"})
        if u.path == "/api/build":
            return self.send_json(200, build_state())
        return super().do_GET()

    def do_POST(self):
        if urlparse(self.path).path != "/api/build":
            return self.send_json(404, {"error": "not found"})
        n = int(self.headers.get("Content-Length", 0) or 0)
        try:
            body = json.loads(self.rfile.read(min(n, 10000)) or b"{}")
        except json.JSONDecodeError:
            return self.send_json(400, {"error": "bad json"})
        code, obj = start_build(body)
        return self.send_json(code, obj)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    if not (OUT / "index.json").exists():
        print("No clips built yet: run  .venv-demo/bin/python demo/app/build.py  first (or add one from the app).")
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    print(f"CrossWatch pipeline explorer: http://127.0.0.1:{a.port}   (Ctrl+C to stop)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
