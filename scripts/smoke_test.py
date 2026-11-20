"""End-to-end smoke test: runs the whole pipeline on 3 clips (one per split) in a few minutes to an hour.

    python scripts/smoke_test.py                 # downloads the 3 clips if missing (~4 GB)
    python scripts/smoke_test.py --synthetic     # no download: fake clips (checks plumbing only; scores meaningless)

Uses its own folders (data/cache_smoke, runs_smoke; synthetic clips in data/clips_synthetic) so it never
touches the full-dataset cache or your real clips.
Each step must succeed; outputs: runs_smoke/results.md and a demo video in runs_smoke/.
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from crosswatch import config as C  # noqa: E402

CLIPS = {"train": "set04/video_0007", "val": "set06/video_0002", "test": "set03/video_0010"}
URL = "https://data.nvision2.eecs.yorku.ca/PIE_dataset/PIE_clips/{}.mp4"


def download(rel, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(".mp4.part")
    print(f"  downloading {rel} ...", flush=True)
    with urllib.request.urlopen(URL.format(rel)) as r, open(part, "wb") as f:
        total, got = int(r.headers.get("Content-Length", 0)), 0
        while chunk := r.read(1 << 22):
            f.write(chunk); got += len(chunk)
            if total:
                print(f"\r  {rel}: {got / 1e9:.2f} / {total / 1e9:.2f} GB", end="", flush=True)
    print()
    part.rename(dest)


def synthetic(rel, dest, seconds=620):
    """Stand-in clip (1920x1080, 30 fps) long enough to cover every annotated frame. Plumbing check only."""
    if not shutil.which("ffmpeg"):
        sys.exit("ffmpeg is needed for --synthetic (brew install ffmpeg / apt install ffmpeg)")
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"  generating synthetic {rel} (~2-4 min) ...", flush=True)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=1920x1080:rate=30",
                    "-t", str(seconds), "-c:v", "libx264", "-preset", "ultrafast", "-crf", "35", str(dest)], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true", help="use generated stand-in clips instead of downloading")
    ap.add_argument("--pcpa-epochs", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=5, help="epochs for the DINOv2 GRU / Transformer")
    ap.add_argument("--dinov2-args", default="", help="extra args for extract_dinov2.py, e.g. '--batch 32'")
    a = ap.parse_args()

    env = dict(os.environ, CW_CACHE=str(ROOT / "data" / "cache_smoke"), CW_RUNS=str(ROOT / "runs_smoke"))
    clips_dir = C.CLIPS_DIR
    if a.synthetic:            # keep fake clips away from the real ones
        clips_dir = ROOT / "data" / "clips_synthetic"
        env["CW_CLIPS"] = str(clips_dir)
    videos = ",".join(CLIPS.values())
    py = sys.executable

    if not (C.PIE_PATH / "annotations").exists() or not C.PAB_DIR.exists():
        sys.exit("Run `bash setup.sh` first.")
    print("== clips")
    for split, rel in CLIPS.items():
        dest = clips_dir / f"{rel}.mp4"
        if dest.exists():
            print(f"  {rel} ({split}): present")
        elif a.synthetic:
            synthetic(rel, dest)
        else:
            download(rel, dest)

    steps = [
        ("sample index (3 clips)", [py, "-m", "crosswatch.samples", "--videos", videos]),
        ("samples == PAB's", [py, "tests/check_samples.py", "--videos", videos]),
        ("PCPA crops from video", [py, "scripts/extract_crops.py"]),
        ("DINOv2 embeddings", [py, "scripts/extract_dinov2.py", *a.dinov2_args.split()]),
        ("train + test PCPA", [py, "scripts/train_pcpa.py", "--epochs", str(a.pcpa_epochs)]),
        ("train + test DINOv2+GRU", [py, "scripts/train.py", "--model", "gru", "--epochs", str(a.epochs),
                                     "--name", "dinov2_gru"]),
        ("train + test DINOv2+Transformer", [py, "scripts/train.py", "--model", "transformer",
                                             "--epochs", str(a.epochs), "--name", "dinov2_transformer"]),
        ("comparison table", [py, "scripts/compare.py", "--runs", "pcpa,dinov2_gru,dinov2_transformer",
                              "--out", str(ROOT / "runs_smoke" / "results.md")]),
        ("demo video", [py, "scripts/demo.py", "--runs", "pcpa,dinov2_gru,dinov2_transformer",
                        "--video", CLIPS["test"], "--seconds", "30"]),
    ]
    log = ROOT / "runs_smoke" / "smoke_test.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    done = []
    with open(log, "w") as lf:
        for name, cmd in steps:
            print(f"== {name}", flush=True)
            t = time.time()
            p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            tail = []
            for line in p.stdout:
                lf.write(line)
                tail = (tail + [line.rstrip()])[-15:]
                if any(k in line for k in ("TEST", "IDENTICAL", "MISMATCH", "samples", "epoch", "wrote", "crops", "|")):
                    print("  " + line.rstrip()[:160], flush=True)
            p.wait()
            done.append((name, time.time() - t, p.returncode == 0))
            if p.returncode != 0:
                print("\n".join("  ! " + l for l in tail))
                print(f"\nSMOKE TEST FAILED at '{name}' (full log: {log})")
                sys.exit(1)

    print("\n== summary")
    for name, sec, ok in done:
        print(f"  {'OK ' if ok else 'ERR'} {name:34s} {sec / 60:6.1f} min")
    note = " (synthetic clips: plumbing verified, scores meaningless)" if a.synthetic else ""
    print(f"\nSMOKE TEST PASSED{note}\n  results: runs_smoke/results.md\n  demo:    runs_smoke/demo_*.mp4\n  log:     {log}")


if __name__ == "__main__":
    main()
