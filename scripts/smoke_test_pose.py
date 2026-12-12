"""Smoke test of the pose pipeline on 3 clips (one per split), before the full run.

    python scripts/smoke_test_pose.py                     # downloads the 3 clips if missing (~4 GB)
    python scripts/smoke_test_pose.py --model yolov8n-pose --epochs 3

Steps: unit checks -> sample index (3 clips) -> depth features -> YOLOv8-pose keypoints from video ->
pose quality report (per body part, per pedestrian size) -> train + test the fusion Transformer (--opt recipe)
on motion+depth and on motion+depth+pose.
Uses data/cache_smoke and runs_smoke, never the full-dataset cache. With 3 clips the scores only show that the
pipeline runs; they say nothing about whether pose helps.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from crosswatch import config as C  # noqa: E402
from smoke_test import CLIPS, download  # noqa: E402

QUALITY = r'''
import numpy as np
from crosswatch import samples as S, pose as P
for split in ("train", "val", "test"):
    s = S.load(split)
    kp = P.load_keypoints(s, "{model}")
    h = (s["bbox"][..., 3] - s["bbox"][..., 1])
    found = (kp[..., 2] > 0).any(-1)
    print(f"{{split:5s}} {{len(s['label']):4d}} samples: pose in {{found.mean():.1%}} of frames;", " ".join(
        f"{{p}} {{(kp[..., j, 2] > 0).mean():.0%}}" for p, j in P.PARTS.items()))
    for lo, hi in [(0, 80), (80, 120), (120, 200), (200, 2000)]:
        m = (h >= lo) & (h < hi)
        if m.any():
            print(f"      box {{lo:>3}}-{{hi:<4}}px: {{m.sum():5d}} frames, pose {{found[m].mean():.0%}},", " ".join(
                f"{{p}} {{(kp[m][:, j, 2] > 0).mean():.0%}}" for p, j in P.PARTS.items()))
    f = P.pose_features(s, "{model}", verbose=False)
    assert f.shape == (len(s["label"]), 16, P.POSE_DIM) and np.isfinite(f).all()
print("pose features OK, dim", P.POSE_DIM)
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolov8m-pose")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--vis", type=int, default=12)
    a = ap.parse_args()

    cache, runs = ROOT / "data" / "cache_smoke", ROOT / "runs_smoke"
    env = dict(os.environ, CW_CACHE=str(cache), CW_RUNS=str(runs), CW_POSE_SRC=a.model)
    videos = ",".join(CLIPS.values())
    py = sys.executable
    if not (C.PIE_PATH / "annotations").exists():
        sys.exit("Run `bash setup.sh` first.")
    print("== clips")
    for split, rel in CLIPS.items():
        dest = C.CLIPS_DIR / f"{rel}.mp4"
        print(f"  {rel} ({split}): present") if dest.exists() else download(rel, dest)

    train = [py, "scripts/train.py", "--model", "transformer", "--opt", "--epochs", str(a.epochs)]
    steps = [
        ("unit checks (pose features)", [py, "tests/test_pose_features.py"]),
        ("sample index (3 clips)", [py, "-m", "crosswatch.samples", "--videos", videos]),
        ("depth features", [py, "-m", "crosswatch.depth"]),
        ("YOLOv8-pose keypoints", [py, "scripts/extract_pose.py", "--model", a.model, "--vis", str(a.vis)]),
        ("pose quality report", [py, "-c", QUALITY.format(model=a.model)]),
        ("train + test motion,depth", [*train, "--inputs", "motion,depth", "--name", "smoke_tf_motion-depth"]),
        ("train + test motion,depth,pose", [*train, "--inputs", "motion,depth,pose",
                                            "--name", "smoke_tf_motion-depth-pose"]),
    ]
    log = runs / "smoke_test_pose.log"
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
                if name == "pose quality report" or any(k in line for k in (
                        "TEST", "samples", "pedestrian-frames", "passed", "pose[", "on cuda", "on mps", "on cpu")):
                    print("  " + line.rstrip()[:170], flush=True)
            p.wait()
            done.append((name, time.time() - t, p.returncode == 0))
            if p.returncode != 0:
                print("\n".join("  ! " + l for l in tail))
                sys.exit(f"\nPOSE SMOKE TEST FAILED at '{name}' (full log: {log})")

    print("\n== summary")
    for name, sec, ok in done:
        print(f"  {'OK ' if ok else 'ERR'} {name:34s} {sec / 60:6.1f} min")
    for n in ("smoke_tf_motion-depth", "smoke_tf_motion-depth-pose"):
        m = json.loads((runs / n / "metrics.json").read_text())["overall"]
        print(f"  {n:28s} acc {m['acc']:.3f}  f1 {m['f1']:.3f}  auc {m['auc']:.3f}  (3 clips: plumbing only)")
    print(f"\nPOSE SMOKE TEST PASSED\n  overlays: {cache / 'pose_vis'}\n  log:      {log}")


if __name__ == "__main__":
    main()
