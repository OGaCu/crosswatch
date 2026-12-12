"""Presentation demo: the same dashcam clip in a 2x2 grid, one panel per model plus the ground truth.

    python scripts/demo_compare.py --video set03/video_0010 --start 12040 --seconds 16 \
        --runs pcpa,dinov2_gru_s1,dinov2_tf_s1 --labels "PCPA (baseline),DINOv2 + GRU,DINOv2 + Transformer"

Top-left (ground truth): red box = will cross, blue = won't; countdown to the crossing onset.
Add --undistort for the fisheye-corrected 960x540 view (crosswatch/undistort.py; crops the far left/right edges).
Add --pose [yolov8m-pose] to draw the YOLOv8 2D skeleton of every annotated pedestrian on all panels
(head magenta, torso green, arms blue, feet orange), estimated live on each frame.
Model panels: box green = the model's latest prediction is right, red = wrong (threshold 0.5). Each header shows the running count of correct predictions in this clip
segment, and the model's whole-test-set accuracy / AUC from metrics.json. Gray box = no prediction yet.
"""
import argparse
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crosswatch import config as C  # noqa: E402
from crosswatch import samples as S  # noqa: E402

GREEN, RED, BLUE, GRAY, WHITE = (60, 200, 60), (40, 40, 230), (230, 150, 40), (150, 150, 150), (255, 255, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="exactly 3 run names under runs/")
    ap.add_argument("--labels", default=None, help="display names, comma-separated, same order as --runs")
    ap.add_argument("--video", required=True, help="setXX/video_XXXX (test split)")
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--seconds", type=int, default=15)
    ap.add_argument("--slow", type=float, default=1.0, help="playback slow-down factor (2 = half speed)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--undistort", action="store_true",
                    help="show the fisheye-corrected 960x540 pinhole view (crops the far left/right edges)")
    ap.add_argument("--pose", nargs="?", const="yolov8m-pose", default=None,
                    help="draw YOLOv8 pose skeletons (optionally name the model, default yolov8m-pose)")
    a = ap.parse_args()
    runs = a.runs.split(",")
    labels = a.labels.split(",") if a.labels else runs
    assert len(runs) == 3 == len(labels), "need exactly 3 runs (and 3 labels)"
    set_id, vid_id = a.video.split("/")
    start, end = a.start, a.start + a.seconds * C.FPS

    test = S.load("test")
    sel = (test["set_id"] == set_id) & (test["vid_id"] == vid_id)
    if not sel.any():
        sys.exit(f"{a.video} has no test samples")
    label = {p: int(l) for p, l in zip(test["pid"][sel], test["label"][sel])}
    event = {p: int(e) for p, e in zip(test["pid"][sel], test["event_frame"][sel])}

    db = C.pie_interface()(data_path=str(C.PIE_PATH)).generate_database()
    boxes = defaultdict(list)                                  # frame -> [(pid, bbox)]
    for pid in label:
        an = db[set_id][vid_id]["ped_annotations"][pid]
        for f, b in zip(an["frames"], an["bbox"]):
            if start <= f < end:
                boxes[f].append((pid, b))

    preds = defaultdict(list)                                  # frame -> [(run_idx, pid, prob)]
    summary = []
    for ri, r in enumerate(runs):
        df = pd.read_csv(C.RUNS_DIR / r / "test_preds.csv", dtype={"pid": str})
        df = df[(df.set_id == set_id) & (df.vid_id == vid_id)]
        for row in df.itertuples():
            preds[int(row.last_frame)].append((ri, row.pid, row.prob))
        m = json.loads((C.RUNS_DIR / r / "metrics.json").read_text())["overall"]
        summary.append(f"green = right, red = wrong   |   full test set: acc {m['acc']:.2f}  AUC {m['auc']:.2f}")

    out = Path(a.out or C.RUNS_DIR / f"demo_compare_{set_id}_{vid_id}_{start}{'_pose' if a.pose else ''}.mp4")
    raw = out.with_suffix(".raw.mp4")
    pw, ph = 768, 432                                          # panel size (16:9)
    hdr = 70
    vw = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), C.FPS / a.slow, (2 * pw, 2 * (ph + hdr)))
    und = None
    if a.undistort:
        from crosswatch.undistort import Undistorter
        und = Undistorter()
    est = None
    if a.pose:
        from crosswatch.pose_overlay import PoseEstimator, draw_skeleton, legend
        est = PoseEstimator(a.pose)
    cap = cv2.VideoCapture(str(C.clip_path(set_id, vid_id)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    latest = {}                                                # (ri, pid) -> prob
    score = [[0, 0] for _ in runs]                             # [correct, total] in this segment
    for f in range(start, end):
        ok, img = cap.read()
        if not ok:
            break
        fb = boxes.get(f, [])
        kps = est.estimate(img, fb) if est is not None else {}  # on the raw frame, where YOLO and the boxes live
        if und is not None:
            img = und.frame(img)
            fb = [(pid, ub) for pid, ub in ((pid, und.box(b)) for pid, b in fb) if ub is not None]
        for pid, kp in kps.items():
            if und is not None:
                kp = np.concatenate([und.points(kp[:, :2]), kp[:, 2:]], 1)
            draw_skeleton(img, kp, thickness=max(2, img.shape[1] // 400))
        if est is not None:
            legend(img, (img.shape[1] - int(img.shape[1] * 0.3), int(img.shape[0] * 0.07)), img.shape[1] / 1300)
        for ri, pid, p in preds.get(f, []):
            latest[(ri, pid)] = p
            score[ri][0] += int((p > 0.5) == bool(label[pid])); score[ri][1] += 1

        panels = [panel_truth(img, fb, label, event, f)]
        for ri in range(3):
            panels.append(panel_model(img, fb, label, latest, ri))
        heads = [("Ground truth", "red = will cross   blue = won't cross", WHITE)]
        for ri in range(3):
            c, t = score[ri]
            heads.append((f"{labels[ri]}   {c}/{t} correct" if t else labels[ri], summary[ri], WHITE))

        frame = np.zeros((2 * (ph + hdr), 2 * pw, 3), np.uint8)
        for i, (pan, (title, sub, col)) in enumerate(zip(panels, heads)):
            x, y = (i % 2) * pw, (i // 2) * (ph + hdr)
            frame[y:y + hdr, x:x + pw] = 30
            cv2.putText(frame, title, (x + 14, y + 32), FONT, 0.9, col, 2, cv2.LINE_AA)
            cv2.putText(frame, sub, (x + 14, y + 58), FONT, 0.6, (190, 190, 190), 1, cv2.LINE_AA)
            frame[y + hdr:y + hdr + ph, x:x + pw] = cv2.resize(pan, (pw, ph))
        cv2.line(frame, (pw, 0), (pw, frame.shape[0]), (0, 0, 0), 4)
        cv2.line(frame, (0, ph + hdr), (2 * pw, ph + hdr), (0, 0, 0), 4)
        vw.write(frame)
    cap.release(); vw.release()
    r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-c:v", "libx264", "-preset", "veryfast",
                        "-pix_fmt", "yuv420p", str(out)])
    if r.returncode == 0:
        raw.unlink()
    print("wrote", out if r.returncode == 0 else raw)
    for ri in range(3):
        print(f"  {labels[ri]}: {score[ri][0]}/{score[ri][1]} correct in this segment")


def panel_truth(img, bxs, label, event, f):
    im = img.copy()
    for pid, b in bxs:
        x1, y1, x2, y2 = map(int, b)
        col = RED if label[pid] else BLUE
        cv2.rectangle(im, (x1, y1), (x2, y2), col, 5)
        dt = (event[pid] - f) / C.FPS
        if label[pid] and -1 <= dt <= 3:
            text(im, "CROSSING" if dt <= 0 else f"{dt:.1f}s", (x1, max(y1 - 14, 40)), col)
    return im


def panel_model(img, bxs, label, latest, ri):
    im = img.copy()
    for pid, b in bxs:
        x1, y1, x2, y2 = map(int, b)
        p = latest.get((ri, pid))
        if p is None:
            cv2.rectangle(im, (x1, y1), (x2, y2), GRAY, 3)
            continue
        right = (p > 0.5) == bool(label[pid])
        col = GREEN if right else RED
        cv2.rectangle(im, (x1, y1), (x2, y2), col, 6)
    return im


def text(img, s, org, col, scale=1.6):
    cv2.putText(img, s, org, FONT, scale, (0, 0, 0), 9, cv2.LINE_AA)
    cv2.putText(img, s, org, FONT, scale, col, 3, cv2.LINE_AA)


if __name__ == "__main__":
    main()
