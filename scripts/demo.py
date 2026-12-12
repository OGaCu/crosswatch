"""Render a dashcam replay with each model's crossing probability and the real crossing onset.

    python scripts/demo.py --runs pcpa,dinov2_gru --video set03/video_0010 --seconds 60
    python scripts/demo.py --runs pcpa,dinov2_gru,dinov2_transformer --video set03/video_0010 --start 4200 --seconds 30

For each pedestrian in a test sample: box (red = will cross, green = won't, by ground truth), each
model's latest P(cross within 1-2 s) colour-coded per model (legend top right), and in the last 3 s a
countdown to the annotated crossing onset, which shows CROSSING once it is reached. A strip at the bottom plots every model's probability over time for the
pedestrian with the most predictions in the window.
--pose [yolov8m-pose] also draws each annotated pedestrian's YOLOv8 2D skeleton (head / torso / arms / feet).
"""
import argparse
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

PALETTE = [(255, 170, 0), (0, 200, 255), (255, 0, 200), (120, 255, 120), (200, 200, 255)]  # BGR per model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="comma list of run names under runs/")
    ap.add_argument("--video", required=True, help="setXX/video_XXXX (must be in the test split)")
    ap.add_argument("--start", type=int, default=None, help="first frame (default: busiest window)")
    ap.add_argument("--seconds", type=int, default=45)
    ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--out", default=None)
    ap.add_argument("--pose", nargs="?", const="yolov8m-pose", default=None,
                    help="draw YOLOv8 pose skeletons (optionally name the model, default yolov8m-pose)")
    a = ap.parse_args()
    set_id, vid_id = a.video.split("/")
    runs = a.runs.split(",")

    test = S.load("test")
    sel = (test["set_id"] == set_id) & (test["vid_id"] == vid_id)
    if not sel.any():
        sys.exit(f"{a.video} has no test samples (test split = {C.SPLITS['test']})")

    # boxes for every annotated frame of each test pedestrian in this video
    imdb = C.pie_interface()(data_path=str(C.PIE_PATH))
    db = imdb.generate_database()
    peds = set(test["pid"][sel])
    boxes = defaultdict(list)
    for pid in peds:
        an = db[set_id][vid_id]["ped_annotations"][pid]
        for f, b in zip(an["frames"], an["bbox"]):
            boxes[f].append((pid, b))
    label = {p: int(l) for p, l in zip(test["pid"][sel], test["label"][sel])}
    event = {p: int(e) for p, e in zip(test["pid"][sel], test["event_frame"][sel])}

    preds = defaultdict(list)          # frame -> [(pid, run_idx, prob)]
    series = defaultdict(list)         # (pid, run_idx) -> [(frame, prob)]
    for ri, r in enumerate(runs):
        df = pd.read_csv(C.RUNS_DIR / r / "test_preds.csv", dtype={"pid": str})
        df = df[(df.set_id == set_id) & (df.vid_id == vid_id)]
        for _, row in df.iterrows():
            preds[int(row.last_frame)].append((row.pid, ri, row.prob))
            series[(row.pid, ri)].append((int(row.last_frame), row.prob))

    n = a.seconds * C.FPS
    pf = np.array(sorted(preds))
    start = a.start if a.start is not None else int(max(pf, key=lambda f: ((pf >= f) & (pf < f + n)).sum())) - 60
    start = max(start, 0); end = start + n
    in_win = [p for p in peds if any(start <= f < end for f, _ in series.get((p, 0), []))]
    focus = max(in_win, key=lambda p: len(series[(p, 0)])) if in_win else None

    out = Path(a.out or C.RUNS_DIR / f"demo_{set_id}_{vid_id}_{start}{'_pose' if a.pose else ''}.mp4")
    est = None
    if a.pose:
        from crosswatch.pose_overlay import PoseEstimator, draw_skeleton, legend
        est = PoseEstimator(a.pose)
    cap = cv2.VideoCapture(str(C.clip_path(set_id, vid_id)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    W, H = int(C.IMG_W * a.scale), int(C.IMG_H * a.scale)
    strip_h = 140
    raw = out.with_suffix(".raw.mp4")
    vw = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), C.FPS, (W, H + strip_h))
    latest = {}
    for f in range(start, end):
        ok, img = cap.read()
        if not ok: break
        for pid, ri, p in preds.get(f, []):
            latest[(pid, ri)] = p
        if est is not None:
            for kp in est.estimate(img, boxes.get(f, [])).values():
                draw_skeleton(img, kp, thickness=5)
            legend(img, (30, 120), 1.2)
        for pid, b in boxes.get(f, []):
            x1, y1, x2, y2 = map(int, b)
            col = (0, 0, 255) if label[pid] else (0, 200, 0)
            cv2.rectangle(img, (x1, y1), (x2, y2), col, 3)
            probs = [(f"{latest[(pid, ri)]:.2f}", PALETTE[ri % len(PALETTE)])
                     for ri in range(len(runs)) if (pid, ri) in latest]
            if not probs:
                continue                                   # no prediction yet: box only
            y = max(y1 - 12, 30)
            if label[pid]:
                dt = (event[pid] - f) / C.FPS
                if -2 <= dt <= 3:                          # countdown only near the onset
                    put(img, "CROSSING" if dt <= 0 else f"crosses in {dt:.1f}s", (x1, y), (0, 0, 255))
                    y -= 34
            x = x1                                         # one compact line: model probs in model colours
            for t, c in probs:
                x = put(img, t, (x, y), c) + 12
        put(img, "P(cross in 1-2 s):", (C.IMG_W - 520, 50), (255, 255, 255))
        for ri, r in enumerate(runs):
            put(img, r, (C.IMG_W - 520, 90 + 38 * ri), PALETTE[ri % len(PALETTE)])
        cv2.putText(img, f"{set_id}/{vid_id}  frame {f}", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)
        frame = np.zeros((H + strip_h, W, 3), np.uint8)
        frame[:H] = cv2.resize(img, (W, H))
        draw_strip(frame[H:], focus, series, runs, event, label, start, end, f)
        vw.write(frame)
    cap.release(); vw.release()
    r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-c:v", "libx264", "-preset", "veryfast",
                        "-pix_fmt", "yuv420p", str(out)])
    if r.returncode == 0:
        raw.unlink()
    print("wrote", out if r.returncode == 0 else raw)


def put(img, text, org, color, scale=1.0):
    """Outlined text; returns the x coordinate where the text ends."""
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 6)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)
    return org[0] + cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)[0][0]


def draw_strip(s, pid, series, runs, event, label, start, end, f):
    h, w = s.shape[:2]
    s[:] = 25
    x = lambda fr: int(10 + (w - 20) * (fr - start) / (end - start))  # noqa: E731
    y = lambda p: int(h - 15 - (h - 40) * p)  # noqa: E731
    cv2.line(s, (10, y(0.5)), (w - 10, y(0.5)), (80, 80, 80), 1)
    if pid is None:
        return
    txt = f"P(cross) over time for {pid}" + ("  (crosses)" if label[pid] else "  (does not cross)")
    cv2.putText(s, txt, (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)
    if label[pid] and start <= event[pid] < end:
        cv2.line(s, (x(event[pid]), 22), (x(event[pid]), h - 5), (0, 0, 255), 2)
    for ri, _ in enumerate(runs):
        pts = [(x(fr), y(p)) for fr, p in sorted(series.get((pid, ri), [])) if start <= fr < end and fr <= f]
        for p0, p1 in zip(pts, pts[1:]):
            cv2.line(s, p0, p1, PALETTE[ri % len(PALETTE)], 2)
        for p in pts:
            cv2.circle(s, p, 3, PALETTE[ri % len(PALETTE)], -1)
    cv2.line(s, (x(f), 22), (x(f), h - 5), (255, 255, 255), 1)


if __name__ == "__main__":
    main()
