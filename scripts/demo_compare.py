"""Presentation demo: the same dashcam clip in a 2x2 grid, one panel per model plus the ground truth.

    python scripts/demo_compare.py --video set03/video_0010 --start 12040 --seconds 16 \
        --runs pcpa,dinov2_gru_s1,dinov2_tf_s1 --labels "PCPA (baseline),DINOv2 + GRU,DINOv2 + Transformer"

Top-left (ground truth): orange box = will cross, blue = won't; countdown to the crossing onset.
Model panels: green box with a check badge = the model's latest prediction is right, red box with an X badge = wrong
(threshold 0.5); the badges keep it readable in grayscale and for colour-blind viewers. Dashed gray box = not yet
predicted (the model needs 16 observed frames first). Each header shows the running count of correct predictions in
this clip segment, and the model's whole-test-set accuracy / AUC from metrics.json.
--crop auto (default) zooms into a smoothed window that follows the annotated pedestrians, in wide 2:1 panels
(--aspect) so the sky and the car hood are cut; --crop none shows the whole 16:9 frame. Add --undistort for the fisheye-corrected pinhole view (crosswatch/undistort.py;
crops the far left/right edges).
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

# BGR. Ground truth: orange / blue. Predictions: green / red (+ check / X badge). Gray dashed: no prediction yet.
ORANGE, BLUE = (0, 140, 255), (235, 140, 30)
GREEN, RED, GRAY, WHITE, BLACK = (60, 190, 60), (50, 50, 225), (200, 200, 200), (255, 255, 255), (0, 0, 0)
FONT, AA = cv2.FONT_HERSHEY_SIMPLEX, cv2.LINE_AA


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
                    help="show the fisheye-corrected pinhole view (crops the far left/right edges)")
    ap.add_argument("--crop", choices=["auto", "none"], default="auto",
                    help="auto: zoom to a smoothed window around the pedestrians; none: whole frame")
    ap.add_argument("--max-zoom", type=float, default=2.2, help="auto crop: never zoom in more than this")
    ap.add_argument("--aspect", type=float, default=2.0, help="auto crop: panel width / height (wider = less sky/hood)")
    ap.add_argument("--panel-width", type=int, default=960, help="width of each of the 4 panels")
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

    # Work at full 1920x1080 in both views (the undistorted one is remapped at 2x), so zoomed crops stay sharp.
    und = None
    if a.undistort:
        from crosswatch.undistort import Undistorter
        und = Undistorter()
    db = C.pie_interface()(data_path=str(C.PIE_PATH)).generate_database()
    boxes = defaultdict(list)                                  # frame -> [(pid, bbox in working-image pixels)]
    for pid in label:
        an = db[set_id][vid_id]["ped_annotations"][pid]
        for f, b in zip(an["frames"], an["bbox"]):
            if start <= f < end:
                if und is not None:
                    b = und.box(b)
                    if b is None:
                        continue
                    b = [v * und.scale for v in b]
                boxes[f].append((pid, b))
    iw, ih = (960 * und.scale, 540 * und.scale) if und is not None else (C.IMG_W, C.IMG_H)
    for f in boxes:                                            # drop slivers of people entering at the frame edge
        boxes[f] = [(pid, b) for pid, b in boxes[f]
                    if not ((b[0] <= 2 or b[2] >= iw - 3) and b[2] - b[0] < 0.25 * (b[3] - b[1]))]
    aspect = a.aspect if a.crop == "auto" else iw / ih
    crops = auto_crops(boxes, start, end, iw, ih, a.max_zoom, aspect) if a.crop == "auto" else None

    preds = defaultdict(list)                                  # frame -> [(run_idx, pid, prob)]
    acc = []
    for ri, r in enumerate(runs):
        df = pd.read_csv(C.RUNS_DIR / r / "test_preds.csv", dtype={"pid": str})
        df = df[(df.set_id == set_id) & (df.vid_id == vid_id)]
        for row in df.itertuples():
            preds[int(row.last_frame)].append((ri, row.pid, row.prob))
        m = json.loads((C.RUNS_DIR / r / "metrics.json").read_text())["overall"]
        acc.append(f"|  full test set: acc {m['acc']:.2f}  AUC {m['auc']:.2f}")

    out = Path(a.out or C.RUNS_DIR / f"demo_compare_{set_id}_{vid_id}_{start}.mp4")
    raw = out.with_suffix(".raw.mp4")
    pw = a.panel_width // 2 * 2
    ph = int(pw / aspect) // 2 * 2                             # panel size (even for yuv420)
    hdr = int(pw * 0.09) // 2 * 2
    fs = pw / 768                                              # font / line scale relative to the 768 px design
    vw = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), C.FPS / a.slow, (2 * pw, 2 * (ph + hdr)))
    cap = cv2.VideoCapture(str(C.clip_path(set_id, vid_id)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    latest = {}                                                # (ri, pid) -> prob
    score = [[0, 0] for _ in runs]                             # [correct, total] in this segment
    for f in range(start, end):
        ok, img = cap.read()
        if not ok:
            break
        if und is not None:
            img = und.frame(img, full=True)
        for ri, pid, p in preds.get(f, []):
            latest[(ri, pid)] = p
            score[ri][0] += int((p > 0.5) == bool(label[pid])); score[ri][1] += 1

        x0, y0, cw = crops[f - start] if crops is not None else (0, 0, iw)
        ch = cw / aspect
        s = pw / cw
        base = cv2.resize(img[int(y0):int(round(y0 + ch)), int(x0):int(round(x0 + cw))], (pw, ph),
                          interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        pb = [(pid, [(b[0] - x0) * s, (b[1] - y0) * s, (b[2] - x0) * s, (b[3] - y0) * s]) for pid, b in boxes.get(f, [])]

        panels = [panel_truth(base, pb, label, event, f, fs)] + [panel_model(base, pb, label, latest, ri, fs)
                                                                 for ri in range(3)]
        frame = np.zeros((2 * (ph + hdr), 2 * pw, 3), np.uint8)
        for i, pan in enumerate(panels):
            x, y = (i % 2) * pw, (i // 2) * (ph + hdr)
            frame[y:y + hdr, x:x + pw] = 30
            ty, ly = y + int(hdr * 0.43), y + int(hdr * 0.80)
            if i == 0:
                cv2.putText(frame, "Ground truth", (x + 14, ty), FONT, 0.9 * fs, WHITE, 2, AA)
                legend(frame, x + 14, ly, [("swatch", ORANGE, "will cross"), ("swatch", BLUE, "won't cross")], fs)
            else:
                c, t = score[i - 1]
                title = f"{labels[i - 1]}   {c}/{t} correct" if t else labels[i - 1]
                cv2.putText(frame, title, (x + 14, ty), FONT, 0.9 * fs, WHITE, 2, AA)
                legend(frame, x + 14, ly, [("check", GREEN, "right"), ("cross", RED, "wrong"),
                                           ("dash", GRAY, "not yet predicted"), ("text", None, acc[i - 1])], fs)
            frame[y + hdr:y + hdr + ph, x:x + pw] = pan
        cv2.line(frame, (pw, 0), (pw, frame.shape[0]), BLACK, 4)
        cv2.line(frame, (0, ph + hdr), (2 * pw, ph + hdr), BLACK, 4)
        vw.write(frame)
    cap.release(); vw.release()
    r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-c:v", "libx264", "-preset", "veryfast",
                        "-crf", "18", "-pix_fmt", "yuv420p", str(out)])
    if r.returncode == 0:
        raw.unlink()
    print("wrote", out if r.returncode == 0 else raw)
    for ri in range(3):
        print(f"  {labels[ri]}: {score[ri][0]}/{score[ri][1]} correct in this segment")


def auto_crops(boxes, start, end, iw, ih, max_zoom, aspect, look=15, sigma=12):
    """Per-frame crop (x0, y0, width) around every annotated pedestrian within +-look frames, smoothed over time.

    The width is a running max before smoothing so a pedestrian is never cut while the window eases in and out, and
    the bottom edge sits just below the lowest feet, so any spare height shows street context instead of the hood."""
    n = end - start
    raw = np.full((n, 4), np.nan)                              # union box per frame
    for f, bs in boxes.items():
        if not bs:
            continue
        u = np.array([b for _, b in bs])
        hgt = np.median(u[:, 3] - u[:, 1])
        raw[f - start] = [u[:, 0].min() - 0.3 * hgt, u[:, 1].min() - 0.35 * hgt,
                          u[:, 2].max() + 0.3 * hgt, u[:, 3].max() + 0.2 * hgt]
    if np.isnan(raw).all():
        return [(0, 0, iw)] * n
    win = np.full((n, 4), np.nan)
    for i in range(n):                                         # union over a look-ahead/behind window
        r = raw[max(0, i - look):i + look + 1]
        r = r[~np.isnan(r[:, 0])]
        if len(r):
            win[i] = [r[:, 0].min(), r[:, 1].min(), r[:, 2].max(), r[:, 3].max()]
    ok = ~np.isnan(win[:, 0])
    for k in range(4):                                         # fill gaps with the nearest known value
        win[:, k] = np.interp(np.arange(n), np.flatnonzero(ok), win[ok, k])
    cw = np.maximum(win[:, 2] - win[:, 0], (win[:, 3] - win[:, 1]) * aspect)
    cw = np.clip(cw, iw / max_zoom, min(iw, ih * aspect))
    cw = np.array([cw[max(0, i - sigma):i + sigma + 1].max() for i in range(n)])
    cx, bot = (win[:, 0] + win[:, 2]) / 2, win[:, 3]
    cw, cx, bot = (smooth(v, sigma) for v in (cw, cx, bot))
    cw = np.minimum(cw, min(iw, ih * aspect))
    x0 = np.clip(cx - cw / 2, 0, iw - cw)
    y0 = np.clip(bot - cw / aspect, 0, ih - cw / aspect)
    return list(zip(x0, y0, cw))


def smooth(v, sigma):
    k = np.exp(-0.5 * (np.arange(-3 * sigma, 3 * sigma + 1) / sigma) ** 2)
    p = np.pad(v, 3 * sigma, mode="edge")
    return np.convolve(p, k / k.sum(), mode="valid")


def panel_truth(base, bxs, label, event, f, fs):
    im = base.copy()
    placed = []                                                # countdown label rects, nearest pedestrian first
    for pid, b in sorted(bxs, key=lambda pb: pb[1][1] - pb[1][3]):
        x1, y1, x2, y2 = map(int, b)
        col = ORANGE if label[pid] else BLUE
        cv2.rectangle(im, (x1, y1), (x2, y2), BLACK, max(2, int(6 * fs)), AA)
        cv2.rectangle(im, (x1, y1), (x2, y2), col, max(2, int(3.5 * fs)), AA)
        dt = (event[pid] - f) / C.FPS
        if label[pid] and -1 <= dt <= 3:
            s, sc = ("CROSSING" if dt <= 0 else f"{dt:.1f}s"), 0.8
            (tw, th), _ = cv2.getTextSize(s, FONT, sc * fs, max(2, int(2.5 * fs)))
            x, y = min(x1, im.shape[1] - tw - 6), max(y1 - int(8 * fs), th + 6)
            r = (x - 4, y - th - 4, x + tw + 4, y + 6)
            if any(r[0] < q[2] and q[0] < r[2] and r[1] < q[3] and q[1] < r[3] for q in placed):
                continue                                       # would overlap a nearer pedestrian's label
            placed.append(r)
            text(im, s, (x, y), col, fs, sc)
    return im


def panel_model(base, bxs, label, latest, ri, fs):
    im = base.copy()
    later = []
    for pid, b in bxs:
        x1, y1, x2, y2 = map(int, b)
        p = latest.get((ri, pid))
        if p is None:                                          # not yet predicted: thin dashed gray box, no badge
            dashed_rect(im, (x1, y1), (x2, y2), GRAY, max(1, int(2 * fs)), int(8 * fs))
            continue
        right = (p > 0.5) == bool(label[pid])
        col = GREEN if right else RED
        cv2.rectangle(im, (x1, y1), (x2, y2), BLACK, max(2, int(6 * fs)), AA)
        cv2.rectangle(im, (x1, y1), (x2, y2), col, max(2, int(3.5 * fs)), AA)
        later.append(((x1 + x2) // 2, y1, x2 - x1, right))
    for cx, y1, w, right in later:                             # badges last so boxes never cover them
        r = int(np.clip(0.32 * w, 9 * fs, 14 * fs))
        badge(im, (cx, max(y1 - r - 2, r + 2)), r, right)
    return im


def badge(img, c, r, right):
    """Filled circle with a white check (right) or X (wrong); the shape carries the meaning without colour."""
    cx, cy = c
    cv2.circle(img, c, r + 2, BLACK, -1, AA)
    cv2.circle(img, c, r, GREEN if right else RED, -1, AA)
    t = max(2, r // 4)
    if right:
        pts = np.array([[cx - 0.5 * r, cy + 0.02 * r], [cx - 0.12 * r, cy + 0.42 * r], [cx + 0.52 * r, cy - 0.38 * r]])
        cv2.polylines(img, [pts.astype(np.int32)], False, WHITE, t, AA)
    else:
        d = int(0.42 * r)
        cv2.line(img, (cx - d, cy - d), (cx + d, cy + d), WHITE, t, AA)
        cv2.line(img, (cx - d, cy + d), (cx + d, cy - d), WHITE, t, AA)


def dashed_rect(img, p1, p2, col, t, dash):
    (x1, y1), (x2, y2) = p1, p2
    for a, b, fixed, horiz in ((x1, x2, y1, True), (x1, x2, y2, True), (y1, y2, x1, False), (y1, y2, x2, False)):
        for s in range(a, b, 2 * dash):
            e = min(s + dash, b)
            q1, q2 = ((s, fixed), (e, fixed)) if horiz else ((fixed, s), (fixed, e))
            cv2.line(img, q1, q2, col, t, AA)


def legend(img, x, y, items, fs):
    """One header line of [icon] label pairs; y is the text baseline."""
    sc, r = 0.6 * fs, int(9 * fs)
    for kind, col, s in items:
        cy = y - int(6 * fs)
        if kind == "swatch":
            cv2.rectangle(img, (x, cy - r), (x + 2 * r, cy + r), col, max(2, int(3 * fs)), AA)
        elif kind in ("check", "cross"):
            badge(img, (x + r, cy), r, kind == "check")
        elif kind == "dash":
            dashed_rect(img, (x, cy - r), (x + 2 * r, cy + r), col, max(1, int(2 * fs)), max(3, int(4 * fs)))
        if kind != "text":
            x += 2 * r + int(6 * fs)
        cv2.putText(img, s, (x, y), FONT, sc, (205, 205, 205), 1, AA)
        x += cv2.getTextSize(s, FONT, sc, 1)[0][0] + int(16 * fs)


def text(img, s, org, col, fs, scale=1.0):
    cv2.putText(img, s, org, FONT, scale * fs, BLACK, max(4, int(7 * fs)), AA)
    cv2.putText(img, s, org, FONT, scale * fs, col, max(2, int(2.5 * fs)), AA)


if __name__ == "__main__":
    main()
