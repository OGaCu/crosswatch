"""Read PIE clips directly (no PNG extraction) and crop pedestrians the way PAB does."""
from collections import defaultdict

import cv2
import numpy as np

from . import config as C


def needed_crops(sample_sets):
    """{(set, vid): {frame: {pid: bbox}}} for every (frame, pedestrian) used by the given sample dicts."""
    need = defaultdict(lambda: defaultdict(dict))
    for s in sample_sets:
        for set_id, vid_id, pid, frames, boxes in zip(s["set_id"], s["vid_id"], s["pid"], s["frames"], s["bbox"]):
            for f, b in zip(frames, boxes):
                need[(str(set_id), str(vid_id))][int(f)][str(pid)] = b
    return need


def iter_frames(path, wanted):
    """Yield (frame_idx, BGR image) for the wanted frame indices, decoding sequentially.

    Frame k here == image k:05d.png produced by the PIE repo's ffmpeg script (-start_number 0).
    Sequential grab() is much faster and more reliable than seeking for H.264 clips.
    """
    wanted = sorted(set(int(f) for f in wanted))
    if not wanted:
        return
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open {path}")
    idx, wi = 0, 0
    try:
        while wi < len(wanted):
            if idx == wanted[wi]:
                ok, img = cap.read()
                if not ok:
                    break
                yield idx, img
                wi += 1
            else:
                if not cap.grab():
                    break
            idx += 1
    finally:
        cap.release()
    if wi < len(wanted):
        print(f"  warning: {path} ended at frame {idx}; {len(wanted) - wi} wanted frames missing")


# ---- crops (identical to PAB utils.img_pad / jitter_bbox / squarify) ----
def img_pad(img, size):
    """PAB 'pad_resize': longest side -> size, keep aspect, zero-pad to a square."""
    h, w = img.shape[:2]
    ratio = float(size) / max(w, h)
    nw, nh = int(w * ratio), int(h * ratio)
    img = cv2.resize(img, (nw, nh))
    out = np.zeros((size, size, img.shape[-1]), dtype=img.dtype)
    wo, ho = (size - nw) // 2, (size - nh) // 2
    out[ho:ho + nh, wo:wo + nw] = img
    return out


def box_crop(img, bbox, size):
    """PAB 'local_box': tight bounding-box crop, pad_resize."""
    b = list(map(int, bbox[:4]))
    crop = img[b[1]:b[3], b[0]:b[2]]
    if crop.size == 0:
        crop = np.zeros((2, 2, 3), np.uint8)
    return img_pad(crop, size)


def context_crop(img, bbox, size, ratio=2.0):
    """Square region around the pedestrian, `ratio` times the box (PAB 'local_context' style)."""
    H, W = img.shape[:2]
    x1, y1, x2, y2 = map(float, bbox[:4])
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = max(x2 - x1, y2 - y1) * ratio
    nx1, ny1 = int(max(cx - side / 2, 0)), int(max(cy - side / 2, 0))
    nx2, ny2 = int(min(cx + side / 2, W)), int(min(cy + side / 2, H))
    return img_pad(img[ny1:ny2, nx1:nx2], size)


def clip_path(set_id, vid_id):
    return C.clip_path(set_id, vid_id)
