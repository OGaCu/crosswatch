"""YOLOv8-pose on annotated pedestrian boxes (top-down), plus skeleton drawing. Shared by extract_pose.py and the
demo scripts.

    est = PoseEstimator("yolov8m-pose")
    kps = est.estimate(img, [(pid, box), ...])     # {pid: (17,3) image pixels + conf}, or missing if nobody found
    draw_skeleton(img, kps[pid])
"""
import numpy as np

from . import config as C

SKELETON = [(15, 13), (13, 11), (16, 14), (14, 12), (11, 12), (5, 11), (6, 12), (5, 6), (5, 7), (6, 8), (7, 9),
            (8, 10), (0, 5), (0, 6)]
PART_COLOR = {"feet": (0, 165, 255), "torso": (0, 255, 0), "arms": (255, 128, 0), "head": (255, 0, 255)}   # BGR
JOINT_PART = {0: "head", 5: "torso", 6: "torso", 11: "torso", 12: "torso", 7: "arms", 8: "arms", 9: "arms",
              10: "arms", 13: "feet", 14: "feet", 15: "feet", 16: "feet"}


def crop_region(b, pad, min_side=32, W=C.IMG_W, H=C.IMG_H):
    x1, y1, x2, y2 = map(float, b[:4])
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    w, h = max(x2 - x1, min_side) * pad, max(y2 - y1, min_side) * pad
    return [int(max(cx - w / 2, 0)), int(max(cy - h / 2, 0)), int(min(cx + w / 2, W)), int(min(cy + h / 2, H))]


def iou(a, b):
    ix = np.maximum(0, np.minimum(a[:, 2], b[2]) - np.maximum(a[:, 0], b[0]))
    iy = np.maximum(0, np.minimum(a[:, 3], b[3]) - np.maximum(a[:, 1], b[1]))
    inter = ix * iy
    return inter / ((a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-6)


def pick(result, box_in_crop):
    """Keypoints (17,3) in crop pixels + det conf of the detection overlapping the annotated box most."""
    if result.keypoints is None or result.boxes is None or len(result.boxes) == 0:
        return None, 0.0
    boxes = result.boxes.xyxy.cpu().numpy()
    score = iou(boxes, box_in_crop) + 0.1 * result.boxes.conf.cpu().numpy()
    j = int(score.argmax())
    if iou(boxes[j:j + 1], box_in_crop)[0] < 0.1:
        return None, 0.0
    xy = result.keypoints.xy[j].cpu().numpy()
    cf = result.keypoints.conf[j].cpu().numpy() if result.keypoints.conf is not None else np.ones(17)
    return np.concatenate([xy, cf[:, None]], -1), float(result.boxes.conf[j])


class PoseEstimator:
    def __init__(self, model="yolov8m-pose", device="auto", imgsz=320, pad=1.3):
        from ultralytics import YOLO
        from .device import get_device
        self.device = get_device(device)
        self.model = YOLO(f"{model}.pt")
        self.imgsz, self.pad, self.half = imgsz, pad, self.device.type == "cuda"

    def run(self, crops):
        return self.model.predict(crops, imgsz=self.imgsz, device=self.device, half=self.half, verbose=False,
                                  classes=[0])

    def estimate(self, img, peds):
        """peds: [(pid, box px)] -> {pid: (17,3) keypoints in image pixels + conf} for persons found."""
        if not peds:
            return {}
        regions = [crop_region(b, self.pad, W=img.shape[1], H=img.shape[0]) for _, b in peds]
        res = self.run([img[r[1]:r[3], r[0]:r[2]] for r in regions])
        out = {}
        for (pid, b), r, rr in zip(peds, regions, res):
            bx = np.array([b[0] - r[0], b[1] - r[1], b[2] - r[0], b[3] - r[1]], np.float32)
            kp, _ = pick(rr, bx)
            if kp is not None:
                kp[:, 0] += r[0]; kp[:, 1] += r[1]
                out[pid] = kp
        return out


def draw_skeleton(img, kp, thr=0.3, thickness=4):
    """Draw head / torso / arms / feet in their part colours; joints below thr are skipped."""
    import cv2
    p = [(int(x), int(y), c) for x, y, c in kp]
    for a, b in SKELETON:
        if p[a][2] >= thr and p[b][2] >= thr:
            cv2.line(img, p[a][:2], p[b][:2], PART_COLOR[JOINT_PART[b]], thickness, cv2.LINE_AA)
    for j, (x, y, c) in enumerate(p):
        if j in JOINT_PART and c >= thr:
            cv2.circle(img, (x, y), thickness + 2, PART_COLOR[JOINT_PART[j]], -1, cv2.LINE_AA)
    return img


def legend(img, org=(30, 0), scale=1.0, thickness=2):
    """'pose:  head  torso  arms  feet' in part colours; returns img."""
    import cv2
    x, y = org
    names = ("head", "torso", "arms", "feet")
    sizes = [cv2.getTextSize(n, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)[0] for n in names]
    w = sum(s[0] for s in sizes) + int(20 * scale) * (len(names) - 1)
    pad = int(10 * scale)
    x0, y0, x1, y1 = max(x - pad, 0), max(y - sizes[0][1] - pad, 0), x + w + pad, y + pad
    img[y0:y1, x0:x1] = (img[y0:y1, x0:x1] * 0.35).astype(img.dtype)          # dark backdrop, readable on sky
    for name in names:
        cv2.putText(img, name, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 4, cv2.LINE_AA)
        cv2.putText(img, name, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, PART_COLOR[name], thickness, cv2.LINE_AA)
        x += cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)[0][0] + int(20 * scale)
    return img
