"""Fisheye -> pinhole undistortion of PIE frames and boxes (for demos / visualisation only).

Uses PIE's camera calibration as shipped with the HF dataset DJPAUL25/pie-pedestrian-depth (meta/), and the same
virtual pinhole camera its depth model saw: 960x540, f = 403 px, principal point at the centre (~100 deg horizontal
field of view, so the far left/right edges of the raw frame are cropped). Models still use the raw boxes.

    U = Undistorter()                 # downloads meta/calibration_data.json on first use (~300 bytes)
    img_u = U.frame(raw_bgr)          # 1920x1080 -> 960x540
    box_u = U.box([x1, y1, x2, y2])   # raw pixels -> undistorted pixels (None if outside the view)
"""
import json

import cv2
import numpy as np

from .depth import HF_DIR, REPO

W, H, F = 960, 540, 403.0


class Undistorter:
    def __init__(self, scale=2):
        path = HF_DIR / "meta" / "calibration_data.json"
        if not path.exists():
            from huggingface_hub import hf_hub_download
            hf_hub_download(REPO, "meta/calibration_data.json", repo_type="dataset", local_dir=str(HF_DIR))
        c = json.loads(path.read_text())
        self.K, self.D = np.array(c["K"]), np.array(c["D"]).reshape(4, 1)
        self.scale = s = scale                      # remap at s x size, then area-downscale (sharper)
        knew = np.array([[s * F, 0, s * W / 2], [0, s * F, s * H / 2], [0, 0, 1]])
        self.m1, self.m2 = cv2.fisheye.initUndistortRectifyMap(self.K, self.D, np.eye(3), knew, (s * W, s * H),
                                                                cv2.CV_16SC2)
        self.p = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1]])

    def frame(self, raw_bgr, full=False):
        """Undistorted 960x540 view; full=True returns the scale x size remap (boxes then scale by the same factor)."""
        u = cv2.remap(raw_bgr, self.m1, self.m2, cv2.INTER_LINEAR)
        return u if full else cv2.resize(u, (W, H), interpolation=cv2.INTER_AREA)

    def points(self, xy):
        xy = np.asarray(xy, np.float64).reshape(-1, 1, 2)
        return cv2.fisheye.undistortPoints(xy, self.K, self.D, P=self.p).reshape(-1, 2)

    def box(self, b):
        """Map a raw box by sampling its outline (straight edges bend under the fisheye model)."""
        x1, y1, x2, y2 = map(float, b)
        t = np.linspace(0, 1, 5)
        edge = np.concatenate([np.stack([x1 + (x2 - x1) * t, np.full(5, y1)], 1),
                               np.stack([x1 + (x2 - x1) * t, np.full(5, y2)], 1),
                               np.stack([np.full(5, x1), y1 + (y2 - y1) * t], 1),
                               np.stack([np.full(5, x2), y1 + (y2 - y1) * t], 1)])
        u = self.points(edge)
        ux1, uy1, ux2, uy2 = u[:, 0].min(), u[:, 1].min(), u[:, 0].max(), u[:, 1].max()
        if ux2 < 0 or uy2 < 0 or ux1 > W or uy1 > H:
            return None
        return [max(ux1, 0), max(uy1, 0), min(ux2, W - 1), min(uy2, H - 1)]
