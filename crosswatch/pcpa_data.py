"""PCPA inputs for each sample: crops (from data/cache/crops112), pose (PAB's OpenPose files), box, speed.

image_mode
  'released'  what PAB's released code actually feeds C3D: its data generator runs with process=True and
              global_pooling='avg', so each 112x112 crop is averaged to one BGR colour and broadcast back
              over the frame. Use this to reproduce the published PCPA numbers.
  'crops'     the real crops, as the paper describes.
"""
import pickle

import numpy as np
import torch
from torch.utils.data import Dataset

from . import config as C
from . import samples as S


def load_poses(set_ids):
    """PAB ships OpenPose keypoints: data/features/pie/poses/pose_setXX.pkl -> {vid: {'%05d_pid': [36]}}."""
    root = C.PAB_DIR / "data" / "features" / "pie" / "poses"
    out = {}
    for s in set_ids:
        with open(root / f"pose_{s}.pkl", "rb") as f:
            try:
                out[s] = pickle.load(f)
            except UnicodeDecodeError:
                f.seek(0); out[s] = pickle.load(f, encoding="bytes")
    return out


def pose_array(s, poses):
    """(N, 16, 36); zeros where OpenPose found nothing (as PAB's get_pose)."""
    out = np.zeros(s["frames"].shape + (36,), np.float32)
    for i, (set_id, vid_id, pid) in enumerate(zip(s["set_id"], s["vid_id"], s["pid"])):
        vp = poses[str(set_id)][str(vid_id)]
        for j, f in enumerate(s["frames"][i]):
            k = f"{int(f):05d}_{pid}"
            if k in vp:
                out[i, j] = vp[k]
    return out


class PCPADataset(Dataset):
    def __init__(self, split, image_mode="released", samples=None):
        assert image_mode in ("released", "crops")
        self.s = samples if samples is not None else S.load(split)
        self.mode = image_mode
        self.pose = pose_array(self.s, load_poses(sorted(set(map(str, self.s["set_id"])))))
        self.box = self.s["bbox"].astype(np.float32)
        self.speed = self.s["speed"][..., None].astype(np.float32)
        self.y = self.s["label"].astype(np.float32)
        # crop index: sample i, frame j -> (video array, row)
        root = C.CACHE_DIR / "crops112"
        self.videos, self.rows = {}, np.zeros(self.s["frames"].shape, np.int64)
        self.vid_of = np.zeros(len(self.y), np.int64)
        names = sorted(set(zip(map(str, self.s["set_id"]), map(str, self.s["vid_id"]))))
        for vi, (set_id, vid_id) in enumerate(names):
            f = root / f"{set_id}_{vid_id}.npy"
            if not f.exists():
                raise FileNotFoundError(f"{f} missing - run scripts/extract_crops.py first")
            arr = np.load(f, mmap_mode="r")
            pos = {k: r for r, k in enumerate(np.load(root / f"{set_id}_{vid_id}_keys.npy"))}
            if self.mode == "released":     # PAB: np.average over H then W of the padded crop -> (3,)
                arr = np.asarray(arr, dtype=np.float64).mean(axis=(1, 2)).astype(np.float32)
            self.videos[vi] = arr
            idx = np.where((self.s["set_id"] == set_id) & (self.s["vid_id"] == vid_id))[0]
            self.vid_of[idx] = vi
            for i in idx:
                self.rows[i] = [pos[f"{int(f)}_{self.s['pid'][i]}"] for f in self.s["frames"][i]]

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        v = self.videos[self.vid_of[i]][self.rows[i]]
        if self.mode == "released":          # (16, 3) mean colours -> constant (16, 112, 112, 3) frames
            crops = np.broadcast_to(v[:, None, None, :], (len(v), 112, 112, 3))
        else:
            crops = v
        x = {"crops": torch.from_numpy(np.ascontiguousarray(crops, dtype=np.float32)),
             "pose": torch.from_numpy(self.pose[i]), "box": torch.from_numpy(self.box[i]),
             "speed": torch.from_numpy(self.speed[i])}
        return x, torch.tensor(self.y[i])
