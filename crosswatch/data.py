"""Turn the sample index + cached DINOv2 embeddings into tensors for training.

Feature groups (choose with --inputs):
  ped    (16, 768)  DINOv2 embedding of the pedestrian crop
  ctx    (16, 768)  DINOv2 embedding of the 2x local context crop
  scene  (16, 768)  DINOv2 embedding of the whole frame
  motion (16, 9)    normalised box, centre velocity, log height change, ego speed and its change
  depth  (16, 8)    physical metric-depth features (HF pie-pedestrian-depth), see crosswatch/depth.py
  traffic / ego / pdm  scene context from PIE annotations, see crosswatch/context.py
"""
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from . import config as C
from . import samples as S

MOTION_DIM = 9
CONTEXT = ("traffic", "ego", "pdm")
NON_VISUAL = ("motion", "depth") + CONTEXT


def motion_features(s):
    b = s["bbox"].astype(np.float32)                                   # (N,16,4) pixels
    x1, y1, x2, y2 = b[..., 0] / C.IMG_W, b[..., 1] / C.IMG_H, b[..., 2] / C.IMG_W, b[..., 3] / C.IMG_H
    cx, cy, h = (x1 + x2) / 2, (y1 + y2) / 2, np.maximum(y2 - y1, 1e-4)
    d = lambda a: np.concatenate([np.zeros_like(a[:, :1]), np.diff(a, axis=1)], 1)  # noqa: E731
    spd = s["speed"].astype(np.float32)
    feats = [x1, y1, x2, y2, d(cx) * 30, d(cy) * 30, d(np.log(h)) * 30, spd / 30.0, d(spd)]
    return np.stack(feats, -1).astype(np.float32)                      # (N,16,9)


def load_embeddings(s, model="dinov2_vits14", groups=("ped", "ctx", "scene")):
    """Gather cached embeddings for every sample frame. Returns {group: (N,16,D) float16}."""
    root = C.CACHE_DIR / model
    N, T = s["frames"].shape
    out, missing = {}, set()
    for g in groups:
        out[g] = None
    for key in sorted(set(zip(s["set_id"], s["vid_id"]))):
        f = root / f"{key[0]}_{key[1]}.npz"
        idx = np.where((s["set_id"] == key[0]) & (s["vid_id"] == key[1]))[0]
        if not f.exists():
            missing.add(f.name); continue
        z = np.load(f)
        ped_pos = {k: i for i, k in enumerate(z["ped_key"])}
        scene_pos = {int(k): i for i, k in enumerate(z["scene_frame"])}
        for g in groups:
            if out[g] is None:
                dim = z["scene" if g == "scene" else g].shape[1]
                out[g] = np.zeros((N, T, dim), np.float16)
        for i in idx:
            fr, pid = s["frames"][i], s["pid"][i]
            if "ped" in groups or "ctx" in groups:
                rows = [ped_pos[f"{f}_{pid}"] for f in fr]
                if "ped" in groups: out["ped"][i] = z["ped"][rows]
                if "ctx" in groups: out["ctx"][i] = z["ctx"][rows]
            if "scene" in groups:
                out["scene"][i] = z["scene"][[scene_pos[int(f)] for f in fr]]
    if missing:
        raise FileNotFoundError(f"missing embedding files in {root}: {sorted(missing)[:5]} ... "
                                f"run scripts/extract_dinov2.py first")
    return out


class CrossingDataset(Dataset):
    def __init__(self, split, inputs=("ped", "ctx", "scene", "motion"), emb_model="dinov2_vits14", samples=None,
                 traj_targets=False):
        self.s = samples if samples is not None else S.load(split)
        self.inputs = list(inputs)
        vis = [g for g in self.inputs if g not in NON_VISUAL]
        self.feats = load_embeddings(self.s, emb_model, vis) if vis else {}
        if "motion" in self.inputs:
            self.feats["motion"] = motion_features(self.s)
        if "depth" in self.inputs:
            from .depth import depth_features
            self.feats["depth"] = depth_features(split, self.s)
            assert len(self.feats["depth"]) == len(self.s["label"]), "depth cache is stale: rerun python -m crosswatch.depth"
        ctx = [g for g in self.inputs if g in CONTEXT]
        if ctx or traj_targets:
            from .context import load as load_context
            z = load_context(split, ctx + (["future", "fspeed"] if traj_targets else []))
            for g in ctx:
                self.feats[g] = z[g]
            if traj_targets:            # training target only, never an input group
                self.future = np.concatenate([np.clip(z["future"], -5, 5), z["fspeed"]], 1).astype(np.float32)
        self.traj_targets = traj_targets
        self.y = self.s["label"].astype(np.float32)
        self.occ = self.s.get("occlusion", np.zeros(self.s["frames"].shape, np.int8))

    def dims(self):
        return {g: self.feats[g].shape[-1] for g in self.inputs}

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        x = {g: torch.from_numpy(self.feats[g][i].astype(np.float32)) for g in self.inputs}
        x["occlusion"] = torch.from_numpy(self.occ[i].astype(np.int64))
        if self.traj_targets:
            x["future"] = torch.from_numpy(self.future[i])
        return x, torch.tensor(self.y[i])


def fit_pca(train, k):
    """PCA per visual group, fit on the training set only. Returns {group: (mean, components (D,k))}."""
    out = {}
    for g in train.inputs:
        if g in NON_VISUAL or train.feats[g].shape[-1] <= k:
            continue
        x = train.feats[g].reshape(-1, train.feats[g].shape[-1]).astype(np.float32)
        mu = x.mean(0)
        evals, evecs = np.linalg.eigh(np.cov(x - mu, rowvar=False))
        top = np.argsort(evals)[::-1][:k]
        out[g] = (mu, (evecs[:, top] / np.sqrt(evals[top] + 1e-6)).astype(np.float32))   # whitened
        print(f"PCA {g}: {x.shape[1]} -> {k} dims, {evals[top].sum() / evals.sum():.0%} variance kept")
    return out


def apply_pca(ds, pca):
    for g, (mu, w) in pca.items():
        ds.feats[g] = ((ds.feats[g].astype(np.float32) - mu) @ w).astype(np.float32)
