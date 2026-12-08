"""Per-pedestrian metric depth from the HF dataset DJPAUL25/pie-pedestrian-depth (Depth Anything V2-S, metres).

    python -m crosswatch.depth        # download parquets (~100 MB) -> data/cache/depth_{train,val,test}.npz

The parquet rows are keyed by (set_id, video_id, frame, ped_id) and carry the same boxes as PIE's annotations,
so each sample frame is looked up directly. Only geometry columns are read: the parquet also contains PIE
labels (cross, action, crossing_point, ...) that would leak the answer.

Cached per split, aligned with samples_{split}.npz: raw (N,16,4) = depth_median, depth_p10, lateral [m], valid.
`depth_features` turns that into the model input group `depth` (N,16,DEPTH_DIM): physical features (v2).
License: research-only (depth model trained on Apple Depth Pro 2 outputs), see the dataset card.
"""
import numpy as np

from . import config as C
from . import samples as S

REPO = "DJPAUL25/pie-pedestrian-depth"
HF_DIR = C.ROOT / "data" / "depth_hf"
COLS = ["depth_median_m", "depth_p10_m", "lateral_m"]           # geometry only: never label columns
DEPTH_DIM = 8


def download():
    from huggingface_hub import snapshot_download
    snapshot_download(REPO, repo_type="dataset", local_dir=str(HF_DIR), allow_patterns=["data/*.parquet"])


def build(split):
    import pandas as pd
    s = S.load(split)
    N, T = s["frames"].shape
    raw = np.zeros((N, T, 4), np.float32)                          # depth, p10, lateral, valid
    for set_id, vid_id in sorted(set(zip(s["set_id"], s["vid_id"]))):
        f = next(HF_DIR.glob(f"data/*-{set_id}_{vid_id}.parquet"))
        df = pd.read_parquet(f, columns=["frame", "ped_id", "in_view"] + COLS)
        df = df.set_index(["frame", "ped_id"]).sort_index()
        for i in np.where((s["set_id"] == set_id) & (s["vid_id"] == vid_id))[0]:
            keys = [(int(fr), str(s["pid"][i])) for fr in s["frames"][i]]
            r = df.reindex(keys)
            v = r["in_view"].fillna(False).to_numpy(bool) & np.isfinite(r["depth_median_m"].to_numpy(float))
            raw[i, :, :3] = np.nan_to_num(r[COLS].to_numpy(np.float32))
            raw[i, :, 3] = v
    np.savez_compressed(C.CACHE_DIR / f"depth_{split}.npz", raw=raw)
    print(f"{split:5s}: {N} samples, {raw[..., 3].mean():.1%} of frames with valid depth "
          f"(median {np.median(raw[..., 0][raw[..., 3] > 0]):.1f} m)")


def _fill(a, valid):
    """Replace invalid frames by the nearest valid frame in the same window (all-invalid windows -> 0)."""
    out = a.copy()
    for i in np.where((valid == 0).any(1) & (valid > 0).any(1))[0]:
        idx = np.where(valid[i] > 0)[0]
        nearest = idx[np.abs(np.arange(a.shape[1])[:, None] - idx[None]).argmin(1)]
        out[i] = a[i, nearest]
    out[(valid > 0).sum(1) == 0] = 0
    return out


def _smooth(a, k=5):
    """Centred moving median over the observed window (depth is per-frame and jittery)."""
    p = k // 2
    pad = np.pad(a, ((0, 0), (p, p)), mode="edge")
    return np.median(np.lib.stride_tricks.sliding_window_view(pad, k, axis=1), -1)


def _slope(a):
    """Least-squares slope per window, in units per second, broadcast to every frame (robust to jitter)."""
    t = np.arange(a.shape[1], dtype=np.float32) / C.FPS
    t = t - t.mean()
    k = ((a - a.mean(1, keepdims=True)) * t).sum(1) / (t ** 2).sum()
    return np.repeat(k[:, None], a.shape[1], 1)


def depth_features(split, samples=None):
    """Physical depth features (v2), per frame:
        log depth, |lateral offset| from the camera axis (~ distance to the vehicle's path),
        closing speed and lateral speed (window slopes, m/s), speed towards the path,
        log time-to-contact (depth / ego speed), log time to reach the path (|lateral| / speed towards it),
        valid flag.
    Box size already encodes distance; these add metric quantities the box cannot give.
    """
    raw = np.load(C.CACHE_DIR / f"depth_{split}.npz")["raw"]
    s = samples if samples is not None else S.load(split)
    valid = raw[..., 3]
    d, _, lat = (_smooth(_fill(raw[..., j], valid)) for j in range(3))
    d = np.maximum(d, 0.5)
    vz, vlat = _slope(d), _slope(lat)                           # m/s; vz < 0 = getting closer
    toward = -np.sign(lat) * vlat                               # m/s towards the camera axis (> 0 = approaching path)
    ego = np.maximum(s["speed"].astype(np.float32) / 3.6, 0.5)  # m/s
    ttc = np.clip(d / ego, 0, 30)
    t_path = np.clip(np.abs(lat) / np.maximum(toward, 0.1), 0, 30)
    feats = [np.log1p(d) / 4, np.abs(lat) / 5, vz / 5, vlat / 2, toward / 2,
             np.log1p(ttc) / 3, np.log1p(t_path) / 3, valid]
    out = np.stack(feats, -1).astype(np.float32)
    out[(valid > 0).sum(1) == 0] = 0                             # no depth at all in this window
    return out                                                  # (N,16,DEPTH_DIM)


def main():
    download()
    C.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        build(split)


if __name__ == "__main__":
    main()
