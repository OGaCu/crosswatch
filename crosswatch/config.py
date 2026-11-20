"""Paths and the evaluation protocol shared by every model (PCPA, baselines, CrossWatch).

All paths can be overridden with environment variables, so the same code runs on a laptop,
a lab server or Colab without edits.
"""
import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get("CW_ROOT", Path(__file__).resolve().parents[1]))
THIRD_PARTY = ROOT / "third_party"
PIE_REPO = Path(os.environ.get("PIE_REPO", THIRD_PARTY / "PIE"))                       # code + annotation zips
PAB_DIR = Path(os.environ.get("PAB_DIR", THIRD_PARTY / "PedestrianActionBenchmark"))
PIE_PATH = Path(os.environ.get("PIE_PATH", ROOT / "data" / "PIE"))                     # annotations/, PIE_clips/, data_cache/
CLIPS_DIR = Path(os.environ.get("CW_CLIPS", PIE_PATH / "PIE_clips"))                  # setXX/video_XXXX.mp4
CACHE_DIR = Path(os.environ.get("CW_CACHE", ROOT / "data" / "cache"))                  # sample index, crops, embeddings
RUNS_DIR = Path(os.environ.get("CW_RUNS", ROOT / "runs"))

# ---- Protocol: PedestrianActionBenchmark (Kotseruba et al., WACV 2021) defaults for PIE ----
OBS_LEN = 16                 # observed frames (~0.53 s at 30 fps)
TTE = (30, 60)               # last observed frame is 30-60 frames (1-2 s) before the crossing event
OVERLAP = 0.6                # window stride = int((1 - 0.6) * 16) = 6 frames
MIN_TRACK = OBS_LEN + TTE[1]  # 76: shorter tracks are dropped
SPLITS = {"train": ["set01", "set02", "set04"], "val": ["set05", "set06"], "test": ["set03"]}
IMG_W, IMG_H, FPS = 1920, 1080, 30

PAB_DATA_OPTS = {            # PAB configs_default.yaml data_opts (+ min_track_size as computed in train_test.py)
    "fstride": 1, "sample_type": "all", "subset": "default", "data_split_type": "default",
    "seq_type": "crossing", "min_track_size": MIN_TRACK,
}


def pie_interface():
    """Return the PIE dataset class from the cloned PIE repo (no TensorFlow needed)."""
    p = str(PIE_REPO / "utilities")
    if p not in sys.path:
        sys.path.insert(0, p)
    from pie_data import PIE
    return PIE


def clip_path(set_id: str, vid_id: str) -> Path:
    return CLIPS_DIR / set_id / f"{vid_id}.mp4"
