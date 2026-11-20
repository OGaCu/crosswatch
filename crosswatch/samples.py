"""Build the sample index every model trains and is tested on.

Each sample = one pedestrian, 16 observed frames, label = does this pedestrian cross (PIE crossing
action label), and the last observed frame lies 30-60 frames before the crossing event. This
re-implements PedestrianActionBenchmark's `ActionPredict.get_data_sequence` (with
normalize_boxes=False, as PCPA uses) without importing TensorFlow; `tests/check_samples.py`
verifies the two produce identical samples in identical order.

    python -m crosswatch.samples                    # all splits, full PIE
    python -m crosswatch.samples --videos set01/video_0001,set03/video_0001   # smoke-test subset

Writes data/cache/samples_{split}.npz with:
    set_id, vid_id (N,)  pid (N,)  frames (N,16)  bbox (N,16,4) [x1,y1,x2,y2 px]  speed (N,16) [km/h, OBD]
    label (N,) {0,1}  tte (N,) frames from last observed frame to event  event_frame (N,)
    occlusion (N,16) PIE occlusion tag per frame: 0 visible, 1 partly (25-75%), 2 fully (>75%) occluded
"""
import argparse
import contextlib
import io

import numpy as np

from . import config as C

LIST_KEYS = ["image", "pid", "bbox", "center", "obd_speed", "activities"]


def load_raw(split, imdb=None, videos=None, quiet=True):
    """PIE `generate_data_trajectory_sequence` with PAB's options, optionally restricted to some videos."""
    if imdb is None:
        imdb = C.pie_interface()(data_path=str(C.PIE_PATH))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf) if quiet else contextlib.nullcontext():
        raw = imdb.generate_data_trajectory_sequence(split, **C.PAB_DATA_OPTS)
    if videos:
        raw = filter_raw(raw, videos)
    return raw


def filter_raw(raw, videos):
    """Keep only tracks from the given 'setXX/video_XXXX' list. Applied identically for PCPA and our models."""
    videos = set(videos)
    keep = [i for i, seq in enumerate(raw["image"])
            if "/".join(seq[0].replace("\\", "/").split("/")[-3:-1]) in videos]
    out = dict(raw)
    for k, v in raw.items():
        if isinstance(v, list) and len(v) == len(raw["image"]):
            out[k] = [v[i] for i in keep]
    return out


def windows(raw, obs_len=C.OBS_LEN, tte=C.TTE, overlap=C.OVERLAP):
    """Sliding windows exactly as PAB get_data_sequence (time_to_event given as a [min, max] range)."""
    step = obs_len if overlap == 0 else int((1 - overlap) * obs_len)
    step = max(step, 1)
    out = {k: [] for k in ["image", "pid", "bbox", "speed", "label", "tte"]}
    for t in range(len(raw["bbox"])):
        n = len(raw["bbox"][t])
        start, end = n - obs_len - tte[1], n - obs_len - tte[0]
        for i in range(start, end + 1, step):
            sl = slice(i, i + obs_len)
            out["image"].append(raw["image"][t][sl])
            out["pid"].append(raw["pid"][t][i][0])
            out["bbox"].append(raw["bbox"][t][sl])
            out["speed"].append([s[0] for s in raw["obd_speed"][t][sl]])
            out["label"].append(raw["activities"][t][i][0])     # PAB uses crossing[:, 0]
            out["tte"].append(n - (i + obs_len))
    return out


def to_arrays(w):
    parts = [[p.replace("\\", "/").split("/")[-3:] for p in seq] for seq in w["image"]]
    frames = np.array([[int(p[2].split(".")[0]) for p in seq] for seq in parts], dtype=np.int32)
    tte = np.array(w["tte"], dtype=np.int32)
    return {
        "set_id": np.array([seq[0][0] for seq in parts]),
        "vid_id": np.array([seq[0][1] for seq in parts]),
        "pid": np.array(w["pid"]),
        "frames": frames,
        "bbox": np.array(w["bbox"], dtype=np.float32),
        "speed": np.array(w["speed"], dtype=np.float32),
        "label": np.array(w["label"], dtype=np.int64),
        "tte": tte,
        # tracks end at the crossing event; the event is tte frames after the last observed frame
        "event_frame": frames[:, -1] + tte,
    }


def add_occlusion(s, db):
    """Look up PIE's per-frame occlusion tags (not part of PAB's sequences) for each observed frame."""
    occ = np.zeros(s["frames"].shape, dtype=np.int8)
    lookup = {}
    for i, (set_id, vid_id, pid) in enumerate(zip(s["set_id"], s["vid_id"], s["pid"])):
        key = (str(set_id), str(vid_id), str(pid))
        if key not in lookup:
            a = db[key[0]][key[1]]["ped_annotations"][key[2]]
            lookup[key] = dict(zip(a["frames"], a["occlusion"]))
        occ[i] = [lookup[key].get(int(f), 0) for f in s["frames"][i]]
    s["occlusion"] = occ
    return s


def build(split, imdb=None, videos=None):
    if imdb is None:
        imdb = C.pie_interface()(data_path=str(C.PIE_PATH))
    s = to_arrays(windows(load_raw(split, imdb, videos)))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        db = imdb.generate_database()       # cached .pkl after the first call
    return add_occlusion(s, db)


def load(split, cache_dir=None):
    d = np.load((cache_dir or C.CACHE_DIR) / f"samples_{split}.npz")
    return {k: d[k] for k in d.files}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="train,val,test")
    ap.add_argument("--videos", default="", help="comma list of setXX/video_XXXX to restrict to (smoke tests)")
    a = ap.parse_args()
    videos = [v for v in a.videos.split(",") if v] or None
    C.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    imdb = C.pie_interface()(data_path=str(C.PIE_PATH))
    for split in a.splits.split(","):
        s = build(split, imdb, videos)
        np.savez_compressed(C.CACHE_DIR / f"samples_{split}.npz", **s)
        n, pos = len(s["label"]), int(s["label"].sum())
        print(f"{split:5s}: {n:6d} samples  ({pos} crossing / {n - pos} not)  "
              f"from {len(set(s['pid']))} pedestrians, {(s['occlusion'] > 0).any(1).mean():.0%} with occluded frames "
              f"-> {C.CACHE_DIR / f'samples_{split}.npz'}")


if __name__ == "__main__":
    main()
