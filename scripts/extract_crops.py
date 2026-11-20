"""Cut the 112x112 pedestrian crops PCPA needs, straight from the MP4 clips (no PNG extraction).

Crop = tight bounding box, longest side resized to 112, zero-padded to a square (PAB's 'pad_resize'),
BGR uint8 - pixel-identical to PAB's crops from extracted frames.

Output: data/cache/crops112/<set>_<video>.npy  (N, 112, 112, 3) uint8   + <set>_<video>_keys.npy  ("frame_pid")
About 76k crops / ~3 GB for all of PIE.

    python scripts/extract_crops.py
    python scripts/extract_crops.py --videos set03/video_0010
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crosswatch import config as C  # noqa: E402
from crosswatch import samples as S  # noqa: E402
from crosswatch import video as V  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="train,val,test")
    ap.add_argument("--videos", default="")
    ap.add_argument("--size", type=int, default=112)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    need = V.needed_crops([S.load(s) for s in a.splits.split(",")])
    if a.videos:
        need = {k: v for k, v in need.items() if "/".join(k) in a.videos.split(",")}
    out_root = C.CACHE_DIR / f"crops{a.size}"
    out_root.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for (set_id, vid_id), frames in sorted(need.items()):
        out = out_root / f"{set_id}_{vid_id}.npy"
        if out.exists() and not a.overwrite:
            print(f"{set_id}/{vid_id}: exists"); continue
        path = V.clip_path(set_id, vid_id)
        if not path.exists():
            print(f"  missing clip {path} - skipping"); continue
        keys, crops = [], []
        for f, img in V.iter_frames(path, frames):
            for pid, bbox in frames[f].items():
                keys.append(f"{f}_{pid}")
                crops.append(V.box_crop(img, bbox, a.size))
        np.save(out_root / f"{set_id}_{vid_id}_keys.npy", np.array(keys))
        np.save(out, np.stack(crops))
        print(f"{set_id}/{vid_id}: {len(keys)} crops ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
