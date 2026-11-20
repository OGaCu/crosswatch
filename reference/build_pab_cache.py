"""Write PCPA's image cache straight from the MP4 clips, so PAB never needs extracted PNG frames.

PAB looks for  <PAB_DIR>/data/features/pie/local_box_c3d_raw/<set>/<video>/<frame:05d>_<pid>.pkl
(a 112x112x3 uint8 pedestrian crop) and only reads the image if that file is missing. This script
fills exactly those files for every sample in the index (about 76k crops, ~3 GB for all of PIE,
instead of 1-3 TB of PNGs).

    python reference/build_pab_cache.py                 # uses data/cache/samples_*.npz
"""
import argparse
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crosswatch import config as C  # noqa: E402
from crosswatch import samples as S  # noqa: E402
from crosswatch import video as V  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="train,val,test")
    ap.add_argument("--size", type=int, default=112, help="112 for C3D (PCPA), 224 for I3D")
    ap.add_argument("--videos", default="", help="only these setXX/video_XXXX (e.g. to split work across jobs)")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    need = V.needed_crops([S.load(s) for s in a.splits.split(",")])
    if a.videos:
        need = {k: v for k, v in need.items() if "/".join(k) in a.videos.split(",")}
    root = C.PAB_DIR / "data" / "features" / "pie" / "local_box_c3d_raw"
    total = sum(len(p) for fr in need.values() for p in fr.values())
    done, skipped, t0 = 0, 0, time.time()
    for (set_id, vid_id), frames in sorted(need.items()):
        out_dir = root / set_id / vid_id
        out_dir.mkdir(parents=True, exist_ok=True)
        todo = {f: peds for f, peds in frames.items()
                if a.overwrite or any(not (out_dir / f"{f:05d}_{pid}.pkl").exists() for pid in peds)}
        skipped += sum(len(p) for f, p in frames.items() if f not in todo)
        path = V.clip_path(set_id, vid_id)
        if todo and not path.exists():
            print(f"  missing clip {path} - skipping {len(todo)} frames"); continue
        for f, img in V.iter_frames(path, todo):
            for pid, bbox in todo[f].items():
                with open(out_dir / f"{f:05d}_{pid}.pkl", "wb") as fh:
                    pickle.dump(V.box_crop(img, bbox, a.size), fh, pickle.HIGHEST_PROTOCOL)
                done += 1
        print(f"{set_id}/{vid_id}: {done + skipped}/{total} crops  ({time.time() - t0:.0f}s)")
    print(f"wrote {done}, already present {skipped} -> {root}")


if __name__ == "__main__":
    main()
