"""Cache YOLOv8-pose 2D keypoints for every (frame, pedestrian) in the sample index, read straight from video.

The pedestrian is the one PIE annotates (its box tracks the same person over the window), so pose is estimated
top-down on that box: crop the box enlarged by --pad, run YOLOv8-pose on the crop, keep the person detection that
overlaps the annotated box most. No identity switches; a frame gets conf 0 only if YOLO finds nobody there.

Output: data/cache/pose_<model>/<set>_<video>.npz
    key   (M,)        "<frame>_<pid>"
    kp    (M, 17, 3)  COCO-17 joints: x, y normalised to the annotated box (0..1 inside it), confidence
    box   (M, 4)      annotated box, pixels
    det   (M,)        YOLO person-detection confidence of the chosen person (0 = none found)

    python scripts/extract_pose.py                                    # all splits, every clip present
    python scripts/extract_pose.py --videos set03/video_0010 --vis 20 # one clip + 20 overlay images to check
    python scripts/extract_pose.py --model yolov8x-pose --imgsz 384   # larger model
Then:  python scripts/train.py --model transformer --inputs motion,depth,pose --opt ...
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crosswatch import config as C  # noqa: E402
from crosswatch import samples as S  # noqa: E402
from crosswatch import video as V  # noqa: E402
from crosswatch.pose import cache_dir  # noqa: E402
from crosswatch.pose_overlay import PoseEstimator, crop_region, draw_skeleton, pick  # noqa: E402

def draw(crop, kp):
    s = 256 / max(crop.shape[:2])
    img = cv2.resize(crop, None, fx=s, fy=s)
    k = kp.copy(); k[:, :2] *= s
    return draw_skeleton(img, k, thickness=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="train,val,test")
    ap.add_argument("--model", default="yolov8m-pose", help="yolov8{n,s,m,l,x}-pose; weights download on first use")
    ap.add_argument("--imgsz", type=int, default=320, help="YOLO input size for each pedestrian crop")
    ap.add_argument("--pad", type=float, default=1.3, help="enlarge the PIE box by this factor for the crop")
    ap.add_argument("--batch", type=int, default=64, help="crops per YOLO call")
    ap.add_argument("--videos", default="", help="only these setXX/video_XXXX, comma-separated")
    ap.add_argument("--device", default="auto", help="auto = cuda > mps > cpu")
    ap.add_argument("--vis", type=int, default=0, help="save this many overlay crops per clip to <cache>/pose_vis/")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    est = PoseEstimator(a.model, a.device, a.imgsz, a.pad)
    print(f"{a.model} on {est.device}, crop pad {a.pad}, imgsz {a.imgsz}")

    out_root = cache_dir(a.model)
    out_root.mkdir(parents=True, exist_ok=True)
    vis_root = C.CACHE_DIR / "pose_vis"
    need = V.needed_crops([S.load(s) for s in a.splits.split(",")])
    if a.videos:
        need = {k: v for k, v in need.items() if "/".join(k) in a.videos.split(",")}
    t0, done = time.time(), 0
    for (set_id, vid_id), frames in sorted(need.items()):
        out = out_root / f"{set_id}_{vid_id}.npz"
        if out.exists() and not a.overwrite:
            print(f"{set_id}/{vid_id}: exists"); continue
        path = V.clip_path(set_id, vid_id)
        if not path.exists():
            print(f"  missing clip {path} - skipping"); continue
        keys, kps, boxes, dets, n_vis, t1 = [], [], [], [], 0, time.time()
        pend = []                                                      # (key, box, region, crop)

        def flush():
            nonlocal n_vis
            if not pend:
                return
            res = est.run([p[3] for p in pend])
            for (key, b, r, crop), rr in zip(pend, res):
                bx = np.array([b[0] - r[0], b[1] - r[1], b[2] - r[0], b[3] - r[1]], np.float32)
                kp, det = pick(rr, bx)
                norm = np.zeros((17, 3), np.float32)
                if kp is not None:
                    w, h = max(bx[2] - bx[0], 1.0), max(bx[3] - bx[1], 1.0)
                    norm = np.stack([(kp[:, 0] - bx[0]) / w, (kp[:, 1] - bx[1]) / h, kp[:, 2]], -1)
                    if n_vis < a.vis and int(key.split("_")[0]) % 15 == 0:
                        vis_root.mkdir(parents=True, exist_ok=True)
                        cv2.imwrite(str(vis_root / f"{set_id}_{vid_id}_{key}.jpg"), draw(crop, kp))
                        n_vis += 1
                keys.append(key); kps.append(norm); boxes.append(b); dets.append(det)
            pend.clear()

        for f, img in V.iter_frames(path, frames.keys()):
            for pid, b in frames[f].items():
                r = crop_region(b, a.pad)
                pend.append((f"{f}_{pid}", np.asarray(b[:4], np.float32), r, img[r[1]:r[3], r[0]:r[2]].copy()))
            if len(pend) >= a.batch:
                flush()
        flush()
        kp = np.stack(kps) if kps else np.zeros((0, 17, 3), np.float32)
        det = np.array(dets, np.float32)
        np.savez_compressed(out, key=np.array(keys), kp=kp, box=np.array(boxes, np.float32), det=det)
        done += 1
        print(f"{set_id}/{vid_id}: {len(keys)} pedestrian-frames, person found in {(det > 0).mean():.1%}, "
              f"mean joint conf {kp[..., 2][det > 0].mean() if (det > 0).any() else 0:.2f}, "
              f"{time.time() - t1:.0f}s (total {time.time() - t0:.0f}s)", flush=True)
    print(f"done: {done} clips -> {out_root}")


if __name__ == "__main__":
    main()
