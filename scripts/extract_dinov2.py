"""Cache frozen DINOv2 embeddings for every (frame, pedestrian) in the sample index, read straight from video.

Per (frame, pedestrian):  ped = tight box crop,  ctx = square crop 2x the box (local road context)
Per frame:                scene = whole frame at 448x252
Each embedding = [CLS token, mean patch token] -> 2 x 384 = 768 dims for ViT-S/14, stored as float16.

Output: data/cache/dinov2_vits14/<set>_<video>.npz   (~0.5 GB for all of PIE)

    python scripts/extract_dinov2.py                      # CUDA, Apple MPS, or CPU - whichever exists
    python scripts/extract_dinov2.py --model dinov2_vitb14 --batch 128
    python scripts/extract_dinov2.py --random-init --hub-local third_party/dinov2   # offline smoke test only
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crosswatch.device import get_device, use_amp  # noqa: E402  (sets MPS fallback before torch import)
import torch  # noqa: E402
from crosswatch import config as C  # noqa: E402
from crosswatch import samples as S  # noqa: E402
from crosswatch import video as V  # noqa: E402

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load_model(name, hub_local=None, random_init=False):
    if hub_local:
        return torch.hub.load(str(hub_local), name, source="local", pretrained=not random_init)
    return torch.hub.load("facebookresearch/dinov2", name, pretrained=not random_init)


@torch.no_grad()
def embed(model, imgs_bgr, device, amp):
    x = torch.from_numpy(np.stack([im[..., ::-1] for im in imgs_bgr]).copy()).permute(0, 3, 1, 2).float() / 255
    x = ((x - MEAN) / STD).to(device)
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
        out = model.forward_features(x)
    cls, patches = out["x_norm_clstoken"], out["x_norm_patchtokens"]
    return torch.cat([cls, patches.mean(1)], dim=1).float().cpu().numpy().astype(np.float16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="train,val,test")
    ap.add_argument("--model", default="dinov2_vits14")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--ctx-ratio", type=float, default=2.0)
    ap.add_argument("--hub-local", default=None, help="path to a local clone of facebookresearch/dinov2")
    ap.add_argument("--random-init", action="store_true", help="no pretrained weights (offline smoke test only)")
    ap.add_argument("--videos", default="", help="only these setXX/video_XXXX (e.g. to split work across jobs)")
    ap.add_argument("--device", default="auto", help="auto = cuda > mps > cpu")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    device = get_device(a.device)
    amp = use_amp(device)
    print(f"{a.model} on {device}")
    model = load_model(a.model, a.hub_local, a.random_init).to(device).eval()
    out_root = C.CACHE_DIR / a.model
    out_root.mkdir(parents=True, exist_ok=True)

    need = V.needed_crops([S.load(s) for s in a.splits.split(",")])
    if a.videos:
        need = {k: v for k, v in need.items() if "/".join(k) in a.videos.split(",")}
    t0 = time.time()
    for (set_id, vid_id), frames in sorted(need.items()):
        out = out_root / f"{set_id}_{vid_id}.npz"
        if out.exists() and not a.overwrite:
            print(f"{set_id}/{vid_id}: exists"); continue
        path = V.clip_path(set_id, vid_id)
        if not path.exists():
            print(f"  missing clip {path} - skipping"); continue
        keys, ped, ctx, scene_f, scene = [], [], [], [], []
        pb, cb, sb = [], [], []

        def flush(force=False):
            if pb and (force or len(pb) >= a.batch):
                both = embed(model, pb + cb, device, amp)
                ped.append(both[:len(pb)]); ctx.append(both[len(pb):]); pb.clear(); cb.clear()
            if sb and (force or len(sb) >= a.batch // 4):
                scene.append(embed(model, sb, device, amp)); sb.clear()

        for f, img in V.iter_frames(path, frames):
            for pid, bbox in frames[f].items():
                keys.append(f"{f}_{pid}")
                pb.append(V.box_crop(img, bbox, 224))
                cb.append(V.context_crop(img, bbox, 224, a.ctx_ratio))
            scene_f.append(f)
            sb.append(cv2.resize(img, (448, 252)))
            flush()
        flush(force=True)
        np.savez(out, ped_key=np.array(keys), ped=np.concatenate(ped), ctx=np.concatenate(ctx),
                 scene_frame=np.array(scene_f, dtype=np.int32), scene=np.concatenate(scene))
        print(f"{set_id}/{vid_id}: {len(keys)} crops, {len(scene_f)} frames ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
