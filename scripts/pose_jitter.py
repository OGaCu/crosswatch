"""Temporal consistency of the keypoints: frame-to-frame jitter and dropouts, raw vs cleaned (CW_POSE_SMOOTH steps).

    python scripts/pose_jitter.py      # -> docs/results/pose/pose_jitter.md

Jitter = distance of a joint from the midpoint of its previous and next positions (box heights; 0 for smooth motion),
over joints detected in all three frames. YOLOv8-pose runs on every frame independently, so this measures noise.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crosswatch import config as C  # noqa: E402
from crosswatch import pose as P  # noqa: E402
from crosswatch import samples as S  # noqa: E402

STEPS = ["", "swap", "swap+fill", "swap+fill+sg"]


def stats(kp, h):
    xy, ok = kp[..., :2], kp[..., 2] > 0
    mid = ok[:, 1:-1] & ok[:, :-2] & ok[:, 2:]
    r = np.linalg.norm(xy[:, 1:-1] - (xy[:, :-2] + xy[:, 2:]) / 2, axis=-1)
    hm = np.broadcast_to(h[:, 1:-1, None], r.shape)
    drop = (~ok[:, 1:-1] & ok[:, :-2] & ok[:, 2:]).sum() / max((ok[:, :-2] & ok[:, 2:]).sum(), 1)
    step = np.linalg.norm(np.diff(xy, axis=1), axis=-1)[ok[:, 1:] & ok[:, :-1]]
    out = {"present": ok.mean(), "drop": drop, "med": np.median(r[mid]), "p90": np.percentile(r[mid], 90),
           "px": np.median((r * hm)[mid]), "step": np.median(step)}
    out.update({p: np.median(r[..., js][mid[..., js]])
                for p, js in P.PARTS.items()})
    out["size"] = {f"{lo}-{hi}": np.median(r[mid & (hm >= lo) & (hm < hi)])
                   for lo, hi in ((0, 80), (80, 120), (120, 200), (200, 10000))}
    return out


def main():
    s = S.load("test")
    b = s["bbox"].astype(np.float64)
    h = np.maximum(b[..., 3] - b[..., 1], 1)
    raw = P.load_keypoints(s, smooth="")
    res = {st: stats(P.temporal_cleanup(raw, st) if st else raw, h) for st in STEPS}
    cx, cy = (b[..., 0] + b[..., 2]) / 2 / h, (b[..., 1] + b[..., 3]) / 2 / h
    box = np.median(np.hypot(cx[:, 1:-1] - (cx[:, :-2] + cx[:, 2:]) / 2, cy[:, 1:-1] - (cy[:, :-2] + cy[:, 2:]) / 2))
    lines = ["# Temporal consistency of the keypoints (test set)", "",
             "Jitter = distance of a joint from the midpoint of its previous and next positions, in box heights "
             f"(median over joints seen in 3 consecutive frames). Annotated PIE box centre, for reference: {box:.4f}.",
             "", "| keypoints | joints present | 1-frame dropouts | jitter median | jitter p90 | jitter px | "
             "joint step / frame | head | torso | arms | feet |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for st, r in res.items():
        lines.append(f"| {st or 'raw'} | {r['present']:.3f} | {r['drop']:.3f} | {r['med']:.4f} | {r['p90']:.4f} | "
                     f"{r['px']:.2f} | {r['step']:.4f} | " + " | ".join(f"{r[p]:.4f}" for p in P.PARTS) + " |")
    lines += ["", "Jitter median by pedestrian height (box heights):", "",
              "| keypoints | " + " | ".join(f"{k} px" for k in res[''].get('size')) + " |", "|---|---|---|---|---|"]
    for st, r in res.items():
        lines.append(f"| {st or 'raw'} | " + " | ".join(f"{v:.4f}" for v in r["size"].values()) + " |")
    text = "\n".join(lines) + "\n"
    (C.ROOT / "docs" / "results" / "pose" / "pose_jitter.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
