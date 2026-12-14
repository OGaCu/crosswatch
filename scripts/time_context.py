"""Inference cost of the context-feature models vs motion+depth.

    python scripts/time_context.py cloud_motion-depth cloud_final     # run-name prefixes (runs/<prefix>_s*)

Per prediction (one pedestrian, 16 frames), batch size 1 and batch 256, on the default device:
  model     forward pass of all seeds of the ensemble (features already computed)
  features  building the traffic / pdm inputs from annotations for one sample (CPU, Python)
Not included (shared by every model, or not needed with ground-truth annotations): pedestrian detection and
tracking, depth estimation, and in deployment a traffic-light detector + state classifier.
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crosswatch.device import get_device, sync  # noqa: E402
from crosswatch import config as C  # noqa: E402
from crosswatch import context as X  # noqa: E402
from crosswatch import samples as S  # noqa: E402
from crosswatch.models import build_model  # noqa: E402

import torch  # noqa: E402


def load_seeds(prefix, dev):
    models = []
    for p in sorted(C.RUNS_DIR.glob(f"{prefix}_s[0-9]*")):
        ck = torch.load(p / "best.pt", map_location="cpu", weights_only=False)
        a, sd = ck["args"], ck["model"]
        traj = sd["traj.2.weight"].shape[0] if "traj.2.weight" in sd else 0
        m = build_model(a["model"], ck["dims"], fusion=a["fusion"], d_model=a["d_model"], dropout=a["dropout"],
                        layers=a["layers"], base_groups=a.get("base", "motion").split(","), traj_dim=traj)
        m.load_state_dict(sd)
        models.append(m.to(dev).eval())
    return models, ck["dims"]


@torch.no_grad()
def model_ms(models, dims, dev, batch, n=100):
    x = {g: torch.randn(batch, C.OBS_LEN, d, device=dev) for g, d in dims.items()}
    run = lambda: [m(x) for m in models]  # noqa: E731
    for _ in range(10): run()
    sync(dev)
    t = time.perf_counter()
    for _ in range(n): run()
    sync(dev)
    return (time.perf_counter() - t) / n * 1000 / batch


def feature_ms(n=300):
    """Traffic + pdm features for n test samples, from the PIE database (database load not timed)."""
    import contextlib
    import io
    s = S.load("test")
    with contextlib.redirect_stdout(io.StringIO()):
        db = C.pie_interface()(data_path=str(C.PIE_PATH)).generate_database()
    idx = np.random.default_rng(0).choice(len(s["label"]), n, replace=False)
    prep = {}
    for i in idx:
        k = (str(s["set_id"][i]), str(s["vid_id"][i]))
        if k not in prep:
            v = db[k[0]][k[1]]
            prep[k] = (v, X._frame_index(v["traffic_annotations"]), X._frame_index(v["ped_annotations"]))
    t = time.perf_counter()
    for i in idx:
        v, tidx, pidx = prep[(str(s["set_id"][i]), str(s["vid_id"][i]))]
        me, bb = v["ped_annotations"][str(s["pid"][i])], s["bbox"][i].astype(np.float64)
        for j, f in enumerate(s["frames"][i]):
            X._traffic_frame(tidx.get(int(f), []), pidx.get(int(f), []), me, int(f), bb[j], float(s["speed"][i][j] < 1))
        xs, h = (bb[:, 0] + bb[:, 2]) / 2, np.maximum(bb[:, 3] - bb[:, 1], 1)
        _ = np.stack([np.abs(xs - C.IMG_W / 2), xs - xs[0], bb[:, 3] / h], -1)
    return (time.perf_counter() - t) / n * 1000


def main():
    dev = get_device("auto")
    print(f"| run | seeds | input dims | params | model ms / prediction, batch 1 | batch 256 |")
    print("|---|---|---|---|---|---|")
    for prefix in sys.argv[1:]:
        models, dims = load_seeds(prefix, dev)
        params = sum(p.numel() for p in models[0].parameters())
        print(f"| {prefix} | {len(models)} | {dict(dims)} | {params:,} | "
              f"{model_ms(models, dims, dev, 1):.2f} | {model_ms(models, dims, dev, 256):.4f} |")
    print(f"\nTraffic + pdm features from annotations: {feature_ms():.2f} ms per prediction (CPU, {dev} run).")
    print("Excluded: detection/tracking and depth (shared by all models); a deployed traffic-light detector.")


if __name__ == "__main__":
    main()
