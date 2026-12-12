"""Soft labels for knowledge distillation: replay a teacher (seed runs -> ensembles -> stack) on the TRAIN set.

The teacher is rebuilt from saved checkpoints exactly as its predictions were made:
  seed run   sigmoid(model(x)), shifted so its val-tuned threshold maps to 0.5          (train.py)
  ensemble   mean of seed logits, shifted by the ensemble threshold                     (ensemble.py)
  stack      logistic regression on ensemble logits (weights/bias from metrics.json)     (stack.py)
The replay is checked against the teacher's saved val/test predictions before anything is written.

    python scripts/teacher_soft_labels.py --teacher stack_md+stgcn
    python scripts/teacher_soft_labels.py --teacher stack_md            # pose-free control teacher

Writes runs/<teacher>/train_soft.csv: set_id, vid_id, pid, last_frame, label, prob (calibrated stack probability,
before the threshold shift). Existing files of the teacher and its component runs are not modified.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crosswatch.device import get_device  # noqa: E402  (sets MPS fallback before torch import)
from crosswatch import config as C  # noqa: E402
from crosswatch.data import CrossingDataset  # noqa: E402
from crosswatch.models import build_model  # noqa: E402

import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

KEY = ["set_id", "vid_id", "pid", "last_frame"]
_DATA = {}


def logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def sig(z):
    return 1 / (1 + np.exp(-z))


def dataset(split, inputs):
    k = (split, inputs)
    if k not in _DATA:
        _DATA[k] = CrossingDataset(split, inputs.split(","))
    return _DATA[k]


@torch.no_grad()
def seed_probs(run, split, dev):
    """Shifted probabilities of one seed run on `split`, in sample-index order (as train.py saves them)."""
    ck = torch.load(C.RUNS_DIR / run / "best.pt", map_location="cpu", weights_only=False)
    a = ck["args"]
    if ck.get("pca"):
        raise NotImplementedError(f"{run} uses PCA inputs; not needed for the motion/depth/pose teachers")
    m = build_model(a["model"], ck["dims"], fusion=a["fusion"], d_model=a["d_model"], dropout=a["dropout"],
                    layers=a["layers"], group_drop=a["group_drop"], feat_noise=a["feat_noise"])
    m.load_state_dict(ck["model"]); m.to(dev).eval()
    ds = dataset(split, a["inputs"])
    p = np.concatenate([torch.sigmoid(m({k: v.to(dev) for k, v in x.items()})).float().cpu().numpy()
                        for x, _ in DataLoader(ds, batch_size=256)])
    thr = json.loads((C.RUNS_DIR / run / "metrics.json").read_text())["threshold"]
    return sig(logit(p) - logit(thr)) if a.get("tune_thr") else p, ds


def ensemble_probs(run, split, dev):
    m = json.loads((C.RUNS_DIR / run / "metrics.json").read_text())
    seeds = [seed_probs(r, split, dev) for r in m["ensemble_of"]]
    p = sig(np.mean([logit(s[0]) for s in seeds], 0) - logit(m["threshold"]))
    return p, seeds[0][1]


def frame(ds, p):
    s = ds.s
    return pd.DataFrame({"set_id": s["set_id"], "vid_id": s["vid_id"], "pid": s["pid"].astype(str),
                         "last_frame": s["frames"][:, -1], "label": s["label"].astype(int), "prob": p})


def teacher(name, split, dev):
    """(raw calibrated prob, shifted prob as saved, dataset) for a stack teacher."""
    m = json.loads((C.RUNS_DIR / name / "metrics.json").read_text())
    if "stack_of" not in m:
        raise SystemExit(f"{name} is not a stack (scripts/stack.py); stack a single run to use it as a teacher")
    comps = [ensemble_probs(r, split, dev) for r in m["stack_of"]]
    z = sum(m["weights"][r] * logit(p) for r, (p, _) in zip(m["stack_of"], comps)) + m["bias"]
    raw = sig(z)
    return raw, sig(logit(raw) - logit(m["threshold"])), comps[0][1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True, help="a stack run under runs/ (made by scripts/stack.py)")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    dev = get_device(a.device)
    for split in ("val", "test"):                                   # replay must reproduce the saved predictions
        _, shifted, ds = teacher(a.teacher, split, dev)
        saved = pd.read_csv(C.RUNS_DIR / a.teacher / f"{split}_preds.csv", dtype={"pid": str})
        mine = frame(ds, shifted).merge(saved[KEY + ["prob"]], on=KEY, suffixes=("", "_saved"))
        err = np.abs(mine.prob - mine.prob_saved).max()
        print(f"{a.teacher} replay on {split}: {len(mine)}/{len(saved)} samples matched, max |diff| {err:.2e}")
        if len(mine) != len(saved) or err > 1e-3:
            raise SystemExit("teacher replay does not match its saved predictions - not writing soft labels")
    raw, _, ds = teacher(a.teacher, "train", dev)
    out = C.RUNS_DIR / a.teacher / "train_soft.csv"
    frame(ds, raw).to_csv(out, index=False)
    y = ds.s["label"]
    print(f"wrote {out}: {len(raw)} train samples, mean soft label {raw.mean():.3f} (hard {y.mean():.3f}), "
          f"teacher train acc {((raw >= 0.5) == y).mean():.3f}")


if __name__ == "__main__":
    main()
