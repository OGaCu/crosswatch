"""Combine already-trained runs by stacking: logistic regression on their logits, fit on the VALIDATION set only.

    python scripts/stack.py --runs opt_transformer_motion-depth_ens,pose_only_stgcn_ens --name stack_md+stgcn

logit_stack = w1 * logit(run1) + w2 * logit(run2) + ... + b, weights fit on val (L2, C=--C), then the decision
threshold is tuned on val (max (F1 + balanced accuracy) / 2) and shifted to 0.5, as train.py / ensemble.py do.
Test predictions are never used for fitting.
--situation standing adds a "pedestrian is standing" indicator (box-centre speed < 0.15 body heights/s over the 16
observed frames, computed from the boxes only) and its product with every run's logit except the first, so the
stacker can weigh those runs differently for standing and moving pedestrians. Inputs are read from runs/<run>/{val,test}_preds.csv; nothing in those
runs is changed. Writes runs/<name>/{val_preds.csv, test_preds.csv, metrics.json} (weights in metrics.json).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crosswatch import config as C  # noqa: E402
from crosswatch import metrics as M  # noqa: E402

KEY = ["set_id", "vid_id", "pid", "last_frame"]


def logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def load(runs, split):
    dfs = [pd.read_csv(C.RUNS_DIR / r / f"{split}_preds.csv", dtype={"pid": str}).sort_values(KEY)
           .reset_index(drop=True) for r in runs]
    for r, d in zip(runs[1:], dfs[1:]):
        assert (d[KEY].to_numpy() == dfs[0][KEY].to_numpy()).all(), f"{r}: {split} samples differ from {runs[0]}"
    return dfs[0], np.stack([logit(d.prob) for d in dfs], 1)


def standing(df, split, thr=0.15):
    """1.0 where the pedestrian's box centre moves < thr body heights per second (observed window), aligned to df."""
    from crosswatch import samples as S
    s = S.load(split)
    b = s["bbox"].astype(np.float64)
    h = np.maximum(b[..., 3] - b[..., 1], 1)
    cx, cy = (b[..., 0] + b[..., 2]) / 2, (b[..., 1] + b[..., 3]) / 2
    v = (np.hypot(np.diff(cx, axis=1), np.diff(cy, axis=1)) / h[:, 1:]).mean(1) * C.FPS
    sp = pd.DataFrame({"set_id": s["set_id"], "vid_id": s["vid_id"], "pid": s["pid"].astype(str),
                       "last_frame": s["frames"][:, -1], "st": (v < thr).astype(float)})
    return df[KEY].merge(sp, on=KEY, how="left")["st"].to_numpy()


def situate(df, x, split, mode):
    if mode == "none":
        return x
    st = standing(df, split)[:, None]
    return np.concatenate([x, st, x[:, 1:] * st], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="comma-separated run folders under runs/")
    ap.add_argument("--name", required=True)
    ap.add_argument("--C", type=float, default=1.0, help="inverse L2 strength of the stacker")
    ap.add_argument("--situation", choices=["none", "standing"], default="none")
    a = ap.parse_args()
    runs = a.runs.split(",")
    val, xv = load(runs, "val")
    test, xt = load(runs, "test")
    xv, xt = situate(val, xv, "val", a.situation), situate(test, xt, "test", a.situation)
    lr = LogisticRegression(C=a.C, max_iter=1000).fit(xv, val.label)
    pv, pt = lr.predict_proba(xv)[:, 1], lr.predict_proba(xt)[:, 1]
    cands = np.unique(np.quantile(pv, np.linspace(0.02, 0.98, 97)))
    obj = [(lambda r: r["f1"] + r["bacc"])(M.scores(val.label, pv, t)) for t in cands]
    thr = float(cands[int(np.argmax(obj))])
    shift = lambda p: 1 / (1 + np.exp(-(logit(p) - logit(thr))))  # noqa: E731
    out = C.RUNS_DIR / a.name
    out.mkdir(parents=True, exist_ok=True)
    for df, p, split in ((val, pv, "val"), (test, pt, "test")):
        df = df.copy(); df["prob"] = shift(p)
        df.to_csv(out / f"{split}_preds.csv", index=False)
        if split == "test":
            res = M.evaluate(df)
    names = runs + (["standing"] + [f"{r} x standing" for r in runs[1:]] if a.situation == "standing" else [])
    w = dict(zip(names, map(float, lr.coef_[0])))
    M.save_metrics(out / "metrics.json", res, {"stack_of": runs, "weights": w, "bias": float(lr.intercept_[0]),
                                               "threshold": thr, "C": a.C, "situation": a.situation})
    print(f"[{a.name}] weights " + ", ".join(f"{r} {v:+.3f}" for r, v in w.items()) + f"  thr {thr:.3f}")
    print(f"[{a.name}] TEST", M.fmt(res["overall"]))


if __name__ == "__main__":
    main()
