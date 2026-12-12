"""Paired bootstrap: is run X really better than a baseline on the test set?

Resamples *pedestrians* (with replacement), not samples: one pedestrian contributes many overlapping windows,
so a per-sample bootstrap would overstate the confidence. Both runs are scored on the same resampled set, each
at 0.5 (train.py / ensemble.py already shift saved probabilities so the validation-tuned threshold maps to 0.5,
as metrics.json is computed), and the difference is recorded.

    python scripts/bootstrap_compare.py --base pose_tf_motion-depth_ens --runs pose_abl_feet_ens,pose_tf_motion-depth-pose_ens
    python scripts/bootstrap_compare.py --base ... --runs ... --n 5000 --out runs/pose_significance.md

Reports per metric: observed difference, 95% CI, and p = two-sided bootstrap p-value (share of resamples on the
other side of 0, x2). Uncorrected for multiple comparisons: with many runs, expect ~1 in 20 to reach p < 0.05 by chance.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crosswatch import config as C  # noqa: E402

KEY = ["set_id", "vid_id", "pid", "last_frame"]


def load(run):
    df = pd.read_csv(C.RUNS_DIR / run / "test_preds.csv", dtype={"pid": str})
    return df.sort_values(KEY).reset_index(drop=True), 0.5          # probs already calibrated to threshold 0.5


def metrics(y, p, thr):
    yh = p >= thr
    tp, fp, fn = (yh & y).sum(), (yh & ~y).sum(), (~yh & y).sum()
    return {"acc": (yh == y).mean(), "f1": 2 * tp / max(2 * tp + fp + fn, 1), "auc": roc_auc_score(y, p),
            "ap": average_precision_score(y, p)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--runs", required=True, help="comma-separated runs to compare against --base")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    base, tb = load(a.base)
    y = base.label.to_numpy().astype(bool)
    peds = (base.set_id + "/" + base.vid_id + "/" + base.pid).to_numpy()
    uniq, inv = np.unique(peds, return_inverse=True)
    members = [np.where(inv == i)[0] for i in range(len(uniq))]
    rng = np.random.default_rng(a.seed)
    boots = [np.concatenate([members[i] for i in rng.integers(0, len(uniq), len(uniq))]) for _ in range(a.n)]
    pb = base.prob.to_numpy()
    mb = [metrics(y[b], pb[b], tb) for b in boots]
    m0 = metrics(y, pb, tb)

    lines = [f"# Paired bootstrap vs `{a.base}`", "",
             f"{len(y)} test samples from {len(uniq)} pedestrians, {a.n} pedestrian-level resamples. "
             "diff = run - base; p two-sided, uncorrected.", "",
             "| run | acc | Δacc [95% CI] | p | f1 | Δf1 [95% CI] | p | auc | Δauc [95% CI] | p | ap | Δap [95% CI] | p |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
             f"| {a.base} (base) | {m0['acc']:.3f} | | | {m0['f1']:.3f} | | | {m0['auc']:.3f} | | | {m0['ap']:.3f} | | |"]
    for run in a.runs.split(","):
        df, tr = load(run)
        assert (df[KEY].to_numpy() == base[KEY].to_numpy()).all(), f"{run}: different test samples"
        pr = df.prob.to_numpy()
        m1 = metrics(y, pr, tr)
        row = [run]
        for k in ("acc", "f1", "auc", "ap"):
            d = np.array([metrics(y[b], pr[b], tr)[k] - mbb[k] for b, mbb in zip(boots, mb)])
            lo, hi = np.percentile(d, [2.5, 97.5])
            p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
            row += [f"{m1[k]:.3f}", f"{m1[k] - m0[k]:+.3f} [{lo:+.3f}, {hi:+.3f}]", f"{p:.2f}"]
        lines.append("| " + " | ".join(row) + " |")
    text = "\n".join(lines)
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n")
        print("wrote", a.out)


if __name__ == "__main__":
    main()
