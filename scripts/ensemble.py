"""Average the seeds of one configuration into an ensemble (mean of logits), threshold tuned on validation.

    python scripts/ensemble.py --prefix opt_gru_ped-ctx-motion-depth      # runs/<prefix>_s* -> runs/<prefix>_ens

Needs val_preds.csv in every seed run (written by train.py on the optimize branch).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crosswatch import config as C  # noqa: E402
from crosswatch import metrics as M  # noqa: E402


def logit(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    seeds = sorted(p for p in C.RUNS_DIR.glob(f"{a.prefix}_s[0-9]*") if (p / "val_preds.csv").exists())
    if len(seeds) < 2:
        sys.exit(f"need >= 2 seed runs with val_preds.csv for {a.prefix}, found {len(seeds)}")
    avg = {}
    for split in ("val", "test"):
        dfs = [pd.read_csv(p / f"{split}_preds.csv") for p in seeds]
        out = dfs[0].copy()
        out["prob"] = 1 / (1 + np.exp(-np.mean([logit(d.prob.to_numpy()) for d in dfs], 0)))
        avg[split] = out
    # threshold = max (F1 + balanced accuracy) / 2 on validation, then shift so it maps to 0.5 (as train.py does)
    pv = avg["val"].prob.to_numpy()
    cands = np.unique(np.quantile(pv, np.linspace(0.02, 0.98, 97)))
    obj = [(lambda r: r["f1"] + r["bacc"])(M.scores(avg["val"].label, pv, t)) for t in cands]
    thr = float(cands[int(np.argmax(obj))])
    for d in avg.values():
        d["prob"] = 1 / (1 + np.exp(-(logit(d.prob.to_numpy()) - logit(np.array(thr)))))
    run_dir = C.RUNS_DIR / (a.out or f"{a.prefix}_ens")
    run_dir.mkdir(parents=True, exist_ok=True)
    avg["val"].to_csv(run_dir / "val_preds.csv", index=False)
    avg["test"].to_csv(run_dir / "test_preds.csv", index=False)
    res = M.evaluate(avg["test"])
    M.save_metrics(run_dir / "metrics.json", res, {"ensemble_of": [p.name for p in seeds], "threshold": thr})
    print(f"[{run_dir.name}] {len(seeds)} seeds, thr {thr:.3f}  TEST", M.fmt(res["overall"]))


if __name__ == "__main__":
    main()
