"""Seed-averaged VALIDATION scores of run groups, for choosing between variants without looking at the test set.

    python scripts/val_select.py --runs "smooth_motion-depth-pose,sweep_kalman_motion-depth-pose" [--out file.md]

Each group is runs/<name>_s*/val_preds.csv (probabilities already shifted so 0.5 is the tuned threshold).
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crosswatch import config as C  # noqa: E402


def scores(f):
    d = pd.read_csv(f)
    yh, y = d.prob >= 0.5, d.label == 1
    tp, fp, fn = (yh & y).sum(), (yh & ~y).sum(), (~yh & y).sum()
    return {"acc": (yh == y).mean(), "f1": 2 * tp / (2 * tp + fp + fn), "auc": roc_auc_score(y, d.prob),
            "ap": average_precision_score(y, d.prob)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out")
    a = ap.parse_args()
    lines = ["| run group | seeds | val acc | val F1 | val AUC | val AP |", "|---|---|---|---|---|---|"]
    for name in a.runs.split(","):
        fs = sorted(C.RUNS_DIR.glob(f"{name}_s*/val_preds.csv"))
        if not fs:
            lines.append(f"| {name} | 0 | | | | |"); continue
        df = pd.DataFrame([scores(f) for f in fs])
        lines.append(f"| {name} | {len(fs)} | " + " | ".join(
            f"{df[k].mean():.4f} ± {df[k].std(ddof=0):.4f}" for k in ("acc", "f1", "auc", "ap")) + " |")
    text = "\n".join(lines) + "\n"
    print(text)
    if a.out:
        Path(a.out).write_text(text)


if __name__ == "__main__":
    main()
