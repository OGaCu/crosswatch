"""Comparison table across runs (all scored by crosswatch.metrics from their test_preds.csv).

    python scripts/compare.py                       # every runs/*/test_preds.csv
    python scripts/compare.py --runs pcpa,dinov2_gru,dinov2_transformer --out results.md
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crosswatch import config as C  # noqa: E402
from crosswatch import metrics as M  # noqa: E402

COLS = ["acc", "bacc", "f1", "precision", "recall", "auc", "auc_pab", "ap", "recall@fpr0.1"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    names = a.runs.split(",") if a.runs else sorted(p.parent.name for p in C.RUNS_DIR.glob("*/test_preds.csv"))
    rows, by_tte, by_occ = [], [], []
    ref = None
    for n in names:
        df = pd.read_csv(C.RUNS_DIR / n / "test_preds.csv")
        key = df[["set_id", "vid_id", "pid", "last_frame"]].astype(str).agg("|".join, axis=1).tolist()
        if ref is None:
            ref = key
        elif key != ref:
            print(f"WARNING: {n} was evaluated on different test samples than {names[0]} - not comparable")
        r = M.evaluate(df)
        rows.append({"run": n, "n": r["overall"]["n"], **{k: r["overall"][k] for k in COLS}})
        by_tte.append({"run": n, **{k: r[k]["auc"] for k in r if k.startswith("tte_")}})
        by_occ.append({"run": n, **{f"{k}_{m}": r[k][m] for k in ("visible", "occluded") if k in r
                                    for m in ("auc", "f1")}})
    out = ["## Overall (test set)", pd.DataFrame(rows).round(3).to_markdown(index=False),
           "", "## AUC by time-to-event (frames before crossing; 30 fps)",
           pd.DataFrame(by_tte).round(3).to_markdown(index=False),
           "", "## Visible vs occluded samples", pd.DataFrame(by_occ).round(3).to_markdown(index=False),
           "", "auc = ROC-AUC on probabilities; auc_pab = AUC on rounded predictions (PAB/PCPA paper convention)."]
    text = "\n".join(out)
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
