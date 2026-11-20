"""One metrics implementation for every model (no torch / TF imports).

All models write test predictions in the same CSV format (see `save_predictions`), and every
number in the comparison table comes from `evaluate()` on those CSVs.
"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)

PRED_COLS = ["set_id", "vid_id", "pid", "last_frame", "tte", "label", "prob"]
TTE_BINS = [(30, 40), (41, 50), (51, 60)]      # frames before the event: ~1.0-1.33 s, 1.37-1.67 s, 1.7-2.0 s


def recall_at_fpr(y, p, fpr_max=0.1):
    fpr, tpr, _ = roc_curve(y, p)
    ok = fpr <= fpr_max
    return float(tpr[ok].max()) if ok.any() else 0.0


def scores(y, p, thr=0.5):
    y, p = np.asarray(y).astype(int), np.asarray(p, dtype=float)
    yh = (p >= thr).astype(int)
    both = len(np.unique(y)) > 1
    return {
        "n": int(len(y)), "pos": int(y.sum()),
        "acc": accuracy_score(y, yh),
        "bacc": balanced_accuracy_score(y, yh) if both else np.nan,
        "precision": precision_score(y, yh, zero_division=0),
        "recall": recall_score(y, yh, zero_division=0),
        "f1": f1_score(y, yh, zero_division=0),
        "auc": roc_auc_score(y, p) if both else np.nan,
        # PAB / PCPA paper convention: AUC computed on *rounded* predictions. Report it so numbers are
        # comparable with the WACV'21 tables, but use `auc` for your own analysis.
        "auc_pab": roc_auc_score(y, yh) if both else np.nan,
        "ap": average_precision_score(y, p) if both else np.nan,
        "recall@fpr0.1": recall_at_fpr(y, p, 0.1) if both else np.nan,
    }


def evaluate(df, thr=0.5):
    """Overall, per time-to-event bin, and visible vs occluded (if the 'occluded' column is present)."""
    out = {"overall": scores(df.label, df.prob, thr)}
    for lo, hi in TTE_BINS:
        m = (df.tte >= lo) & (df.tte <= hi)
        out[f"tte_{lo}-{hi}"] = scores(df.label[m], df.prob[m], thr)
    if "occluded" in df:
        for name, m in [("visible", df.occluded == 0), ("occluded", df.occluded > 0)]:
            if m.any():
                out[name] = scores(df.label[m], df.prob[m], thr)
    return out


def save_predictions(path, samples, prob):
    """Standard prediction file: one row per test sample, in sample-index order."""
    df = pd.DataFrame({
        "set_id": samples["set_id"], "vid_id": samples["vid_id"], "pid": samples["pid"],
        "last_frame": samples["frames"][:, -1], "tte": samples["tte"], "label": samples["label"],
        "prob": np.asarray(prob, dtype=float).reshape(-1),
    })
    if "occlusion" in samples:
        df["occluded"] = (samples["occlusion"] > 0).any(1).astype(int)
    df.to_csv(path, index=False)
    return df


def save_metrics(path, metrics, extra=None):
    clean = json.loads(json.dumps({**(extra or {}), **metrics}, default=float))
    with open(path, "w") as f:
        json.dump(clean, f, indent=2)


def fmt(m):
    return " ".join(f"{k}={v:.3f}" for k, v in m.items() if k not in ("n", "pos"))
