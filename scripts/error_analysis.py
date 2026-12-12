"""Where does a model go wrong? Error rates by pedestrian size, own motion, ego speed, occlusion and horizon,
and whether pose-based runs fix those errors.

    python scripts/error_analysis.py --run opt_transformer_motion-depth_ens \
        --compare pose_only_stgcn_ens,stack_md+stgcn --out runs/error_analysis.md

Pedestrian motion = box-centre speed over the 16 observed frames in body heights per second (|d centre| / box height),
so it is comparable for near and far pedestrians: < 0.15 ~ standing, > 0.5 ~ clearly walking.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crosswatch import config as C  # noqa: E402
from crosswatch import samples as S  # noqa: E402

KEY = ["set_id", "vid_id", "pid", "last_frame"]


def sample_table():
    s = S.load("test")
    b = s["bbox"].astype(np.float64)
    h = np.maximum(b[..., 3] - b[..., 1], 1)
    cx, cy = (b[..., 0] + b[..., 2]) / 2, (b[..., 1] + b[..., 3]) / 2
    step = np.hypot(np.diff(cx, axis=1), np.diff(cy, axis=1)) / h[:, 1:]          # body heights per frame
    return pd.DataFrame({
        "set_id": s["set_id"], "vid_id": s["vid_id"], "pid": s["pid"].astype(str), "last_frame": s["frames"][:, -1],
        "height": h[:, -1], "ped_speed": step.mean(1) * C.FPS, "ego_kmh": s["speed"][:, -1],
        "occluded": s["occlusion"].max(1) > 0 if "occlusion" in s else False,
    })


def load(run):
    return pd.read_csv(C.RUNS_DIR / run / "test_preds.csv", dtype={"pid": str})[KEY + ["tte", "label", "prob"]]


def auc(y, p):
    return roc_auc_score(y, p) if 0 < y.mean() < 1 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="opt_transformer_motion-depth_ens")
    ap.add_argument("--compare", default="", help="comma-separated runs: AUC per bin next to --run")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    df = load(a.run).merge(sample_table(), on=KEY)
    others = [r for r in a.compare.split(",") if r]
    for r in others:
        df = df.merge(load(r)[KEY + ["prob"]].rename(columns={"prob": f"p_{r}"}), on=KEY)
    df["pred"] = df.prob >= 0.5
    df["fp"] = df.pred & (df.label == 0)
    df["fn"] = ~df.pred & (df.label == 1)
    df["err"] = df.fp | df.fn
    n_err = df.err.sum()

    bins = {
        "pedestrian height (px)": pd.cut(df.height, [0, 50, 80, 120, 200, 2000], right=False),
        "pedestrian motion (body heights/s)": pd.cut(df.ped_speed, [0, 0.15, 0.3, 0.5, 1, 100], right=False),
        "ego speed (km/h)": pd.cut(df.ego_kmh, [-1, 1, 10, 25, 200], right=False,
                                   labels=["stopped (<1)", "1-10", "10-25", ">25"]),
        "occluded in window": df.occluded.map({True: "yes", False: "no"}),
        "time to event (frames)": pd.cut(df.tte, [30, 41, 51, 61], right=False, labels=["30-40", "41-50", "51-60"]),
    }
    lines = [f"# Error analysis: `{a.run}` (test set)", "",
             f"{len(df)} samples, {n_err} errors ({df.fp.sum()} false alarms, {df.fn.sum()} missed crossings), "
             f"error rate {df.err.mean():.1%}.", ""]
    for name, cat in bins.items():
        hdr = ["bin", "samples", "% crossing", "error rate", "share of all errors", "false alarms", "missed",
               f"AUC {a.run}"] + [f"AUC {r}" for r in others]
        lines += [f"## By {name}", "", "| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
        for b, g in df.groupby(cat, observed=True):
            row = [str(b), f"{len(g)}", f"{g.label.mean():.0%}", f"{g.err.mean():.1%}", f"{g.err.sum() / n_err:.0%}",
                   f"{g.fp.sum()}", f"{g.fn.sum()}", f"{auc(g.label, g.prob):.3f}"]
            row += [f"{auc(g.label, g[f'p_{r}']):.3f}" for r in others]
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")
    text = "\n".join(lines)
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
