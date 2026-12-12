"""Body language before the crossing decision: how pose cues and box motion separate crossers from non-crossers
as the event approaches, and whether pose adds more at longer horizons.

    python scripts/pose_timeline.py      # -> figures/fig_pose_timeline.{png,pdf}, docs/results/pose/pose_timeline.md

Part 1 (all splits, descriptive): every observed (pedestrian, frame) of the sample index, binned by time to the
PIE event (crossing onset, or the crossing point for non-crossers). Per bin, each cue's ability to tell crossers from
non-crossers is measured as a per-frame AUC (0.5 = no information; values below 0.5 are folded, i.e. the cue
separates in the opposite direction, so 1 - AUC is shown with its sign kept in the table).
Part 2 (test set, 10 seeds): seed-averaged AUC / F1 of motion, + pose, + depth, + depth + pose per time-to-event bin.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crosswatch import config as C  # noqa: E402
from crosswatch import pose as P  # noqa: E402
from crosswatch import samples as S  # noqa: E402

CUES = {   # name: (description, column)
    "box speed": "box-centre speed, body heights / s (trajectory)",
    "leg motion": "knee + ankle speed relative to the box, box heights / s",
    "stride": "ankle separation / leg length",
    "facing camera": "shoulder width / torso length (0 = side-on)",
    "head turn": "|nose offset from shoulder centre| / shoulder width",
    "lean": "|shoulder centre - hip centre| x / torso length",
    "looking (PIE label)": "annotated `look` = looking at traffic",
}


def frame_table(split, db):
    s = S.load(split)
    kp = P.load_keypoints(s)                                         # (N,16,17,3), conf 0 = missing
    eng = P.engineered(kp)                                           # orientation, lean, yaw, stride, raise
    b = s["bbox"].astype(np.float64)
    h = np.maximum(b[..., 3] - b[..., 1], 1)
    cx, cy = (b[..., 0] + b[..., 2]) / 2, (b[..., 1] + b[..., 3]) / 2
    box_v = np.zeros_like(h)
    box_v[:, 1:] = np.hypot(np.diff(cx, axis=1), np.diff(cy, axis=1)) / h[:, 1:] * C.FPS
    legs = [P.L_KN, P.R_KN, P.L_AN, P.R_AN]
    xy, ok = kp[..., legs, :2], kp[..., legs, 2] > 0
    lv = np.full(h.shape, np.nan)
    both = ok[:, 1:] & ok[:, :-1]
    sp = np.linalg.norm(np.diff(xy, axis=1), axis=-1) * C.FPS            # (N,15,4) box heights / s
    with np.errstate(invalid="ignore"):
        lv[:, 1:] = np.where(both.any(-1), (sp * both).sum(-1) / np.maximum(both.sum(-1), 1), np.nan)
    has = (kp[..., 2] > 0).any(-1)
    rows = []
    N, T = s["frames"].shape
    for i in range(N):
        an = db[str(s["set_id"][i])][str(s["vid_id"][i])]["ped_annotations"][str(s["pid"][i])]
        pos = {f: j for j, f in enumerate(an["frames"])}
        for t in range(T):
            f = int(s["frames"][i, t])
            ok_pose = has[i, t]
            rows.append((str(s["set_id"][i]), str(s["vid_id"][i]), str(s["pid"][i]), f,
                         (int(s["event_frame"][i]) - f) / C.FPS, int(s["label"][i]),
                         box_v[i, t] if t > 0 else np.nan,
                         lv[i, t] if ok_pose else np.nan,
                         eng[i, t, 3] if ok_pose and eng[i, t, 3] != 0 else np.nan,
                         eng[i, t, 0] if ok_pose and eng[i, t, 0] != 0 else np.nan,
                         abs(eng[i, t, 2]) if ok_pose and eng[i, t, 2] != 0 else np.nan,
                         abs(eng[i, t, 1]) if ok_pose and eng[i, t, 1] != 0 else np.nan,
                         an["behavior"]["look"][pos[f]]))
    cols = ["set_id", "vid_id", "pid", "frame", "t_event", "crosses", *CUES]
    return pd.DataFrame(rows, columns=cols)


def part1():
    db = C.pie_interface()(data_path=str(C.PIE_PATH)).generate_database()
    df = pd.concat([frame_table(sp, db) for sp in ("train", "val", "test")])
    df = df.drop_duplicates(["set_id", "vid_id", "pid", "frame"])
    edges = np.round(np.arange(1.0, 2.75, 0.25), 2)                  # seconds before the event
    df = df[(df.t_event >= edges[0]) & (df.t_event < edges[-1])]
    df["bin"] = pd.cut(df.t_event, edges, right=False)
    out = []
    for b, g in df.groupby("bin", observed=True):
        row = {"t": b.mid, "n": len(g), "peds": g.pid.nunique()}
        for c in CUES:
            v = g[[c, "crosses"]].dropna()
            row[c] = roc_auc_score(v.crosses, v[c]) if v.crosses.nunique() == 2 and len(v) > 50 else np.nan
        out.append(row)
    res = pd.DataFrame(out)
    means = df.groupby("crosses")[list(CUES)].mean().T.rename(columns={0: "non-crossers", 1: "crossers"})
    return df, res, means


def part2():
    rows = []
    for name, cfg in (("motion", "fair_motion"), ("+ pose", "fair_motion-pose"), ("+ depth", "fair_motion-depth"),
                      ("+ depth + pose", "fair_motion-depth-pose")):
        seeds = sorted(C.RUNS_DIR.glob(f"{cfg}_s*"))
        for lo, hi in ((30, 40), (41, 50), (51, 60)):
            aucs, f1s = [], []
            for sd in seeds:
                d = pd.read_csv(sd / "test_preds.csv", dtype={"pid": str})
                d = d[(d.tte >= lo) & (d.tte <= hi)]
                yh, y = d.prob >= 0.5, d.label == 1
                tp, fp, fn = (yh & y).sum(), (yh & ~y).sum(), (~yh & y).sum()
                aucs.append(roc_auc_score(d.label, d.prob)); f1s.append(2 * tp / (2 * tp + fp + fn))
            rows.append({"inputs": name, "horizon": f"{lo / C.FPS:.1f}-{hi / C.FPS:.1f} s",
                         "auc": np.mean(aucs), "auc_sd": np.std(aucs), "f1": np.mean(f1s), "f1_sd": np.std(f1s)})
    return pd.DataFrame(rows)


def figure(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"leg motion": "#e08600", "stride": "#f2b25c", "facing camera": "#1f9e3a", "head turn": "#c2187a",
              "lean": "#7fbf8f", "looking (PIE label)": "#2a6fdb"}
    x = -res.t
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.0, 3.3), gridspec_kw={"width_ratios": [1, 1.6]})
    a1.plot(x, 1 - res["box speed"], color="#444444", lw=2.4, marker="o", ms=3)
    a1.set_title("Trajectory: crossers' boxes move slower", fontsize=9)
    a1.set_ylabel("AUC crossers vs non-crossers")
    a1.set_ylim(0.75, 0.9)
    for c, col in colors.items():
        a2.plot(x, res[c], "--" if c == "looking (PIE label)" else "-", color=col,
                lw=2.4 if c == "leg motion" else 1.5, marker="o", ms=3, label=c)
    a2.axhline(0.5, color="#999999", lw=0.8)
    a2.set_title("Body cues (> 0.5: higher for crossers)", fontsize=9)
    a2.set_ylim(0.44, 0.58)
    a2.legend(fontsize=7, ncol=2, frameon=False, loc="upper left")
    for a in (a1, a2):
        a.set_xlabel("seconds before the PIE event")
        a.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path.with_suffix(".png"), dpi=200)
    fig.savefig(path.with_suffix(".pdf"))


def main():
    df, res, means = part1()
    hz = part2()
    figure(res, C.ROOT / "figures" / "fig_pose_timeline")
    lines = ["# Body language before crossing", "",
             f"{len(df)} observed pedestrian-frames ({df.pid.nunique()} pedestrians, all splits), 1.0–2.5 s before the "
             "PIE event. Per-frame AUC of each cue for crossers vs non-crossers (0.5 = no information; < 0.5 = the cue "
             "is lower for crossers).", "",
             "| seconds before event | frames | " + " | ".join(CUES) + " |", "|---|---|" + "---|" * len(CUES)]
    for _, r in res.iterrows():
        lines.append(f"| {r.t:.2f} | {r.n} | " + " | ".join(f"{r[c]:.3f}" for c in CUES) + " |")
    lines += ["", "Cue means (1.0–2.5 s before the event):", "", "| cue | meaning | non-crossers | crossers |",
              "|---|---|---|---|"]
    for c, r in means.iterrows():
        lines.append(f"| {c} | {CUES[c]} | {r['non-crossers']:.3f} | {r['crossers']:.3f} |")
    lines += ["", "# Does pose matter more further ahead? (test set, 10 seeds, seed mean ± sd)", "",
              "| inputs | horizon | AUC | F1 |", "|---|---|---|---|"]
    for _, r in hz.iterrows():
        lines.append(f"| {r.inputs} | {r.horizon} | {r.auc:.3f} ± {r.auc_sd:.3f} | {r.f1:.3f} ± {r.f1_sd:.3f} |")
    text = "\n".join(lines) + "\n"
    out = C.ROOT / "docs" / "results" / "pose" / "pose_timeline.md"
    out.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
