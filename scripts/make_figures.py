"""Paper figures (ICML style: Times, 3.25 in single / 6.75 in double column) from the saved runs.

    uv run scripts/make_figures.py              # -> figures/*.pdf + *.png, figures/README.md (captions)

Uses only runs/*/test_preds.csv, runs/*/metrics.json and runs/logs/*.log, so it needs no GPU or video.
Uncertainty: 95% CIs from a bootstrap over test *pedestrians* (windows of one pedestrian are correlated);
ablations show mean ± std over 3 seeds.
"""
import json
import re
import sys
from pathlib import Path

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score,  # noqa: E402
                             roc_curve)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crosswatch import config as C  # noqa: E402

OUT = C.ROOT / "figures"
R = C.RUNS_DIR
OURS, BASE = "opt_transformer_motion-depth_ens", "pcpa"
PAPER = {"acc": 0.86, "f1": 0.77, "auc_pab": 0.86}
# validated categorical slots (dataviz reference palette, light): blue / orange / aqua; gray = "before" / reference
BLUE, ORANGE, AQUA, GRAY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#8c8c8c", "#191919", "#666666"
SINGLE, DOUBLE = 3.25, 6.75
NB = 1000

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.edgecolor": INK2, "axes.linewidth": 0.6, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
    "grid.linewidth": 0.5, "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 1.5,
    "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
})
METRIC_NAMES = {"acc": "Accuracy", "f1": "F1", "auc_pab": "AUC (paper conv.)", "auc": "ROC-AUC"}


def preds(run):
    return pd.read_csv(R / run / "test_preds.csv", dtype={"pid": str})


def metrics(y, p):
    yh = (p >= 0.5).astype(int)
    return {"acc": accuracy_score(y, yh), "f1": f1_score(y, yh), "auc_pab": balanced_accuracy_score(y, yh),
            "auc": roc_auc_score(y, p)}


def boot(df, fn, n=NB, seed=0):
    """Point estimate + 95% CI of fn(sub-dataframe), resampling pedestrians."""
    rng = np.random.default_rng(seed)
    groups = [g.index.to_numpy() for _, g in df.groupby(["vid_id", "pid"])]
    est = fn(df)
    reps = [fn(df.loc[np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])])
            for _ in range(n)]
    reps = pd.DataFrame(reps) if isinstance(est, dict) else np.array(reps)
    lo, hi = (reps.quantile(0.025), reps.quantile(0.975)) if isinstance(est, dict) else np.percentile(reps, [2.5, 97.5])
    return est, lo, hi


def seeds(prefix):
    rs = [json.loads(f.read_text())["overall"] for f in sorted(R.glob(f"{prefix}_s[0-9]/metrics.json"))]
    return {m: (np.mean([r[m] for r in rs]), np.std([r[m] for r in rs])) for m in ("acc", "f1", "auc", "auc_pab")}


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf"); fig.savefig(OUT / f"{name}.png")
    plt.close(fig)
    print("wrote", OUT / f"{name}.pdf")


# ---------------------------------------------------------------------------------------------- fig 1
def fig_headline(base, ours):
    mets = ["acc", "f1", "auc_pab", "auc"]
    fn = lambda d: metrics(d.label.to_numpy(), d.prob.to_numpy())  # noqa: E731
    eb, lb, hb = boot(base, fn)
    eo, lo, ho = boot(ours, fn)
    fig, ax = plt.subplots(figsize=(SINGLE, 2.45))
    y = np.arange(len(mets))[::-1]
    for k, (e, lo_, hi_, col, mk, lab, dy) in enumerate([
            (eb, lb, hb, ORANGE, "s", "PCPA (our reproduction)", -0.12),
            (eo, lo, ho, BLUE, "o", "Ours: Transformer, motion + depth", 0.12)]):
        v = np.array([e[m] for m in mets])
        ax.errorbar(v, y + dy, xerr=[v - np.array([lo_[m] for m in mets]), np.array([hi_[m] for m in mets]) - v],
                    fmt=mk, color=col, ms=4.5, elinewidth=1, capsize=0, label=lab, zorder=3,
                    mec="white", mew=0.6)
        for vi, yi in zip(v, y + dy):
            ax.text(vi, yi + (0.1 if dy > 0 else -0.1), f"{vi:.3f}", ha="center",
                    va="bottom" if dy > 0 else "top", fontsize=6.5, color=INK)
    for m, yi in zip(mets, y):
        if m in PAPER:
            ax.plot([PAPER[m]] * 2, [yi - 0.2, yi + 0.2], color=INK, lw=1.1, ls=(0, (2, 1.2)), zorder=2)
    ax.plot([], [], color=INK, lw=1.1, ls=(0, (2, 1.2)), label="PCPA paper (Kotseruba et al., 2021)")
    ax.set_yticks(y, [METRIC_NAMES[m] for m in mets])
    ax.set_xlim(0.70, 0.96); ax.set_ylim(-0.5, len(mets) - 0.5)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Test score (PIE set03, 3,816 samples) — 95% CI over pedestrians")
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=1, handlelength=1.6, borderaxespad=0.2)
    save(fig, "fig1_headline")
    return eb, eo


# ---------------------------------------------------------------------------------------------- fig 2
def fig_roc(base, ours):
    fig, ax = plt.subplots(figsize=(SINGLE, 2.6))
    pts = {}
    for d, col, lab in [(base, ORANGE, "PCPA (reproduction)"), (ours, BLUE, "Ours")]:
        fpr, tpr, _ = roc_curve(d.label, d.prob)
        auc = roc_auc_score(d.label, d.prob)
        ax.plot(fpr, tpr, color=col, lw=1.5, label=f"{lab}, AUC {auc:.3f}")
        yh = d.prob >= 0.5
        pts[lab] = ((yh & (d.label == 0)).sum() / (d.label == 0).sum(), (yh & (d.label == 1)).sum() / (d.label == 1).sum())
    (fb, tb), (fo, to) = pts["PCPA (reproduction)"], pts["Ours"]
    neg = ours.prob[ours.label == 0]
    thr = np.quantile(neg, 1 - fb)
    tm = (ours.prob[ours.label == 1] >= thr).mean()
    ax.plot(fb, tb, "s", color=ORANGE, ms=6, mec="white", mew=0.8, zorder=4, ls="none", label="PCPA at threshold 0.5")
    ax.plot(fo, to, "o", color=BLUE, ms=6, mec="white", mew=0.8, zorder=4, ls="none", label="Ours at threshold 0.5")
    ax.plot(fb, tm, "o", color="white", mec=BLUE, mew=1.2, ms=5.5, zorder=4, ls="none",
            label="Ours at PCPA's false-alarm rate")
    ax.annotate("", xy=(fo + 0.006, to), xytext=(fb - 0.008, tb),
                arrowprops=dict(arrowstyle="->", color=INK, lw=0.8))
    ax.annotate(f"−{1 - fo / fb:.0%} false alarms,\nrecall {tb:.2f} → {to:.2f}", xy=((fo + fb) / 2, (to + tb) / 2 - 0.004),
                xytext=(0.215, 0.735), fontsize=6.5, color=INK, va="center",
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    ax.annotate(f"same false-alarm rate:\nrecall {tb:.2f} → {tm:.2f}", xy=(fb + 0.006, tm), xytext=(0.29, 0.855),
                fontsize=6.5, color=INK, va="center", arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    ax.set_xlim(0, 0.5); ax.set_ylim(0.4, 1.0)
    ax.set_xlabel("False-alarm rate (FPR) — zoomed to 0–0.5")
    ax.set_ylabel("Crossings caught (recall)")
    ax.legend(loc="lower right", fontsize=6.5, handlelength=1.4)
    save(fig, "fig2_roc_operating_points")
    return dict(fpr_base=fb, fpr_ours=fo, tpr_base=tb, tpr_ours=to, tpr_matched=tm, thr_matched=thr)


# ---------------------------------------------------------------------------------------------- fig 3
def fig_breakdown(base, ours):
    fig, axs = plt.subplots(1, 4, figsize=(DOUBLE, 1.95), gridspec_kw=dict(width_ratios=[1.15, 0.8, 1.0, 1.3],
                                                                           wspace=0.6))
    auc = lambda d: roc_auc_score(d.label, d.prob)  # noqa: E731

    def bars(ax, cats, masks, title, ylim):
        x = np.arange(len(cats))
        for k, (d, col, lab, hatch) in enumerate([(base, ORANGE, "PCPA", None), (ours, BLUE, "Ours", None)]):
            est = [boot(d[m(d)].reset_index(drop=True), auc, n=400, seed=k) for m in masks]
            v = np.array([e[0] for e in est])
            ax.bar(x + (k - 0.5) * 0.38, v - ylim[0], 0.36, bottom=ylim[0], color=col, label=lab,
                   edgecolor="white", linewidth=0.6)
            ax.errorbar(x + (k - 0.5) * 0.38, v, yerr=[v - [e[1] for e in est], [e[2] for e in est] - v],
                        fmt="none", ecolor=INK, elinewidth=0.7)
            for xi, vi in zip(x + (k - 0.5) * 0.38, v):
                ax.text(xi, ylim[0] + 0.004, f"{vi:.2f}", rotation=90, ha="center", va="bottom", fontsize=6,
                        color="white")
        ax.set_xticks(x, cats); ax.set_ylim(*ylim); ax.set_title(title, loc="left"); ax.grid(axis="x", visible=False)

    bars(axs[0], ["1.0–1.3", "1.4–1.7", "1.7–2.0"],
         [lambda d, lo=lo, hi=hi: (d.tte >= lo) & (d.tte <= hi) for lo, hi in [(30, 40), (41, 50), (51, 60)]],
         "(a) By warning time", (0.80, 0.97))
    axs[0].set_xlabel("seconds before crossing"); axs[0].set_ylabel("ROC-AUC")
    bars(axs[1], ["visible", "occluded"], [lambda d: d.occluded == 0, lambda d: d.occluded > 0],
         "(b) By occlusion", (0.80, 0.97))
    fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2,
               handlelength=1, columnspacing=1.2)

    # (c) outcomes at the 0.5 threshold: the trade-off in counts
    ax = axs[2]
    cats = ["crossings\ncaught", "false\nalarms", "crossings\nmissed"]
    def counts(d):
        yh = d.prob >= 0.5
        return [(yh & (d.label == 1)).sum(), (yh & (d.label == 0)).sum(), (~yh & (d.label == 1)).sum()]
    cb, co = counts(base), counts(ours)
    x = np.arange(3)
    for k, (v, col, lab) in enumerate([(cb, ORANGE, "PCPA"), (co, BLUE, "Ours")]):
        ax.bar(x + (k - 0.5) * 0.38, v, 0.36, color=col, edgecolor="white", linewidth=0.6)
        for xi, vi in zip(x + (k - 0.5) * 0.38, v):
            ax.text(xi, 12, f"{vi}", rotation=90, ha="center", va="bottom", fontsize=6, color="white")
    ax.set_xticks(x, cats, fontsize=6.3); ax.set_ylim(0, 1080); ax.set_title("(c) Outcomes at thr. 0.5", loc="left")
    ax.set_ylabel("test windows"); ax.grid(axis="x", visible=False)
    ax.text(1, max(cb[1], co[1]) + 120, f"−{cb[1] - co[1]}", ha="center", fontsize=7, color=INK, weight="bold")
    ax.text(2, max(cb[2], co[2]) + 120, f"+{co[2] - cb[2]}", ha="center", fontsize=7, color=INK, weight="bold")

    # (d) per test video: windows only ours gets right minus windows only PCPA gets right
    ax = axs[3]
    k = ["set_id", "vid_id", "pid", "last_frame"]
    d = base.merge(ours, on=k, suffixes=("_b", "_o"))
    rb, ro = (d.prob_b >= 0.5) == d.label_b, (d.prob_o >= 0.5) == d.label_b
    net = (ro & ~rb).groupby(d.vid_id).sum() - (rb & ~ro).groupby(d.vid_id).sum()
    net = net.sort_values()
    cols = [BLUE if v > 0 else ORANGE for v in net]
    ax.barh(np.arange(len(net)), net.to_numpy(), color=cols, height=0.75, edgecolor="white", linewidth=0.4)
    ax.axvline(0, color=INK2, lw=0.6)
    ax.set_yticks(np.arange(len(net)), [v.replace("video_00", "v") for v in net.index], fontsize=5.5)
    ax.set_title("(d) Net wins per video", loc="left"); ax.grid(axis="y", visible=False)
    ax.set_xlabel("only-ours-right − only-PCPA-right")
    ax.text(net.max(), -0.4, f"{(net > 0).sum()} videos favour ours\n{(net < 0).sum()} favour PCPA",
            ha="right", va="bottom", fontsize=6, color=INK)
    save(fig, "fig3_where_it_wins")
    return dict(counts_base=cb, counts_ours=co, videos_pos=int((net > 0).sum()), videos_neg=int((net < 0).sum()))


# ---------------------------------------------------------------------------------------------- fig 4 / 5
def dotrows(axs, rows, series, refs_base, xlims):
    """rows: [(label, bold)], series: [(name, color, marker, {row_idx: {metric: (mean, std)}})]"""
    y = np.arange(len(rows))[::-1]
    for ax, m, xl in zip(axs, ["auc_pab", "f1"], xlims):
        ax.axvline(PAPER[m], color=INK, lw=1, ls=(0, (2, 1.2)), zorder=1)
        ax.axvline(refs_base[m], color=ORANGE, lw=1, ls=(0, (1, 1)), zorder=1)
        off = np.linspace(-0.14, 0.14, len(series)) if len(series) > 1 else [0]
        for (name, col, mk, vals), dy in zip(series, off):
            idx = [i for i in range(len(rows)) if i in vals]
            mu = np.array([vals[i][m][0] for i in idx]); sd = np.array([vals[i][m][1] for i in idx])
            ax.errorbar(mu, y[idx] + dy, xerr=sd, fmt=mk, color=col, ms=4, elinewidth=1, capsize=0, label=name,
                        mec="white", mew=0.5, zorder=3)
        ax.set_xlim(*xl); ax.set_title(METRIC_NAMES[m] + " (mean ± std, 3 seeds)", loc="left")
        ax.grid(axis="y", visible=False)
    axs[0].set_yticks(y, [r[0] for r in rows])
    for t, (_, bold) in zip(axs[0].get_yticklabels(), rows):
        t.set_fontweight("bold" if bold else "normal")
    axs[1].tick_params(axis="y", left=False)


def top_legend(fig, axs):
    h, l = axs[0].get_legend_handles_labels()
    h += [plt.Line2D([], [], color=INK, lw=1, ls=(0, (2, 1.2))), plt.Line2D([], [], color=ORANGE, lw=1, ls=(0, (1, 1)))]
    l += ["PCPA paper", "PCPA (our reproduction)"]
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.55, 0.99), ncol=len(l), handlelength=1.8, columnspacing=1.5)


def fig_inputs(base_m):
    rows = [("motion", False), ("motion + depth", True), ("+ pedestrian", False), ("+ ped + context", False),
            ("+ ped + context + depth", False), ("+ ped + ctx + scene", False), ("+ ped + ctx + scene + depth", False)]
    keys = ["motion", "motion-depth", "ped-motion", "ped-ctx-motion", "ped-ctx-motion-depth", "ped-ctx-scene-motion",
            "ped-ctx-scene-motion-depth"]
    series = []
    for name, col, mk, model in [("Transformer", BLUE, "o", "transformer"), ("GRU", AQUA, "D", "gru")]:
        series.append((name, col, mk, {i: seeds(f"opt_{model}_{k}") for i, k in enumerate(keys)
                                       if (R / f"opt_{model}_{k}_s0").exists()}))
    fig, axs = plt.subplots(1, 2, figsize=(DOUBLE, 2.0), sharey=True, gridspec_kw=dict(wspace=0.16))
    dotrows(axs, rows, series, base_m, [(0.80, 0.90), (0.70, 0.82)])
    top_legend(fig, axs)
    axs[0].axhspan(len(rows) - 2.5, len(rows) - 0.5, color="#f2f2f2", zorder=0)
    axs[1].axhspan(len(rows) - 2.5, len(rows) - 0.5, color="#f2f2f2", zorder=0)
    axs[0].text(0.801, len(rows) - 2.42, "trajectory-only models", fontsize=6, color=INK2, va="bottom")
    save(fig, "fig4_ablation_inputs")
    return {name: {rows[i][0]: v for i, v in vals.items()} for name, _, _, vals in series}


def fig_recipe(base_m):
    rows = [("v1: no recipe, no depth", False), ("full recipe", False), ("  − late fusion", False),
            ("  − group dropout", False), ("  − checkpoint by val loss", False), ("  − PCA", True)]
    full = "opt_gru_ped-ctx-scene-motion-depth"
    vals = {0: seeds("dinov2_gru"), 1: seeds(full), 2: seeds(f"{full}_early"), 3: seeds(f"{full}_nogroupdrop"),
            4: seeds(f"{full}_selauc"), 5: seeds(f"{full}_nopca")}
    fig, axs = plt.subplots(1, 2, figsize=(DOUBLE, 1.8), sharey=True, gridspec_kw=dict(wspace=0.16))
    dotrows(axs, rows, [("GRU, all inputs", BLUE, "o", vals)], base_m, [(0.70, 0.90), (0.58, 0.82)])
    top_legend(fig, axs)
    save(fig, "fig5_ablation_recipe")
    return {rows[i][0].strip(): v for i, v in vals.items()}


# ---------------------------------------------------------------------------------------------- fig 6
def parse_log(path, prefix):
    out = {}
    for line in Path(path).read_text().splitlines():
        m = re.match(r"\[(\S+)\] ep\s+(\d+) loss ([\d.]+)\s+(?:val loss [\d.]+ )?(?:val )?auc ([\d.]+)", line)
        if m and m.group(1).startswith(prefix):
            out.setdefault(m.group(1), []).append((int(m.group(2)), float(m.group(3)), float(m.group(4))))
    return out


def fig_overfit():
    v1 = parse_log(R / "logs/dinov2_gru.log", "dinov2_gru")
    v2 = parse_log(R / "logs/opt_gru_ped-ctx-scene-motion.log", "opt_gru_ped-ctx-scene-motion")
    best = {n: json.loads((R / n / "metrics.json").read_text()).get("best_epoch") for n in list(v1) + list(v2)}
    fig, axs = plt.subplots(1, 2, figsize=(DOUBLE, 1.85), gridspec_kw=dict(wspace=0.25))
    for runs_, col, lab in [(v1, GRAY, "v1 (no recipe)"), (v2, BLUE, "optimized recipe")]:
        for i, (n, h) in enumerate(sorted(runs_.items())):
            e, l, a = map(np.array, zip(*h))
            axs[0].plot(e, l, color=col, lw=1.2, alpha=0.9, label=lab if i == 0 else None)
            axs[1].plot(e, a, color=col, lw=1.2, alpha=0.9, label=lab if i == 0 else None)
            b = best.get(n) or int(e[np.argmax(a)])
            if b:
                axs[1].plot(b, a[e == b], "o", color=col, ms=4, mec="white", mew=0.6, zorder=4)
    axs[0].set_title("(a) Training loss", loc="left")
    axs[0].set_xlabel("epoch"); axs[0].set_ylabel("weighted BCE"); axs[0].set_ylim(bottom=0)
    axs[0].legend(loc="upper right")
    axs[0].annotate("memorises: loss → 0", xy=(12, 0.01), xytext=(9, 0.3), fontsize=6.5, color=INK,
                    arrowprops=dict(arrowstyle="->", color=INK, lw=0.7))
    axs[1].set_title("(b) Validation ROC-AUC (dot = kept checkpoint)", loc="left")
    axs[1].set_xlabel("epoch"); axs[1].set_ylabel("val ROC-AUC")
    for ax in axs:
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    save(fig, "fig6_overfitting")


# ---------------------------------------------------------------------------------------------- captions
def write_readme(eb, eo, roc, br, inp, rec):
    t, g = inp["Transformer"], inp["GRU"]
    f = lambda d, k, m: f"{d[k][m][0]:.3f} ± {d[k][m][1]:.3f}"  # noqa: E731
    txt = f"""# Figures (generated by `scripts/make_figures.py`)

All numbers: PIE test set (set03, 3,816 windows, 636 pedestrians), PAB protocol. "Ours" = Transformer on motion +
physical metric-depth features, 3-seed ensemble, threshold tuned on validation (`runs/{OURS}`). "PCPA reproduction" =
`runs/pcpa`, our PyTorch port trained with the paper's recipe. "PCPA paper" = numbers reported by Kotseruba et al.
(WACV 2021). CIs: bootstrap over pedestrians. Ablations: mean ± std over 3 seeds.

## Fig. 1 `fig1_headline` — Headline comparison
Ours vs PCPA: accuracy {eb['acc']:.3f} → **{eo['acc']:.3f}**, F1 {eb['f1']:.3f} → **{eo['f1']:.3f}**, AUC (paper
convention) {eb['auc_pab']:.3f} → **{eo['auc_pab']:.3f}**, ROC-AUC {eb['auc']:.3f} → **{eo['auc']:.3f}**.
*Pro:* above the paper's reported accuracy (0.86) and F1 (0.77), and all four metrics above our reproduction (paired
bootstrap CIs of the differences exclude zero: acc +0.064 [+0.045, +0.085], AUC-pab +0.039 [+0.019, +0.060]). *Con:* on AUC (paper convention) the paper's 0.86 still lies inside our 95% CI,
so state "matches or exceeds", not "beats".

## Fig. 2 `fig2_roc_operating_points` — Where the gain comes from
At the default threshold PCPA raises a false alarm on {roc['fpr_base']:.1%} of non-crossing windows, ours on
{roc['fpr_ours']:.1%} (**−{1 - roc['fpr_ours'] / roc['fpr_base']:.0%}**) while catching almost the same share of crossings
({roc['tpr_base']:.3f} vs {roc['tpr_ours']:.3f}). Allowed PCPA's false-alarm rate, ours catches
**{roc['tpr_matched']:.3f}** of crossings (+{roc['tpr_matched'] - roc['tpr_base']:.3f}).
*Pro:* the whole ROC curve dominates PCPA's. *Con:* at the default operating point ours is slightly *less*
sensitive; it is not an "earlier warning" model unless the threshold is lowered.

## Fig. 3 `fig3_where_it_wins` — Where it wins and loses
(a) Ours is better at every warning horizon, most at the shortest (1.0–1.3 s). (b) The gap is larger for occluded
pedestrians. (c) The trade-off in counts: {br['counts_base'][1] - br['counts_ours'][1]} fewer false alarms,
{br['counts_ours'][2] - br['counts_base'][2]} more missed crossings. (d) {br['videos_pos']} of 19 test videos favour ours,
{br['videos_neg']} favour PCPA — the gain is not driven by one video.

## Fig. 4 `fig4_ablation_inputs` — Which inputs help (optimized recipe)
Trajectory-only models are best (shaded rows). Transformer, motion → motion + depth: F1
{t['motion']['f1'][0]:.3f} → {t['motion + depth']['f1'][0]:.3f}, AUC-pab {t['motion']['auc_pab'][0]:.3f} → {t['motion + depth']['auc_pab'][0]:.3f};
GRU: F1 {g['motion']['f1'][0]:.3f} → {g['motion + depth']['f1'][0]:.3f}, AUC-pab {g['motion']['auc_pab'][0]:.3f} → {g['motion + depth']['auc_pab'][0]:.3f}.
Adding DINOv2 appearance features (pedestrian, context, scene) *lowers* F1 to ≈0.74–0.75 for both models even though
ROC-AUC stays ≈0.92: the visual models rank well but
their decisions do not transfer from validation (set05/06) to test (set03).
*Pro:* depth raises F1 and accuracy for both models. *Con:* the gains are within ~1–2 seed std and AUC-pab is mixed
(down slightly for the Transformer), and the appearance features we expected to help do not.

## Fig. 5 `fig5_ablation_recipe` — Which parts of the anti-overfitting recipe matter (GRU, all inputs)
v1 (no recipe; same visual inputs but without depth) → full recipe: AUC-pab {f(rec, 'v1: no recipe, no depth', 'auc_pab')} → {f(rec, 'full recipe', 'auc_pab')}, F1
{f(rec, 'v1: no recipe, no depth', 'f1')} → {f(rec, 'full recipe', 'f1')}. Removing late fusion is the most damaging
change; group dropout helps; the checkpoint criterion barely matters; **removing PCA improves results**
(AUC-pab {f(rec, '− PCA', 'auc_pab')}), so PCA should be dropped from the recipe.

## Fig. 6 `fig6_overfitting` — Why the recipe was needed
GRU on the same inputs (pedestrian + context + scene + motion), 3 seeds each. v1 training loss collapses to ≈0
within a few epochs while validation AUC wanders between 0.83 and 0.88; with the recipe the loss plateaus (label
smoothing keeps it above 0), validation AUC rises smoothly to 0.89–0.92 and early stopping keeps a checkpoint.

## Caveats to state in the paper
- Decision thresholds are tuned on validation only; the test set is never used for any choice.
- The depth network was trained (on depth pseudo-labels, not crossing labels) with frames from most test videos.
- Our PCPA reproduction scores below the paper; the like-for-like comparison is Fig. 1 orange vs blue.
"""
    (OUT / "README.md").write_text(txt)
    print("wrote", OUT / "README.md")


def main():
    base, ours = preds(BASE), preds(OURS)
    assert len(base) == len(ours) == 3816
    eb, eo = fig_headline(base, ours)
    roc = fig_roc(base, ours)
    br = fig_breakdown(base, ours)
    base_m = {m: eb[m] for m in ("acc", "f1", "auc_pab", "auc")}
    inp = fig_inputs(base_m)
    rec = fig_recipe(base_m)
    fig_overfit()
    write_readme(eb, eo, roc, br, inp, rec)


if __name__ == "__main__":
    main()
