"""One table: mean ± std over seeds per configuration, seed ensembles, our PCPA and the PCPA paper.

    python scripts/summarize.py --prefixes dinov2_,abl_,opt_ --out runs/opt_results.md
"""
import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crosswatch import config as C  # noqa: E402

METRICS = ("acc", "f1", "auc", "auc_pab", "recall@fpr0.1")
PAPER = {"acc": 0.86, "f1": 0.77, "auc_pab": 0.86}      # PCPA, PAB WACV'21, PIE (auc there = our auc_pab)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefixes", default="opt_")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    groups = defaultdict(list)
    for f in sorted(C.RUNS_DIR.glob("*/metrics.json")):
        name = f.parent.name
        if name == "pcpa" or any(name.startswith(p) for p in a.prefixes.split(",")):
            groups[re.sub(r"_s\d+$", "", name)].append(json.loads(f.read_text())["overall"])

    def row(name, rs, note=""):
        cells = []
        for m in METRICS:
            v = [r[m] for r in rs]
            cells.append(f"{np.mean(v):.3f}" + (f" ± {np.std(v):.3f}" if len(v) > 1 else ""))
        return f"| {name}{note} | {len(rs)} | " + " | ".join(cells) + " |"

    lines = ["| run | n | " + " | ".join(METRICS) + " |", "|---" * (len(METRICS) + 2) + "|",
             "| PCPA paper (PAB WACV'21) | – | " + " | ".join(f"{PAPER[m]:.2f}" if m in PAPER else "–"
                                                         for m in METRICS) + " |"]
    for k in sorted(groups, key=lambda k: (k != "pcpa", k)):
        lines.append(row(k, groups[k], " (seed ensemble)" if k.endswith("_ens") else ""))
    text = ("## Mean ± std over seeds (test set; threshold tuned on val where noted in metrics.json)\n\n"
            + "\n".join(lines) + "\n\nauc_pab = AUC on thresholded predictions, the paper's convention.\n")
    print(text)
    if a.out:
        Path(a.out).write_text(text)


if __name__ == "__main__":
    main()
