"""Summarise context-feature runs: validation (used for keep/drop decisions) and test, seed mean +- std and ensemble.

    python scripts/context_summary.py ctx_base ctx_traffic ...      # run-name prefixes (runs/<prefix>_s*)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crosswatch import config as C  # noqa: E402
from crosswatch import metrics as M  # noqa: E402

KEYS = ("acc", "f1", "auc", "auc_pab")


def main():
    rows = []
    for prefix in sys.argv[1:]:
        seeds = sorted(C.RUNS_DIR.glob(f"{prefix}_s[0-9]*"))
        r = {"run": prefix, "seeds": len(seeds)}
        for split in ("val", "test"):
            sc = [M.scores(d.label, d.prob) for d in (pd.read_csv(p / f"{split}_preds.csv") for p in seeds)]
            for k in KEYS:
                v = [s[k] for s in sc]
                r[f"{split}_{k}"] = f"{np.mean(v):.3f} ± {np.std(v):.3f}"
        ens = C.RUNS_DIR / f"{prefix}_ens" / "test_preds.csv"
        if ens.exists():
            e = M.scores(*(lambda d: (d.label, d.prob))(pd.read_csv(ens)))
            r["ens_test"] = " / ".join(f"{e[k]:.3f}" for k in KEYS)
        rows.append(r)
    df = pd.DataFrame(rows)
    cols = ["run", "seeds"] + [f"val_{k}" for k in ("f1", "auc")] + [f"test_{k}" for k in KEYS] + ["ens_test"]
    print(df[[c for c in cols if c in df]].to_markdown(index=False))
    print("\nens_test = 5-seed ensemble on test: acc / F1 / AUC / auc_pab")


if __name__ == "__main__":
    main()
