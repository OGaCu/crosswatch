#!/usr/bin/env bash
# Input ablations + metric-depth input, GRU and Transformer, 3 seeds each. Run on the VM inside tmux,
# after scripts/run_all.sh (needs the DINOv2 cache):
#
#   bash scripts/run_ablations.sh
#
# Run names: abl_<model>_<inputs>_s<seed>. Results: runs/ablations.md. Logs: runs/logs/abl_*.log.
# Writes runs/ABL_DONE at the end, so `DONE_FILE=ABL_DONE bash scripts/fetch_and_stop.sh` can wait for it.
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs/logs
rm -f runs/ABL_DONE
LOG=runs/logs

# metric depth per pedestrian (HF DJPAUL25/pie-pedestrian-depth, ~100 MB); skipped if already cached
if [[ ! -f data/cache/depth_test.npz ]]; then
  uv run python -m crosswatch.depth 2>&1 | tee "$LOG/abl_depth_cache.log" || exit 1
fi

INPUTS=(
  motion                       # box trajectory + ego speed only
  ped,motion                   # + pedestrian appearance
  ped,ctx,motion               # + local context
  ped,ctx,scene                # everything visual, no motion
  ped,ctx,scene,motion         # = full model (same as dinov2_gru / dinov2_tf)
  ped,ctx,scene,motion,depth   # full + metric depth
  motion,depth                 # motion + depth
  depth                        # depth alone
)

runs_for() {   # runs_for <model>: train every input set, sequentially
  local model=$1
  for inp in "${INPUTS[@]}"; do
    local name="abl_${model}_${inp//,/-}"
    if [[ -f "runs/${name}_s2/test_preds.csv" ]]; then echo "skip $name (done)"; continue; fi
    echo "=== $(date '+%F %T') $name" | tee -a "$LOG/pipeline.log"
    uv run scripts/train.py --model "$model" --inputs "$inp" --name "$name" --seeds 0,1,2 \
      > "$LOG/$name.log" 2>&1 || echo "=== $name FAILED" | tee -a "$LOG/pipeline.log"
    grep "mean +- std" "$LOG/$name.log" | sed "s/^/$name /"
  done
}

runs_for gru &
runs_for transformer &
wait

uv run scripts/compare.py --runs "$(ls -d runs/abl_*_s[0-9] | xargs -n1 basename | paste -sd, -)" \
  --out runs/ablations.md > "$LOG/abl_compare.log" 2>&1
uv run python - <<'EOF' | tee -a runs/ablations.md
# mean +- std over the 3 seeds, one row per (model, inputs)
import json, glob, re, collections, numpy as np
rows = collections.defaultdict(list)
for f in sorted(glob.glob("runs/abl_*_s[0-9]/metrics.json")):
    rows[re.sub(r"_s\d+$", "", f.split("/")[1])].append(json.load(open(f))["overall"])
print("\n## Mean ± std over seeds\n\n| run | acc | f1 | auc | auc_pab |\n|---|---|---|---|---|")
for k, rs in rows.items():
    print(f"| {k} | " + " | ".join(f"{np.mean([r[m] for r in rs]):.3f} ± {np.std([r[m] for r in rs]):.3f}"
                                    for m in ("acc", "f1", "auc", "auc_pab")) + " |")
EOF
date > runs/ABL_DONE
