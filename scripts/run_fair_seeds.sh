#!/usr/bin/env bash
# Fair comparison of motion / +pose / +depth / +depth+pose: 10 seeds each, all trained on the same machine and code
# (--opt recipe, Transformer), then compared two ways:
#   seed-averaged paired bootstrap (each seed at its own threshold; no single ensemble threshold decides) and
#   10-seed ensembles.
#   bash scripts/run_fair_seeds.sh   -> runs/fair_seeds.md, runs/fair_seeds_significance*.md
set -uo pipefail
cd "$(dirname "$0")/.."
export CW_POSE_SRC=${POSE_MODEL:-yolov8m-pose}
unset CW_POSE_FEATS CW_AUX_BEHAVIOR
LOG=runs/logs; mkdir -p "$LOG"; PL=$LOG/fair_seeds.log
say() { echo "$(date '+%F %T') $*" | tee -a "$PL"; }
SEEDS=0,1,2,3,4,5,6,7,8,9

for cfg in motion motion,pose motion,depth motion,depth,pose; do
  name=fair_${cfg//,/-}
  say "train $name (10 seeds)"
  uv run scripts/train.py --model transformer --opt --inputs "$cfg" --seeds $SEEDS --name "$name" > "$LOG/$name.log" 2>&1 \
    && uv run scripts/ensemble.py --prefix "$name" >> "$LOG/$name.log" 2>&1 || say "  FAILED: $LOG/$name.log"
  grep -E "mean \+- std|_ens\].*TEST" "$LOG/$name.log" | tee -a "$PL"
done

say "== seed-averaged bootstrap vs motion only"
uv run scripts/bootstrap_compare.py --base "fair_motion_s*" --n 2000 --out runs/fair_seeds_significance.md \
  --runs "fair_motion-pose_s*,fair_motion-depth_s*,fair_motion-depth-pose_s*" 2>&1 | tee -a "$PL"
say "== seed-averaged bootstrap vs motion + depth"
uv run scripts/bootstrap_compare.py --base "fair_motion-depth_s*" --n 2000 --out runs/fair_seeds_significance_vs_depth.md \
  --runs "fair_motion-pose_s*,fair_motion-depth-pose_s*" 2>&1 | tee -a "$PL"
say "== 10-seed ensembles vs motion only"
uv run scripts/bootstrap_compare.py --base fair_motion_ens --n 2000 --out runs/fair_seeds_significance_ens.md \
  --runs fair_motion-pose_ens,fair_motion-depth_ens,fair_motion-depth-pose_ens 2>&1 | tee -a "$PL"
uv run scripts/compare.py --runs "fair_motion_ens,fair_motion-pose_ens,fair_motion-depth_ens,fair_motion-depth-pose_ens" \
  --out runs/fair_seeds.md 2>&1 | tail -1
say "== FAIR SEEDS DONE"
