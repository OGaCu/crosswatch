#!/usr/bin/env bash
# Does temporal clean-up of the keypoints help? Same 10-seed setup as run_fair_seeds.sh with CW_POSE_SMOOTH set,
# compared to the unsmoothed fair_* runs (seed-averaged paired bootstrap).
#   bash scripts/run_pose_smooth.sh   -> runs/pose_smooth_significance*.md
set -uo pipefail
cd "$(dirname "$0")/.."
export CW_POSE_SRC=${POSE_MODEL:-yolov8m-pose} CW_POSE_SMOOTH=${SMOOTH:-swap+fill+sg}
unset CW_POSE_FEATS
LOG=runs/logs; mkdir -p "$LOG"; PL=$LOG/pose_smooth.log
say() { echo "$(date '+%F %T') $*" | tee -a "$PL"; }
for cfg in motion,pose motion,depth,pose; do
  name=smooth_${cfg//,/-}
  say "train $name (10 seeds, CW_POSE_SMOOTH=$CW_POSE_SMOOTH)"
  uv run scripts/train.py --model transformer --opt --inputs "$cfg" --seeds 0,1,2,3,4,5,6,7,8,9 --name "$name" \
    > "$LOG/$name.log" 2>&1 && uv run scripts/ensemble.py --prefix "$name" >> "$LOG/$name.log" 2>&1 || say "  FAILED"
  grep -E "mean \+- std|_ens\].*TEST" "$LOG/$name.log" | tee -a "$PL"
done
say "== smoothed vs raw keypoints (seed-averaged)"
uv run scripts/bootstrap_compare.py --base "fair_motion-pose_s*" --n 2000 --out runs/pose_smooth_significance.md \
  --runs "smooth_motion-pose_s*" 2>&1 | tee -a "$PL"
uv run scripts/bootstrap_compare.py --base "fair_motion-depth-pose_s*" --n 2000 \
  --out runs/pose_smooth_significance_depth.md --runs "smooth_motion-depth-pose_s*" 2>&1 | tee -a "$PL"
say "== vs motion only / motion + depth"
uv run scripts/bootstrap_compare.py --base "fair_motion_s*" --n 2000 --out runs/pose_smooth_vs_motion.md \
  --runs "smooth_motion-pose_s*,smooth_motion-depth-pose_s*" 2>&1 | tee -a "$PL"
uv run scripts/bootstrap_compare.py --base "fair_motion-depth_s*" --n 2000 --out runs/pose_smooth_vs_depth.md \
  --runs "smooth_motion-depth-pose_s*" 2>&1 | tee -a "$PL"
say "== POSE SMOOTH DONE"
