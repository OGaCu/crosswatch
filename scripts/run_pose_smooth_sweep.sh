#!/usr/bin/env bash
# Which keypoint clean-up works best? 10 seeds of motion + depth + pose per variant, chosen on VALIDATION
# (seed-mean val AUC, then F1); only the chosen variant is then compared on test.
#   bash scripts/run_pose_smooth_sweep.sh   (after run_fair_seeds.sh and run_pose_smooth.sh)
#   -> runs/pose_smooth_sweep_val.md, runs/pose_smooth_sweep_significance*.md
set -uo pipefail
cd "$(dirname "$0")/.."
export CW_POSE_SRC=${POSE_MODEL:-yolov8m-pose}
LOG=runs/logs; mkdir -p "$LOG"; PL=$LOG/pose_smooth_sweep.log
say() { echo "$(date '+%F %T') $*" | tee -a "$PL"; }
CFG=motion,depth,pose
train() {  # name smooth feats
  say "train $1 (CW_POSE_SMOOTH=$2 CW_POSE_FEATS=${3:-all})"
  CW_POSE_SMOOTH=$2 CW_POSE_FEATS=$3 uv run scripts/train.py --model transformer --opt --inputs $CFG \
    --seeds 0,1,2,3,4,5,6,7,8,9 --name "$1" > "$LOG/$1.log" 2>&1 \
    && uv run scripts/ensemble.py --prefix "$1" >> "$LOG/$1.log" 2>&1 || say "  FAILED"
  grep -E "mean \+- std" "$LOG/$1.log" | tee -a "$PL"
}
train sweep_sg7_motion-depth-pose swap+fill+sg7 ""
train sweep_kalman_motion-depth-pose swap+kalman ""
train sweep_sg-feet_motion-depth-pose swap+fill+sg feet
RUNSET="smooth_motion-depth-pose,sweep_sg7_motion-depth-pose,sweep_kalman_motion-depth-pose,sweep_sg-feet_motion-depth-pose"
# best smoother (val AUC) also on feet only, unless it is the current one
BEST=$(uv run scripts/val_select.py --runs "smooth_motion-depth-pose,sweep_sg7_motion-depth-pose,sweep_kalman_motion-depth-pose" \
  | awk -F'|' 'NR>2 && NF>5 {split($6,a," "); print a[1], $2}' | sort -r | head -1 | awk '{print $2}')
say "best smoother on val: $BEST"
case "$BEST" in
  *sg7*) train sweep_sg7-feet_motion-depth-pose swap+fill+sg7 feet; RUNSET="$RUNSET,sweep_sg7-feet_motion-depth-pose";;
  *kalman*) train sweep_kalman-feet_motion-depth-pose swap+kalman feet; RUNSET="$RUNSET,sweep_kalman-feet_motion-depth-pose";;
esac
say "== validation (selection)"
uv run scripts/val_select.py --runs "fair_motion-depth,fair_motion-depth-pose,$RUNSET" --out runs/pose_smooth_sweep_val.md | tee -a "$PL"
say "== SWEEP TRAINING DONE"
