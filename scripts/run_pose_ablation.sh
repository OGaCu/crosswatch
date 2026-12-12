#!/usr/bin/env bash
# Pose ablations on the cached YOLOv8 keypoints (run scripts/run_pose_full.sh first).
#   1) fewer features: intent terms only (5 dims), intent + joint velocities (31), late and early fusion
#   2) body parts: feet / torso / arms / head only (late fusion)
# Each: fusion Transformer, --opt recipe, motion + depth + pose, 3 seeds + ensemble.
#   bash scripts/run_pose_ablation.sh      -> runs/pose_ablation.md, logs in runs/logs/
set -uo pipefail
cd "$(dirname "$0")/.."
export CW_POSE_SRC=${POSE_MODEL:-yolov8m-pose}
LOG=runs/logs; mkdir -p "$LOG"; PL=$LOG/pose_ablation.log
say() { echo "$(date '+%F %T') $*" | tee -a "$PL"; }

run() {   # name feats [extra train.py args]
  local name=$1 feats=$2; shift 2
  say "train $name (CW_POSE_FEATS=$feats $*)"
  CW_POSE_FEATS=$feats uv run scripts/train.py --model transformer --opt --inputs motion,depth,pose --seeds 0,1,2 \
    --name "$name" "$@" > "$LOG/$name.log" 2>&1 && uv run scripts/ensemble.py --prefix "$name" >> "$LOG/$name.log" 2>&1 \
    || say "  FAILED: see $LOG/$name.log"
  grep -E "features '|mean \+- std" "$LOG/$name.log" | head -2 | tee -a "$PL"
}
say "== pose ablations ($CW_POSE_SRC)"
run pose_abl_intent              intent
run pose_abl_intent_early        intent              --fusion early
run pose_abl_intent-vel          intent+vel
run pose_abl_intent-vel_early    intent+vel          --fusion early
run pose_abl_feet                feet
run pose_abl_torso               torso
run pose_abl_arms                arms
run pose_abl_head                head

uv run scripts/compare.py --runs "$(ls -d runs/opt_transformer_motion-depth_ens runs/pose_tf_motion-depth_ens \
  runs/pose_tf_motion-depth_early_ens runs/pose_tf_motion-depth-pose_ens runs/pose_tf_motion-depth-pose_early_ens \
  runs/pose_abl_*_ens 2>/dev/null | xargs -n1 basename | paste -sd, -)" --out runs/pose_ablation.md 2>&1 | tail -1 | tee -a "$PL"
say "== POSE ABLATION DONE: runs/pose_ablation.md"
