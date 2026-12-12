#!/usr/bin/env bash
# Pose-only models + stacking with the existing motion+depth model (which is not retrained or changed).
#   1) pose-only Transformer and pose-only ST-GCN (3 seeds + ensemble each)
#   2) stack each with opt_transformer_motion-depth_ens (logistic regression on logits, fit on val)
#   3) controls: the motion+depth model stacked alone (recalibration only) and with a pose-free model
#      (opt_gru_motion-depth_ens), so a gain from "any second model" is not credited to pose
#   4) pedestrian-level paired bootstrap vs opt_transformer_motion-depth_ens
#   bash scripts/run_pose_stack.sh   -> runs/pose_stack.md, runs/pose_stack_significance.md
set -uo pipefail
cd "$(dirname "$0")/.."
export CW_POSE_SRC=${POSE_MODEL:-yolov8m-pose}
unset CW_POSE_FEATS
LOG=runs/logs; mkdir -p "$LOG"; PL=$LOG/pose_stack.log
say() { echo "$(date '+%F %T') $*" | tee -a "$PL"; }
BASE=opt_transformer_motion-depth_ens

train() {   # name model
  say "train $1 ($2, pose only)"
  uv run scripts/train.py --model "$2" --inputs pose --opt --fusion early --group-drop 0 --seeds 0,1,2 --name "$1" \
    > "$LOG/$1.log" 2>&1 && uv run scripts/ensemble.py --prefix "$1" >> "$LOG/$1.log" 2>&1 || say "  FAILED: $LOG/$1.log"
  grep -E "mean \+- std|TEST" "$LOG/$1.log" | tail -2 | tee -a "$PL"
}
stack() {   # name runs
  uv run scripts/stack.py --name "$1" --runs "$2" 2>&1 | tee -a "$PL"
}

say "== pose-only models"
train pose_only_tf    transformer
train pose_only_stgcn stgcn

say "== stacking with $BASE"
stack stack_md                  $BASE
stack stack_md+mdgru            $BASE,opt_gru_motion-depth_ens
stack stack_md+posetf           $BASE,pose_only_tf_ens
stack stack_md+stgcn            $BASE,pose_only_stgcn_ens
stack stack_md+stgcn+posetf     $BASE,pose_only_stgcn_ens,pose_only_tf_ens
stack stack_md+mdgru+stgcn      $BASE,opt_gru_motion-depth_ens,pose_only_stgcn_ens

uv run scripts/compare.py --runs "$BASE,pose_only_tf_ens,pose_only_stgcn_ens,stack_md,stack_md+mdgru,stack_md+posetf,stack_md+stgcn,stack_md+stgcn+posetf,stack_md+mdgru+stgcn" \
  --out runs/pose_stack.md 2>&1 | tail -1 | tee -a "$PL"
uv run scripts/bootstrap_compare.py --base $BASE --n 2000 --out runs/pose_stack_significance.md \
  --runs stack_md,stack_md+mdgru,stack_md+posetf,stack_md+stgcn,stack_md+stgcn+posetf,stack_md+mdgru+stgcn 2>&1 | tee -a "$PL"
uv run scripts/bootstrap_compare.py --base stack_md+mdgru --n 2000 --out runs/pose_stack_significance_vs_control.md \
  --runs stack_md+mdgru+stgcn 2>&1 | tail -3 | tee -a "$PL"
say "== POSE STACK DONE"
