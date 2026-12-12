#!/usr/bin/env bash
# Distil the pose-aware stack (motion+depth Transformer ensemble + pose-only ST-GCN ensemble) into a motion+depth
# student that needs no pose estimator at inference. Control: the same distillation from the pose-free teacher
# (stack_md), so a gain from distillation itself is not credited to pose.
# Needs: runs/stack_md+stgcn and runs/stack_md (scripts/run_pose_stack.sh) and the cached YOLOv8 poses.
#   bash scripts/run_pose_distill.sh   -> runs/pose_distill.md, runs/pose_distill_significance*.md
set -uo pipefail
cd "$(dirname "$0")/.."
export CW_POSE_SRC=${POSE_MODEL:-yolov8m-pose}
unset CW_POSE_FEATS
LOG=runs/logs; mkdir -p "$LOG"; PL=$LOG/pose_distill.log
say() { echo "$(date '+%F %T') $*" | tee -a "$PL"; }
BASE=opt_transformer_motion-depth_ens

for t in stack_md+stgcn stack_md; do
  [ -f "runs/$t/train_soft.csv" ] || uv run scripts/teacher_soft_labels.py --teacher "$t" 2>&1 | grep -E "replay|wrote" | tee -a "$PL"
done

student() {   # name teacher alpha
  say "student $1 (teacher $2, alpha $3)"
  uv run scripts/train.py --model transformer --opt --inputs motion,depth --seeds 0,1,2 --name "$1" \
    --teacher "$2" --kd-alpha "$3" > "$LOG/$1.log" 2>&1 \
    && uv run scripts/ensemble.py --prefix "$1" >> "$LOG/$1.log" 2>&1 || say "  FAILED: $LOG/$1.log"
  grep -E "mean \+- std|_ens\].*TEST" "$LOG/$1.log" | tee -a "$PL"
}
student kd_pose_a05 stack_md+stgcn 0.5
student kd_pose_a10 stack_md+stgcn 1.0
student kd_md_a05   stack_md       0.5
student kd_md_a10   stack_md       1.0

uv run scripts/compare.py --runs "$BASE,stack_md+stgcn,kd_pose_a05_ens,kd_pose_a10_ens,kd_md_a05_ens,kd_md_a10_ens" \
  --out runs/pose_distill.md 2>&1 | tail -1 | tee -a "$PL"
uv run scripts/bootstrap_compare.py --base $BASE --n 2000 --out runs/pose_distill_significance.md \
  --runs stack_md+stgcn,kd_pose_a05_ens,kd_pose_a10_ens,kd_md_a05_ens,kd_md_a10_ens,kd_pose_a05_s0,kd_pose_a10_s0 2>&1 | tee -a "$PL"
uv run scripts/bootstrap_compare.py --base kd_md_a05_ens --n 2000 --out runs/pose_distill_significance_vs_control.md \
  --runs kd_pose_a05_ens 2>&1 | tail -2 | tee -a "$PL"
uv run scripts/bootstrap_compare.py --base kd_md_a10_ens --n 2000 --out runs/pose_distill_significance_vs_control_a10.md \
  --runs kd_pose_a10_ens 2>&1 | tail -2 | tee -a "$PL"
say "== POSE DISTILL DONE"
