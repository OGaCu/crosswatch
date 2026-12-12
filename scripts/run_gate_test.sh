#!/usr/bin/env bash
# Is the late-fusion gate limiting depth and pose? The --opt recipe starts the gate at 0 and, with Adam steps of ~lr
# and early stopping at epoch ~5, it can reach only about +-0.1. Two ways to free it, each with and without pose:
#   gate starts at 1 (--gate-init 1)     and     gate learns 30x faster (--gate-lr-mult 30)
# Reference (gate 0, same machine): pose_tf_motion-depth and pose_tf_motion-depth-pose (scripts/run_pose_full.sh).
#   bash scripts/run_gate_test.sh   -> runs/gate_test.md, runs/gate_test_significance*.md
set -uo pipefail
cd "$(dirname "$0")/.."
export CW_POSE_SRC=${POSE_MODEL:-yolov8m-pose}
unset CW_POSE_FEATS CW_AUX_BEHAVIOR
LOG=runs/logs; mkdir -p "$LOG"; PL=$LOG/gate_test.log
say() { echo "$(date '+%F %T') $*" | tee -a "$PL"; }

run() {   # name inputs [extra args]
  local name=$1 inp=$2; shift 2
  say "train $name ($inp $*)"
  uv run scripts/train.py --model transformer --opt --inputs "$inp" --seeds 0,1,2 --name "$name" "$@" \
    > "$LOG/$name.log" 2>&1 && uv run scripts/ensemble.py --prefix "$name" >> "$LOG/$name.log" 2>&1 || say "  FAILED"
  grep -E "mean \+- std|_ens\].*TEST" "$LOG/$name.log" | tee -a "$PL"
  uv run python -c "import json;print('  final gates:', [round(json.load(open(f'runs/${name}_s{s}/metrics.json'))['gate'], 3) for s in range(3)])" | tee -a "$PL"
}
run gate1_md       motion,depth      --gate-init 1
run gate1_mdp      motion,depth,pose --gate-init 1
run gatelr_md      motion,depth      --gate-lr-mult 30
run gatelr_mdp     motion,depth,pose --gate-lr-mult 30

R="opt_transformer_motion-depth_ens,pose_tf_motion-depth_ens,pose_tf_motion-depth-pose_ens"
uv run scripts/compare.py --runs "$R,gate1_md_ens,gate1_mdp_ens,gatelr_md_ens,gatelr_mdp_ens" --out runs/gate_test.md 2>&1 | tail -1
uv run scripts/bootstrap_compare.py --base opt_transformer_motion-depth_ens --n 2000 --out runs/gate_test_significance.md \
  --runs gate1_md_ens,gate1_mdp_ens,gatelr_md_ens,gatelr_mdp_ens 2>&1 | tee -a "$PL"
for g in gate1 gatelr; do      # does pose help once the gate is free? (same gate setting, with vs without pose)
  uv run scripts/bootstrap_compare.py --base ${g}_md_ens --n 2000 --out runs/gate_test_significance_${g}_pose.md \
    --runs ${g}_mdp_ens 2>&1 | tail -1 | tee -a "$PL"
done
say "== GATE TEST DONE"
