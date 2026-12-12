#!/usr/bin/env bash
# Pose-only ST-GCN with PIE behaviour labels (walking, looking) as auxiliary TRAINING targets, plus controls,
# stacked with the existing best model; overall and per-situation (standing / car stopped) evaluation.
#   bash scripts/run_pose_aux.sh   -> runs/pose_aux.md, runs/pose_aux_significance*.md, runs/error_analysis_aux.md
set -uo pipefail
cd "$(dirname "$0")/.."
export CW_POSE_SRC=${POSE_MODEL:-yolov8m-pose}
unset CW_POSE_FEATS
LOG=runs/logs; mkdir -p "$LOG"; PL=$LOG/pose_aux.log
say() { echo "$(date '+%F %T') $*" | tee -a "$PL"; }
BASE=opt_transformer_motion-depth_ens
[ -f data/cache/behavior_train.npz ] || uv run python -m crosswatch.behavior | tee -a "$PL"

train() {   # name aux(0/1) weight
  say "train $1 (aux behaviour labels: $2, weight $3)"
  if [ "$2" = 1 ]; then export CW_AUX_BEHAVIOR=1; else unset CW_AUX_BEHAVIOR; fi
  CW_AUX_WEIGHT=$3 uv run scripts/train.py --model stgcn_aux --inputs pose --opt --fusion early --group-drop 0 \
    --seeds 0,1,2 --name "$1" > "$LOG/$1.log" 2>&1 && uv run scripts/ensemble.py --prefix "$1" >> "$LOG/$1.log" 2>&1 \
    || say "  FAILED: $LOG/$1.log"
  unset CW_AUX_BEHAVIOR
  grep -E "mean \+- std|_ens\].*TEST" "$LOG/$1.log" | tee -a "$PL"
}
train pose_noaux_stgcn 0 0.5        # control: same network, crossing label only
train pose_aux_stgcn   1 0.5
train pose_aux1_stgcn  1 1.0

say "== did the auxiliary heads learn? (val AUC of the behaviour heads, seed 0)"
uv run python - <<'EOF' 2>&1 | grep -v "^pose\[" | tee -a "$PL"
import numpy as np, torch
from sklearn.metrics import roc_auc_score
from crosswatch import config as C, behavior as B
from crosswatch.data import CrossingDataset
from crosswatch.models import build_model
ds = CrossingDataset("val", ["pose"]); yb = B.load("val")
x = {"pose": torch.from_numpy(ds.feats["pose"])}
for run in ("pose_noaux_stgcn_s0", "pose_aux_stgcn_s0", "pose_aux1_stgcn_s0"):
    ck = torch.load(C.RUNS_DIR / run / "best.pt", map_location="cpu", weights_only=False); a = ck["args"]
    m = build_model(a["model"], ck["dims"], fusion=a["fusion"], d_model=a["d_model"], dropout=a["dropout"])
    m.load_state_dict(ck["model"]); m.eval()
    with torch.no_grad(): m(x)
    z = m._aux.permute(0, 2, 1).numpy()
    print(run, " ".join(f"{n} AUC {roc_auc_score(yb[..., k].ravel(), z[..., k].ravel()):.3f}" for k, n in enumerate(B.NAMES)))
EOF

say "== stacking with $BASE"
for r in pose_noaux_stgcn pose_aux_stgcn pose_aux1_stgcn; do
  uv run scripts/stack.py --name "stack_md+${r#pose_}" --runs "$BASE,${r}_ens" 2>&1 | tee -a "$PL"
done
uv run scripts/compare.py --runs "$BASE,pose_only_stgcn_ens,pose_noaux_stgcn_ens,pose_aux_stgcn_ens,pose_aux1_stgcn_ens,stack_md+stgcn,stack_md+noaux_stgcn,stack_md+aux_stgcn,stack_md+aux1_stgcn" \
  --out runs/pose_aux.md 2>&1 | tail -1 | tee -a "$PL"
uv run scripts/bootstrap_compare.py --base $BASE --n 2000 --out runs/pose_aux_significance.md \
  --runs stack_md+stgcn,stack_md+noaux_stgcn,stack_md+aux_stgcn,stack_md+aux1_stgcn 2>&1 | tee -a "$PL"
uv run scripts/bootstrap_compare.py --base stack_md+noaux_stgcn --n 2000 --out runs/pose_aux_significance_vs_control.md \
  --runs stack_md+aux_stgcn,stack_md+aux1_stgcn 2>&1 | tail -3 | tee -a "$PL"
uv run scripts/error_analysis.py --run $BASE --out runs/error_analysis_aux.md \
  --compare pose_noaux_stgcn_ens,pose_aux_stgcn_ens,pose_aux1_stgcn_ens,stack_md+noaux_stgcn,stack_md+aux_stgcn,stack_md+aux1_stgcn > /dev/null
say "== POSE AUX DONE"
