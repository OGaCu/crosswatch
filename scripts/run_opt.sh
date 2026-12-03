#!/usr/bin/env bash
# Optimized (anti-overfitting) models + ablations, GRU and Transformer, 3 seeds each, plus seed ensembles.
# Run on the VM inside tmux, after scripts/run_all.sh (needs the DINOv2 cache). Safe to re-run: finished
# configurations are skipped.
#
#   tmux new -A -s train
#   bash scripts/run_opt.sh
#
# Every run uses `train.py --opt`: PCA-compressed DINOv2, group dropout + feature noise, label smoothing,
# smaller model, EMA weights, late fusion (motion + gated rest), checkpoint by validation loss with
# EARLY STOPPING after 4 epochs without improvement, threshold tuned on validation.
#
# Results:  runs/opt_results.md   mean ± std per configuration, ensembles, PCPA paper + our PCPA,
#                                  baseline dinov2_* and abl_* runs if present (for the before/after story)
#           runs/opt_compare.md    per time-to-event and visible/occluded breakdown (compare.py)
#           runs/logs/opt_*.log
# Writes runs/OPT_DONE at the end:  DONE_FILE=OPT_DONE bash scripts/fetch_and_stop.sh   (on the laptop)
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs/logs
rm -f runs/OPT_DONE runs/FAILED
LOG=runs/logs

if [[ ! -d data/cache/dinov2_vits14 ]]; then
  echo "no DINOv2 cache: run scripts/run_all.sh first"; echo opt > runs/FAILED; exit 1
fi
if [[ ! -f data/cache/depth_test.npz ]]; then       # metric depth (HF DJPAUL25/pie-pedestrian-depth, ~100 MB)
  uv run python -m crosswatch.depth 2>&1 | tee "$LOG/opt_depth_cache.log" || { echo opt > runs/FAILED; exit 1; }
fi

INPUTS=(
  motion                        # trajectory + ego speed only
  motion,depth                  # + physical depth features
  ped,motion                    # + pedestrian appearance
  ped,ctx,motion                # + local context
  ped,ctx,motion,depth
  ped,ctx,scene,motion          # all visual (same inputs as the v1 dinov2_* baseline)
  ped,ctx,scene,motion,depth    # everything
)
FULL=ped,ctx,scene,motion,depth
# recipe ablations on the full input set: switch one part of --opt off at a time (GRU only)
COMPONENTS=(
  "nopca|--pca 0"
  "early|--fusion early"
  "nogroupdrop|--group-drop 0 --feat-noise 0"
  "selauc|--select auc --patience 8"
)

train() {   # train <name> <model> <inputs> [extra flags...]
  local name=$1 model=$2 inp=$3; shift 3
  if [[ -f "runs/${name}_s2/test_preds.csv" ]]; then echo "skip $name (done)"; return; fi
  echo "=== $(date '+%F %T') $name" | tee -a "$LOG/pipeline.log"
  if uv run scripts/train.py --model "$model" --inputs "$inp" --opt --seeds 0,1,2 --name "$name" "$@" \
       > "$LOG/$name.log" 2>&1; then
    uv run scripts/ensemble.py --prefix "$name" >> "$LOG/$name.log" 2>&1
    grep -E "mean \+- std|seeds, thr" "$LOG/$name.log" | sed "s/^/$name: /"
  else
    echo "=== $name FAILED (see $LOG/$name.log)" | tee -a "$LOG/pipeline.log"
  fi
}

runs_for() {
  local model=$1
  for inp in "${INPUTS[@]}"; do train "opt_${model}_${inp//,/-}" "$model" "$inp"; done
}

runs_for gru &
runs_for transformer &
( for c in "${COMPONENTS[@]}"; do
    tag=${c%%|*}; flags=${c#*|}
    # shellcheck disable=SC2086
    train "opt_gru_${FULL//,/-}_${tag}" gru "$FULL" $flags
  done ) &
wait

uv run scripts/summarize.py --prefixes dinov2_,abl_,opt_ --out runs/opt_results.md > "$LOG/opt_summary.log" 2>&1
uv run scripts/compare.py --runs "$(ls -d runs/pcpa runs/opt_*_ens 2>/dev/null | xargs -n1 basename | paste -sd, -)" \
  --out runs/opt_compare.md > "$LOG/opt_compare.log" 2>&1
cat runs/opt_results.md
date > runs/OPT_DONE
echo "=== $(date '+%F %T') OPT DONE" | tee -a "$LOG/pipeline.log"
