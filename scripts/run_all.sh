#!/usr/bin/env bash
# Full pipeline on the VM, safe to leave running after SSH drops and safe to re-run.
#
#   tmux new -A -s train          # then, inside tmux:
#   bash scripts/run_all.sh
#
# Steps: extract_crops -> extract_dinov2 -> (PCPA  ||  GRU seeds 0-2 then Transformer seeds 0-2) -> compare.
# Feature extraction skips clips that are already done, so a re-run picks up where it stopped.
# Logs: runs/logs/*.log (PCPA prints s/epoch and minutes left after every epoch).
# When everything finishes, runs/DONE is written; scripts/fetch_and_stop.sh (laptop) waits for it.
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs/logs
rm -f runs/DONE runs/FAILED
LOG=runs/logs

step() {   # step <logname> <cmd...>: run, tee to log, abort the pipeline on failure
  local name=$1; shift
  echo "=== $(date '+%F %T') $name: $*" | tee -a "$LOG/pipeline.log"
  if ! "$@" 2>&1 | tee "$LOG/$name.log"; then
    echo "=== $(date '+%F %T') $name FAILED (see $LOG/$name.log)" | tee -a "$LOG/pipeline.log"
    echo "$name" > runs/FAILED
    exit 1
  fi
}

step extract_crops  uv run scripts/extract_crops.py
step extract_dinov2 uv run scripts/extract_dinov2.py

# PCPA (big, 80 epochs) in parallel with the small DINOv2 models, which share the GPU.
step pcpa uv run scripts/train_pcpa.py &
PCPA=$!
( step dinov2_gru uv run scripts/train.py --model gru         --name dinov2_gru --seeds 0,1,2 &&
  step dinov2_tf  uv run scripts/train.py --model transformer --name dinov2_tf  --seeds 0,1,2 ) &
SMALL=$!

wait $PCPA;  rc_pcpa=$?
wait $SMALL; rc_small=$?
if (( rc_pcpa || rc_small )); then
  echo "=== training failed (pcpa=$rc_pcpa small=$rc_small)" | tee -a "$LOG/pipeline.log"
  echo "training" > runs/FAILED
  exit 1
fi

RUNS=pcpa,dinov2_gru_s0,dinov2_gru_s1,dinov2_gru_s2,dinov2_tf_s0,dinov2_tf_s1,dinov2_tf_s2
step compare uv run scripts/compare.py --runs "$RUNS" --out runs/results.md
cp runs/results.md results.md
date > runs/DONE
echo "=== $(date '+%F %T') ALL DONE" | tee -a "$LOG/pipeline.log"
