#!/usr/bin/env bash
# Laptop side: wait for scripts/run_all.sh on the VM to finish, copy runs/ back, stop the VM.
#
#   bash scripts/fetch_and_stop.sh            # polls every 10 min
#   bash scripts/fetch_and_stop.sh --now      # copy right away (no wait), then stop
#   NO_STOP=1 bash scripts/fetch_and_stop.sh  # copy but leave the VM running
#   DONE_FILE=ABL_DONE bash scripts/fetch_and_stop.sh   # wait for run_ablations.sh instead
#
# Copies with tar over gcloud ssh, which works without an external IP (IAP) and after IP changes.
set -uo pipefail
VM=${VM:-crosswatch-vm}
PROJECT=${PROJECT:-crosswatch-515300}
ZONE=${ZONE:-us-central1-a}
REMOTE_DIR=${REMOTE_DIR:-crosswatch/crosswatch}   # repo path under ~ on the VM
DONE_FILE=${DONE_FILE:-DONE}                      # ABL_DONE: run_ablations.sh, OPT_DONE: run_opt.sh
cd "$(dirname "$0")/.."

ssh_vm() { gcloud compute ssh "$VM" --project="$PROJECT" --zone="$ZONE" --command="$1" -- -o ServerAliveInterval=30 -q; }

if [[ "${1:-}" != "--now" ]]; then
  while :; do
    state=$(ssh_vm "cd $REMOTE_DIR && if [ -f runs/$DONE_FILE ]; then echo DONE; elif [ -f runs/FAILED ]; then echo FAILED; else echo RUNNING; fi" 2>/dev/null | tr -d '\r' | tail -1)
    echo "$(date '+%F %T') VM pipeline: ${state:-unreachable}"
    [[ "$state" == DONE ]] && break
    if [[ "$state" == FAILED ]]; then
      echo "Pipeline failed on the VM: check runs/logs/pipeline.log there. Not stopping the VM."; exit 1
    fi
    sleep 600
  done
fi

mkdir -p runs
ssh_vm "tar -C ~/$REMOTE_DIR -czf - runs" | tar -xzf - || { echo "copy failed: VM left running"; exit 1; }
[[ -f runs/results.md ]] && cp runs/results.md results.md && echo "results.md updated"

if [[ -z "${NO_STOP:-}" ]]; then
  gcloud compute instances stop "$VM" --project="$PROJECT" --zone="$ZONE"
fi
