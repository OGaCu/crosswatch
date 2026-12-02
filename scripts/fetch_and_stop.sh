#!/usr/bin/env bash
# Laptop side: wait for scripts/run_all.sh on the VM to finish, copy runs/ back, stop the VM.
#
#   bash scripts/fetch_and_stop.sh            # polls every 10 min
#   bash scripts/fetch_and_stop.sh --now      # copy right away (no wait), then stop
#   NO_STOP=1 bash scripts/fetch_and_stop.sh  # copy but leave the VM running
#
# Re-runs `gcloud compute config-ssh` itself, so a changed IP after a restart doesn't matter.
# Model checkpoints (*.pt) are copied too; add --exclude='*.pt' to RSYNC_OPTS to skip them.
set -uo pipefail
VM=${VM:-crosswatch-vm}
PROJECT=${PROJECT:-crosswatch-515300}
ZONE=${ZONE:-us-central1-a}
REMOTE_DIR=${REMOTE_DIR:-crosswatch}
RSYNC_OPTS=${RSYNC_OPTS:-}
cd "$(dirname "$0")/.."

ssh_vm() { gcloud compute ssh "$VM" --project="$PROJECT" --zone="$ZONE" --command="$1" -- -o ServerAliveInterval=30 -q; }

if [[ "${1:-}" != "--now" ]]; then
  while :; do
    state=$(ssh_vm "cd $REMOTE_DIR && if [ -f runs/DONE ]; then echo DONE; elif [ -f runs/FAILED ]; then echo FAILED; else echo RUNNING; fi" 2>/dev/null | tr -d '\r' | tail -1)
    echo "$(date '+%F %T') VM pipeline: ${state:-unreachable}"
    [[ "$state" == DONE ]] && break
    if [[ "$state" == FAILED ]]; then
      echo "Pipeline failed on the VM: check runs/logs/pipeline.log there. Not stopping the VM."; exit 1
    fi
    sleep 600
  done
fi

# refresh ~/.ssh/config (the external IP changes on every start), then rsync to its host alias
gcloud compute config-ssh --project="$PROJECT" --quiet >/dev/null
mkdir -p runs
rsync -avz $RSYNC_OPTS -e "ssh -o ServerAliveInterval=30" \
  "$VM.$ZONE.$PROJECT:$REMOTE_DIR/runs/" runs/ || { echo "rsync failed: VM left running"; exit 1; }
[[ -f runs/results.md ]] && cp runs/results.md results.md && echo "results.md updated"

if [[ -z "${NO_STOP:-}" ]]; then
  gcloud compute instances stop "$VM" --project="$PROJECT" --zone="$ZONE"
fi
