#!/usr/bin/env bash
# On the GPU VM: rerun motion+depth and the context-feature models with the seeds of the published
# motion+depth runs (0,1,2), ensemble them, and time inference. Writes runs/context_cloud.md, then CTX_DONE.
#   bash scripts/run_context_cloud.sh
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs/logs
uv run python -m crosswatch.context
train() {  # name, args...
  local name=$1; shift
  uv run scripts/train.py --model transformer --opt --seeds 0,1,2 --name "$name" "$@" > "runs/logs/$name.log" 2>&1
  uv run scripts/ensemble.py --prefix "$name" | tee -a "runs/logs/$name.log"
}
train cloud_motion-depth --inputs motion,depth
train cloud_traffic      --inputs motion,depth,traffic
train cloud_traffic_traj --inputs motion,depth,traffic --traj-aux 0.5
train cloud_final        --inputs motion,depth,traffic,pdm --traj-aux 0.5
train cloud_final_ego    --inputs motion,depth,traffic,ego,pdm --traj-aux 0.5
{
  echo "# Context features on the cloud GPU (seeds 0,1,2, same as opt_transformer_motion-depth)"
  echo
  uv run scripts/context_summary.py cloud_motion-depth cloud_traffic cloud_traffic_traj cloud_final cloud_final_ego
  echo
  uv run python scripts/time_context.py cloud_motion-depth cloud_final cloud_final_ego
} > runs/context_cloud.md
touch runs/CTX_DONE
cat runs/context_cloud.md
