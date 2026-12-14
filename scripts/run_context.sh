#!/usr/bin/env bash
# Scene-context features on top of the best model (opt Transformer, motion + depth), added in order of the
# expected F1 gain. Every config: 5 seeds + ensemble. Keep/drop decisions use validation only.
#   bash scripts/run_context.sh <name> <extra train.py args...>
set -euo pipefail
cd "$(dirname "$0")/.."
name=$1; shift
uv run scripts/train.py --model transformer --opt --seeds 0,1,2,3,4 --name "$name" "$@" 2>&1 \
  | grep -E "TEST|mean \+-" | tail -6
uv run scripts/ensemble.py --prefix "$name"
