#!/usr/bin/env bash
# One-time setup: third-party code + annotations + sample index.   Usage: bash setup.sh
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p third_party data/PIE data/cache runs

# Submodules (metric_depth_network)
git submodule update --init --recursive

# PIE: dataset interface + annotation zips.  PAB: OpenPose keypoints for PCPA + reference code for checks.
[ -d third_party/PIE ] || git clone --depth 1 https://github.com/aras62/PIE.git third_party/PIE
[ -d third_party/PedestrianActionBenchmark ] || \
  git clone --depth 1 https://github.com/ykotseruba/PedestrianActionBenchmark.git third_party/PedestrianActionBenchmark

# Annotations go in their own folder (unzipping inside the PIE repo breaks its loader)
for z in annotations annotations_attributes annotations_vehicle; do
  [ -d "data/PIE/$z" ] || unzip -q "third_party/PIE/annotations/$z.zip" -d data/PIE
done

uv run python -m crosswatch.samples  # shared train/val/test samples (first run parses XML, ~1-2 min)
echo
echo "Setup done. Next: uv run scripts/smoke_test.py   (or bash scripts/download_clips.sh for the full dataset)"
