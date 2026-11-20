#!/usr/bin/env bash
# Download PIE clips from the YorkU server (~74 GB for all six sets).
# Usage: bash scripts/download_clips.sh            # all sets
#        bash scripts/download_clips.sh set03      # just the test set (~13 GB)
# Mirror on Google Drive (if YorkU is slow): https://drive.google.com/drive/folders/180MXX1z3aicZMwYu2pCM0TamzUKT0L16
set -euo pipefail
cd "$(dirname "$0")/.."
SETS=${*:-set01 set02 set03 set04 set05 set06}
for s in $SETS; do
  mkdir -p data/PIE/PIE_clips/$s
  wget -c -r -np -nH --cut-dirs=3 -A mp4 -P data/PIE/PIE_clips/$s \
       "https://data.nvision2.eecs.yorku.ca/PIE_dataset/PIE_clips/$s/"
done
