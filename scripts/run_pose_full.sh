#!/usr/bin/env bash
# Full pose run: download PIE clips set by set (curl, resumable) while YOLOv8-pose extracts the previous set,
# then train the fusion Transformer with and without pose (3 seeds + ensembles) and write a results table.
#
#   caffeinate -i bash scripts/run_pose_full.sh                 # laptop: keep it awake
#   POSE_MODEL=yolov8s-pose bash scripts/run_pose_full.sh       # faster, smaller pose model
#   DELETE_CLIPS=1 bash scripts/run_pose_full.sh                # delete each clip once its poses are cached
#
# Logs: runs/logs/pose_full.log (pipeline) and runs/logs/<run>.log; results: runs/pose_results.md
set -uo pipefail
cd "$(dirname "$0")/.."
POSE_MODEL=${POSE_MODEL:-yolov8m-pose}
export CW_POSE_SRC=$POSE_MODEL
LOG=runs/logs; mkdir -p "$LOG"
PL=$LOG/pose_full.log
say() { echo "$(date '+%F %T') $*" | tee -a "$PL"; }
URL=https://data.nvision2.eecs.yorku.ca/PIE_dataset/PIE_clips

videos_of() {   # every clip of a set that the sample index uses
  uv run python -c "
from crosswatch import samples as S, video as V
need = V.needed_crops([S.load(s) for s in ('train', 'val', 'test')])
print(' '.join(sorted(v for s, v in need if s == '$1')))"
}

download_set() {
  local s=$1
  mkdir -p "data/PIE/PIE_clips/$s"
  for v in $(videos_of "$s"); do
    local f="data/PIE/PIE_clips/$s/$v.mp4"
    [ -f "$f" ] && continue
    for try in 1 2 3; do
      curl -sS -C - --retry 3 -o "$f.part" "$URL/$s/$v.mp4" && mv "$f.part" "$f" && break
      sleep 10
    done
    [ -f "$f" ] || echo "download failed: $s/$v" >> "$PL"
  done
}

extract_set() {
  local s=$1 vids
  vids=$(videos_of "$s" | tr ' ' '\n' | sed "s|^|$s/|" | paste -sd, -)
  uv run scripts/extract_pose.py --model "$POSE_MODEL" --videos "$vids" --vis 5 2>&1 | grep -v deprecated | tee -a "$PL"
  if [ "${DELETE_CLIPS:-0}" = 1 ]; then rm -f data/PIE/PIE_clips/"$s"/*.mp4; fi
}

SETS=(set01 set02 set03 set04 set05 set06)
say "== pose full run: $POSE_MODEL"
say "download ${SETS[0]}"; download_set "${SETS[0]}"
for i in "${!SETS[@]}"; do
  next=${SETS[$((i + 1))]:-}
  if [ -n "$next" ]; then download_set "$next" & DL=$!; fi
  say "extract ${SETS[$i]}"; extract_set "${SETS[$i]}"
  if [ -n "$next" ]; then say "wait for download $next"; wait $DL; fi
done
missing=$(uv run python -c "
from crosswatch import samples as S, video as V, pose as P
need = V.needed_crops([S.load(s) for s in ('train', 'val', 'test')])
print(sum(not (P.cache_dir('$POSE_MODEL') / f'{s}_{v}.npz').exists() for s, v in need))")
if [ "$missing" != 0 ]; then say "FAILED: $missing clips have no pose cache (see $PL)"; exit 1; fi
say "== extraction done"

train() {   # name inputs [extra train.py args]
  local name=$1 inp=$2; shift 2
  say "train $name ($inp $*)"
  uv run scripts/train.py --model transformer --opt --inputs "$inp" --seeds 0,1,2 --name "$name" "$@" \
    > "$LOG/$name.log" 2>&1 && uv run scripts/ensemble.py --prefix "$name" >> "$LOG/$name.log" 2>&1 \
    || say "  FAILED: see $LOG/$name.log"
  grep "mean +- std" "$LOG/$name.log" | tee -a "$PL"
}
train pose_tf_motion-depth            motion,depth
train pose_tf_motion-depth-pose       motion,depth,pose
train pose_tf_motion-depth_early      motion,depth             --fusion early
train pose_tf_motion-depth-pose_early motion,depth,pose        --fusion early
train pose_tf_motion-pose             motion,pose

uv run scripts/compare.py --runs "$(ls -d runs/pcpa runs/opt_transformer_motion-depth_ens runs/pose_tf_*_ens 2>/dev/null \
  | xargs -n1 basename | paste -sd, -)" --out runs/pose_results.md 2>&1 | tail -3 | tee -a "$PL"
say "== POSE FULL RUN DONE: runs/pose_results.md"
touch runs/POSE_DONE
