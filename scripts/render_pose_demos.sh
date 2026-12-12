#!/usr/bin/env bash
# Re-render every demo in runs/ (from g3a/crosswatch-artifacts) with YOLOv8 pose skeletons.
# Segments were recovered by matching each demo's first frame against the source clip.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs/pose_demos
O=runs/pose_demos
OPT="pcpa,opt_transformer_motion-depth_ens,opt_gru_ped-ctx-scene-motion-depth_ens"
OPTL="PCPA (baseline),Ours: Transformer motion+depth,Ours: GRU full visual"
OLD="pcpa,dinov2_gru_s1,dinov2_tf_s1"
OLDL="PCPA (baseline),DINOv2 + GRU,DINOv2 + Transformer"
dc() { uv run scripts/demo_compare.py --pose "$@" 2>&1 | grep -v "deprecated"; }
dc --video set03/video_0004 --start 15640 --seconds 6  --slow 2   --runs $OPT --labels "$OPTL" --out $O/demo_opt_v0004_early_warning_pose.mp4
dc --video set03/video_0004 --start 15640 --seconds 6  --slow 2   --runs $OPT --labels "$OPTL" --undistort --out $O/demo_opt_v0004_early_warning_undistorted_pose.mp4
dc --video set03/video_0004 --start 11240 --seconds 18 --slow 1.5 --runs $OPT --labels "$OPTL" --out $O/demo_opt_v0004_occluded_false_alarms_pose.mp4
dc --video set03/video_0010 --start 12040 --seconds 16 --slow 1.5 --runs $OPT --labels "$OPTL" --out $O/demo_opt_v0010_crossing_group_pose.mp4
dc --video set03/video_0015 --start 10536 --seconds 16 --slow 1.5 --runs $OPT --labels "$OPTL" --out $O/demo_opt_v0015_false_alarms_pose.mp4
dc --video set03/video_0010 --start 12040 --seconds 16 --slow 1   --runs $OLD --labels "$OLDL" --out $O/demo_compare_crossing_group_pose.mp4
dc --video set03/video_0010 --start 6540  --seconds 7  --slow 1   --runs $OLD --labels "$OLDL" --out $O/demo_compare_false_alarms_pose.mp4
uv run scripts/demo.py --pose --runs $OLD --video set03/video_0010 --start 12040 --seconds 16 --out $O/demo_crossing_group_pose.mp4 2>&1 | grep -v deprecated
# demo_compare_set03_video_0010_12040.mp4 is the same segment and runs as demo_opt_v0010_crossing_group
cp $O/demo_opt_v0010_crossing_group_pose.mp4 $O/demo_compare_set03_video_0010_12040_pose.mp4
echo ALL DONE
