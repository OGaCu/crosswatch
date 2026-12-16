# Pose stream: results summary

Branch `feature/pose-estimation` · PIE test set, PAB protocol (3,816 samples from 636 pedestrians) · 12 Dec 2026

## Outcome

**Pose does not raise accuracy** over motion + depth: with cleaned keypoints both reach 0.880 (10 seeds, p = 0.69),
and YOLOv8 costs ~27 ms per pedestrian per frame. Pose was therefore left out of the later traffic and box-geometry
work on `main` and out of the final model. The gains below (ranking, seed stability, stacking AP) are real but small.

| Result | Source |
|---|---|
| Keypoint examples on PIE | `scripts/extract_pose.py --vis`, then `scripts/make_pose_examples.py` |
| 10-seed comparison of motion, depth and pose | `docs/results/pose/pose_smooth_vs_motion.md`, `pose_smooth_vs_depth.md`, `fair_seeds.md` |
| Body language before crossing | `figures/fig_pose_timeline.pdf`, `docs/results/pose/pose_timeline.md` |
| Keypoint clean-up variants | `docs/results/pose/pose_smooth_sweep_val.md`, `pose_jitter.md` |
| ST-GCN, stacking and distillation | `docs/results/pose/pose_stack*.md`, `pose_distill*.md` |
| Body parts, RTMPose, gate test | `docs/results/pose/pose_ablation.md`, this file, `gate_test.md` |
| p-values | `scripts/bootstrap_compare.py` (pedestrian-level paired bootstrap) |

## What pose adds, and what it does not

- **Keypoints on the labelled pedestrian.** YOLOv8 finds a skeleton in 89–94% of frames (PAB's OpenPose files:
  ~40%), always on the annotated person.
- **Slightly better ranking.** With cleaned keypoints, pose raises AUC over motion alone by +0.004 (p < 0.01). A
  separate pose-only ST-GCN stacked onto the best model raises AP by +0.018 against a pose-free stacking control
  (p = 0.01); accuracy and F1 do not change.
- **Somewhat more consistent seeds.** Accuracy spread over 10 seeds: motion ± 0.014, motion + cleaned pose ± 0.010.
- **No accuracy gain.** With motion + depth, cleaned pose gives the same accuracy (0.880 vs 0.880, p = 0.69). With
  raw keypoints it was slightly worse (−0.003, p = 0.01). All four 10-seed ensembles are within noise of each other.
- **Cost.** YOLOv8m adds ~27 ms per pedestrian per frame at inference.
- **Descriptive signal.** Crossers' legs start moving before their box does, and knees, ankles and stride are the most
  informative body parts, but the box trajectory already separates crossers from non-crossers much better.

p-values are from a pedestrian-level paired bootstrap and are not corrected for the ~20 comparisons on this branch,
so single results near p = 0.05 should be read as suggestive.

At the time of these runs, retraining the best configuration of `main` with and without this branch gave identical
test predictions (max difference 0.0), and every pose option is off unless asked for. `main` has since added the
scene-context inputs; merging now would conflict in four files, which is one reason pose stays on this branch.

## What was built

Everything plugs into the existing pipeline: the same sample index, splits, `train.py`, metrics, prediction CSVs,
`compare.py` and demo scripts. Every pose option is off unless asked for.

| Part | File | What it does |
|---|---|---|
| Keypoints | `scripts/extract_pose.py`, `crosswatch/pose_overlay.py` | YOLOv8m-pose on a crop around each annotated PIE box; keeps the detection overlapping that box, so it is always the labelled pedestrian. Cache: 13 MB. |
| Temporal clean-up | `crosswatch/pose.py` (`CW_POSE_SMOOTH`), `scripts/pose_jitter.py` | Opt-in, within the 16 observed frames: left/right swap fix, linear fill of gaps up to 2 frames, Savitzky–Golay smoothing (window 5). Off by default. |
| `pose` input group | `crosswatch/pose.py` | 13 joints (nose, shoulders, elbows, wrists, hips, knees, ankles) with position, present flag and velocity, plus 5 intent cues: body orientation, lean, head turn, stride, raised hand. 70 dims per frame. Subsets via `CW_POSE_FEATS`. |
| Pose-only ST-GCN | `crosswatch/pose_models.py` | Graph network over the skeleton sequence with mirror-flip augmentation; `--model stgcn`. |
| Stacking | `scripts/stack.py` | Combines saved predictions of existing runs, weights fit on validation only; `--situation standing` adds a "pedestrian is standing" indicator. Never retrains or edits the input runs. |
| Distillation | `scripts/teacher_soft_labels.py`, `train.py --teacher --kd-alpha` | Opt-in soft targets from a teacher replayed from its checkpoints (verified against its saved predictions). |
| Demo overlays | `scripts/demo.py`, `scripts/demo_compare.py` (`--pose`) | All 9 shared demo videos re-rendered with skeletons (head magenta, torso green, arms blue, feet orange) in `runs/pose_demos/`. |
| Tests and analysis | `scripts/smoke_test_pose.py`, `tests/test_pose_features.py`, `scripts/bootstrap_compare.py`, `scripts/error_analysis.py` | 3-clip smoke test, unit checks, pedestrian-level paired bootstrap (single runs or seed-averaged groups), error breakdown by situation. |

## Main comparison: 10 seeds per configuration

All four input combinations retrained with 10 seeds on the same machine and code (fusion Transformer, `--opt`
recipe). Single-model numbers are seed means; significance is a paired bootstrap that resamples pedestrians and
scores every seed at its own threshold, so no single decision threshold drives the comparison.

| Inputs | Acc, seed mean (spread) | F1, seed mean | AUC, seed mean | 10-seed ensemble acc / F1 / AUC |
|---|---|---|---|---|
| motion | 0.873 (± 0.014) | 0.790 | 0.930 | 0.881 / 0.803 / 0.932 |
| motion + pose | 0.875 (± 0.008) | 0.791 | 0.932 | 0.878 / 0.793 / 0.934 |
| motion + depth | 0.880 (± 0.005) | 0.797 | 0.931 | 0.882 / 0.801 / 0.933 |
| motion + depth + pose | 0.876 (± 0.013) | 0.792 | 0.930 | **0.885** / 0.802 / 0.934 |
| motion + pose, cleaned keypoints | 0.876 (± 0.010) | 0.793 | **0.934** | 0.879 / 0.794 / **0.936** |
| motion + depth + pose, cleaned keypoints | **0.880 (± 0.004)** | 0.796 | 0.932 | 0.883 / 0.802 / 0.935 |

- **Pose with motion:** AUC +0.002 (p = 0.03) and a narrower seed spread; accuracy +0.003 and F1 +0.001 are within
  noise (p 0.21 / 0.82).
- **Depth with motion:** accuracy +0.007 (p < 0.01) and F1 +0.007 (p 0.04) for single models, and the narrowest
  seed spread of all.
- **Pose with motion + depth:** with raw keypoints, single models are 0.003 lower in accuracy (p 0.01) and vary more
  (± 0.013 vs ± 0.005); its 10-seed ensemble reaches 0.885, within noise of
  the others (p ≥ 0.07). With cleaned
  keypoints the gap closes: accuracy +0.001 (p 0.69), AUC +0.001 and AP +0.003 vs motion + depth, and the smallest
  seed spread of all (± 0.004).
- **Cleaned pose with motion:** AUC +0.004 vs motion only (p < 0.01; raw keypoints: +0.002).
- **Ensembles:** averaging 10 models smooths out run-to-run variation, and all four ensembles are within noise of
  each other (p ≥ 0.07).

Earlier 3-seed ensemble comparisons in this branch moved by about ± 0.01 depending on where each ensemble's
threshold landed; the 10-seed, seed-averaged numbers above are the reliable ones.

## Temporal consistency of the keypoints

YOLOv8-pose estimates each frame independently, with no tracking, so the keypoints are less smooth over time than
the hand-annotated PIE boxes (the same limitation per-frame depth models have had). Measured on the test set
(`scripts/pose_jitter.py`; jitter = distance of a joint from the midpoint of its neighbours in the previous and next
frame):

| Keypoints | Jitter, median (box heights) | 90th percentile | In pixels | Short dropouts |
|---|---|---|---|---|
| Raw YOLOv8 | 0.015 | 0.082 | ~2.1 px | 2.1% of frames |
| + left/right swap fix | 0.015 | 0.073 | ~2.0 px | 2.1% |
| + fill gaps ≤ 2 frames | 0.015 | 0.075 | ~2.0 px | 0% |
| **+ Savitzky–Golay smoothing** | **0.008** | **0.041** | **~1.1 px** | **0%** |
| Annotated box centre, for reference | 0.0014 | | | |

The raw noise is about 2 px whatever the pedestrian's size, which is ~70% of a joint's real motion per frame, and
in relative terms it doubles for pedestrians under 80 px (0.030 vs 0.008 box heights above 200 px). Swaps of the
left and right ankles or wrists cause most of the large jumps; arms are the noisiest part.

Retraining the 10-seed comparison with cleaned keypoints (`CW_POSE_SMOOTH=swap+fill+sg`, everything else identical;
`bash scripts/run_pose_smooth.sh`):

| Cleaned vs raw keypoints | Δ acc | Δ F1 | Δ AUC | Δ AP |
|---|---|---|---|---|
| motion + pose | +0.000 (p 0.87) | +0.002 (p 0.38) | **+0.002 (p < 0.01)** | +0.003 (p 0.07) |
| motion + depth + pose | **+0.004 (p < 0.01)** | **+0.004 (p 0.02)** | **+0.002 (p < 0.01)** | +0.002 (p 0.13) |

Cleaning improves both models, most clearly the full one: it now matches motion + depth on accuracy (0.880 vs
0.880, p 0.69) with slightly higher AUC and AP, and has the smallest seed spread of all configurations. Smoothing
only uses the 16 observed frames, so no information from after the prediction time enters.

**Is there a better clean-up?** We compared stronger alternatives on the full motion + depth + pose model (10 seeds
each, `bash scripts/run_pose_smooth_sweep.sh`), choosing on the validation set (seed-mean AUC, then F1) before
looking at test:

| Clean-up | Jitter (box heights) | Val acc | Val F1 | Val AUC | Test acc / F1 / AUC (seed mean) |
|---|---|---|---|---|---|
| **Swap fix + gap fill + Savitzky–Golay, window 5 (chosen)** | 0.008 | **0.879** | **0.712** | **0.885** | **0.880** / **0.796** / **0.932** |
| Savitzky–Golay, window 7, last frames smoothed too | 0.004 | 0.876 | 0.708 | 0.883 | 0.877 / 0.794 / 0.930 |
| Kalman filter + RTS smoother (constant velocity) | 0.002 | 0.875 | 0.706 | 0.882 | 0.875 / 0.792 / 0.930 |
| Window 5, feet only | 0.008 | 0.871 | 0.702 | 0.883 | 0.877 / 0.796 / 0.931 |
| Raw keypoints, for reference | 0.015 | 0.877 | 0.708 | 0.881 | 0.876 / 0.792 / 0.930 |

The light window-5 filter is the best setting: it removes the frame-to-frame noise but keeps the most recent frames
and the quick leg movements that signal a step. The stronger smoothers are smoother on paper, but they also damp real
motion (median joint step 0.011–0.014 vs 0.017 box heights per frame), which is the cue pose adds. Validation and test
rank the variants the same way. The next step beyond this would be better per-frame estimates (larger YOLO input or
model, flip averaging) rather than more smoothing.

## Body language before crossing

Every observed pedestrian-frame (74,365 frames, 1,653 pedestrians, all splits) binned by time to the PIE event,
1.0–2.5 s before it; for each cue, the per-frame AUC of crossers vs non-crossers (0.5 = no difference).

![Body language before crossing](../figures/fig_pose_timeline.png)

- **Trajectory separates by waiting vs walking past.** Crossers' boxes move slower than non-crossers' (0.41 vs 1.23
  body heights/s; AUC 0.79 at 2.4 s rising to 0.88 at 1.1 s): people about to cross mostly wait at the kerb, while
  non-crossers walk past along the pavement.
- **The legs start moving before the box does.** 2.4 s before the event, crossers' knees and ankles move less than
  non-crossers' (AUC 0.48); the gap flips steadily, and by 1.1 s their legs move more (0.55) while their box is still
  almost stationary.
- **Stride is the most consistent body cue** (AUC 0.54–0.57; crossers' feet are further apart), matching feet as the
  most informative body part.
- **Head turn is balanced between the groups** (≈ 0.50), and PIE's annotated "looking at traffic" is slightly more
  frequent for non-crossers walking past (22% vs 16% of frames).

**By prediction horizon** (test set, 10 seeds, seed mean ± sd), pose gives the same pattern at every horizon: about
+0.002 AUC and roughly half the seed-to-seed spread.

| Horizon | motion: AUC / F1 | + pose: AUC / F1 |
|---|---|---|
| 1.0–1.3 s | 0.943 ± 0.005 / 0.813 ± 0.014 | 0.946 ± 0.003 / 0.813 ± 0.008 |
| 1.4–1.7 s | 0.934 ± 0.005 / 0.796 ± 0.016 | 0.936 ± 0.003 / 0.797 ± 0.011 |
| 1.7–2.0 s | 0.912 ± 0.006 / 0.763 ± 0.018 | 0.914 ± 0.003 / 0.764 ± 0.010 |

## Which body parts matter

Motion + depth + one body part, F1 and accuracy averaged over 3 seeds. Without pose: F1 0.800 ± 0.003.

| Pose features | Dims | F1 | Acc | Reading |
|---|---|---|---|---|
| **Feet**: knees, ankles, stride | 21 | **0.804 ± 0.002** | **0.886 ± 0.002** | most informative and most stable |
| Arms: elbows, wrists, raised hand | 21 | 0.801 ± 0.005 | 0.884 ± 0.003 | comparable |
| Head: nose, head turn | 6 | 0.798 ± 0.005 | 0.881 ± 0.003 | comparable |
| Torso: shoulders, hips, orientation, lean | 22 | 0.796 ± 0.006 | 0.880 ± 0.002 | comparable |
| 5 intent cues only, early fusion | 5 | 0.801 ± 0.003 | 0.880 ± 0.003 | compact and stable |
| All 70 features, early fusion | 70 | 0.786 ± 0.005 | 0.868 ± 0.004 | needs the late-fusion recipe |

"Feet" means ankles and knees: YOLOv8's 17 COCO keypoints have no toe or heel points.

## A separate pose model, stacked and distilled

| Model | Acc | F1 | AUC | AP | Note |
|---|---|---|---|---|---|
| Best model: TF motion + depth (3-seed ensemble) | 0.884 | 0.804 | 0.934 | 0.834 | reference |
| Pose-only ST-GCN | 0.547 | 0.484 | 0.660 | 0.424 | pose as a standalone cue |
| Best model + ST-GCN (stacked) | 0.886 | 0.806 | 0.935 | **0.852** | AP +0.018 (p 0.11); +0.018 vs a pose-free stack (p 0.01) |
| Best model + ST-GCN + pose-only Transformer | 0.882 | 0.799 | 0.936 | **0.864** | AP +0.030 (p 0.04) |
| Distilled student, single model, no pose input | 0.885 | 0.804 | 0.933 | 0.833 | ensemble-level accuracy at 1/3 the cost; a pose-free teacher gives the same |

The stacked models rank pedestrians better (higher AP). The distilled student keeps the ensemble's accuracy without
running YOLO; the extra ranking information stays with the pose model itself. About 6–10 comparisons were tested
here, so the AP gain is best described as consistent and suggestive.

## Behaviour labels as extra training targets

PIE annotates every pedestrian in every frame as walking or standing (`action`, 39% walking in training windows) and
looking at traffic or not (`look`, 22% looking). A pose-only ST-GCN was trained to predict these per frame alongside
the crossing label. The labels are loaded for the training split only and are never a model input. This was an
exploratory run: its code is not kept on the branch, to leave the shared training code unchanged, and is available
in commit `e664b0c` (`crosswatch/behavior.py`, `--model stgcn_aux`, `scripts/run_pose_aux.sh`).

| Pose-only model | Walking (val AUC) | Looking (val AUC) | Crossing (test AUC) | Crossing (test AP) |
|---|---|---|---|---|
| Same network, crossing label only | 0.48 | 0.59 | 0.635 | 0.417 |
| + behaviour labels, weight 0.5 | 0.73 | 0.78 | 0.638 | 0.424 |
| + behaviour labels, weight 1.0 | **0.78** | **0.79** | **0.668** | **0.450** |

The behaviour labels teach the pose model to recognise looking and walking, and improve its own crossing AUC and AP
by about +0.03. Stacked with the best model, the combination is comparable to the best model (accuracy 0.882–0.884,
F1 0.801–0.804, AUC 0.933–0.934).

## Where the best model's errors are

`opt_transformer_motion-depth_ens`: 442 errors in 3,816 test samples (274 false alarms, 168 missed crossings).

| Group | Share of all errors | Error rate | Model AUC in the group |
|---|---|---|---|
| Small pedestrians, under 80 px | 11% | 4–67% (only 42 samples under 50 px) | 0.98 at 50–80 px |
| Large, nearby pedestrians, 200 px and up | **43%** | 23.5% | 0.845 |
| Standing or barely moving | **38%** | 17–29% | 0.72–0.76 |
| Car stopped (< 1 km/h), mostly false alarms | **38%** | 17.5% | 0.77 |
| All test samples | – | 11.6% | 0.934 |

The hard case is a pedestrian standing close to the car, often while it waits at an intersection: will they cross or
not? Keypoints are at their best there (93–99% of joints found), which makes it the natural target for future pose
work. A stacker that treats standing pedestrians separately reaches F1 0.810 and AP 0.856 with the ST-GCN; a plain
"is the pedestrian standing?" input gives a similar lift (F1 0.808, AP 0.855), which points to standing pedestrians
as the group where the model has the most room to improve.

## Design checks

- **Late-fusion gate.** The `--opt` recipe starts the gate on the non-motion branch at 0, and it stays near ±0.07.
  Opening it (start at 1, or a 30× faster gate) gives comparable results with pose (0.884–0.886 accuracy, 0.804 F1)
  and lower results for motion + depth alone (accuracy −0.012, p < 0.01). This supports the original recipe's
  choice, and with the gate open, pose keeps the extra branch consistent across seeds. Exploratory: the gate options
  are not kept on the branch, and are available in commit `e664b0c` (`--gate-init`, `--gate-lr-mult`,
  `scripts/run_gate_test.sh`).
- **RTMPose vs YOLOv8.** On the same clip and boxes, RTMPose finds 7–10 points more confident joints on pedestrians
  under 120 px (e.g. 70% vs 61% at 50–80 px); at 200 px and up, YOLOv8 finds 93% and RTMPose 99%. Since the best model's errors sit
  mostly on large, nearby pedestrians, YOLOv8 coverage is already high where it matters most. Re-extracting with
  RTMPose would take ~80 min on a laptop.

## Cost at inference

Per prediction, Apple M-series GPU, batch size 1. Depth is needed by every option and is not included.

| Setup | Cost |
|---|---|
| Pose-aware stack: 3 Transformers + 3 ST-GCNs + YOLOv8m | ~10 ms + ~27 ms per pedestrian per frame for YOLO |
| Best model: 3 Transformers | ~5 ms |
| **Distilled single student** | **~1.6 ms, no YOLO** |

## How to use it

With the keypoint cache from the team's Hugging Face artifacts, no videos or YOLO are needed:

```bash
git checkout feature/pose-estimation && uv sync
uv run scripts/hf_sync.py pull --repo g3a/crosswatch-artifacts --what cache,pose,runs
uv run scripts/train.py --model transformer --opt --inputs motion,depth,pose --seeds 0,1,2 --name my_run
CW_POSE_FEATS=feet uv run scripts/train.py ...          # body-part / feature subsets
CW_POSE_SMOOTH=swap+fill+sg uv run scripts/train.py ... # temporally cleaned keypoints
uv run scripts/bootstrap_compare.py --base "fair_motion-depth_s*" --runs "my_run_s*"   # seed-averaged test
```

To extract keypoints yourself (needs the clips; ~40 min on an M-series Mac): `uv run scripts/smoke_test_pose.py`
first, then `uv run scripts/extract_pose.py`, or the whole pipeline with `bash scripts/run_pose_full.sh`.

## Reproducing the results

The numbers above come from the scripts below (laptop, Apple M-series; ~1.5 h for download and keypoint extraction,
minutes per training configuration). They need the PIE clips and annotations (`bash setup.sh`,
`bash scripts/download_clips.sh`) and the depth features (`python -m crosswatch.depth`).

| Result | Command | Tables |
|---|---|---|
| Keypoints + first comparison | `bash scripts/run_pose_full.sh` | `docs/results/pose/pose_results.md` |
| 10-seed comparison | `bash scripts/run_fair_seeds.sh` | `docs/results/pose/fair_seeds*.md` |
| Keypoint jitter, raw vs cleaned | `python scripts/pose_jitter.py` | `docs/results/pose/pose_jitter.md` |
| Cleaned keypoints, 10 seeds | `bash scripts/run_pose_smooth.sh` (after the 10-seed runs) | `docs/results/pose/pose_smooth*.md` |
| Clean-up variants (sg7, Kalman, feet) | `bash scripts/run_pose_smooth_sweep.sh`, `python scripts/val_select.py` | `docs/results/pose/pose_smooth_sweep_val.md` |
| Body parts / feature subsets | `bash scripts/run_pose_ablation.sh` | `docs/results/pose/pose_ablation.md` |
| Pose-only ST-GCN + stacking | `bash scripts/run_pose_stack.sh` | `docs/results/pose/pose_stack*.md` |
| Distillation | `bash scripts/run_pose_distill.sh` | `docs/results/pose/pose_distill*.md` |
| Error analysis | `python scripts/error_analysis.py --run opt_transformer_motion-depth_ens` | `docs/results/pose/error_analysis.md` |
| Body language timeline, horizons | `python scripts/pose_timeline.py` (after the 10-seed runs) | `docs/results/pose/pose_timeline.md`, `figures/fig_pose_timeline.png` |
| Situation-aware stacking | `python scripts/stack.py --situation standing ...` | `docs/results/pose/pose_situation_significance*.md` |
| Behaviour labels, gate test (exploratory) | code in commit `e664b0c` | `docs/results/pose/pose_aux*.md`, `gate_test*.md` |

All runs use the PAB protocol splits (train set01/02/04, val set05/06, test set03); validation is used only for
early stopping, thresholds and stacking weights.

## Where to find things

- Result tables (copied from `runs/`, which is not in git): `docs/results/pose/`
- Demo videos with skeletons: shared through the team's Hugging Face artifacts (`runs/pose_demos/`); re-create with
  `scripts/render_pose_demos.sh`
- Pipelines: `scripts/run_pose_full.sh`, `run_pose_ablation.sh`, `run_pose_stack.sh`, `run_pose_distill.sh`,
  `run_fair_seeds.sh`, `run_pose_smooth.sh`, `run_pose_smooth_sweep.sh`
- Commands and design: README section "Pose stream (YOLOv8 keypoints)"
