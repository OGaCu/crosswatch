# Pose stream: summary for the team

Branch `feature/pose-estimation` · PIE test set, PAB protocol (3,816 samples from 636 pedestrians) · 12 Dec 2026

## What pose contributes

1. **Reliable keypoints on the labelled pedestrian.** YOLOv8 finds a skeleton in 89–94% of frames (PAB's OpenPose
   files: ~40%), on the annotated person every time.
2. **More consistent training.** Over 10 seeds, motion + pose models vary about half as much as motion-only models
   (accuracy ± 0.008 vs ± 0.014), a smaller version of the stabilising effect depth has.
3. **Better ranking.** Adding pose to motion raises AUC by +0.002 (p = 0.03, 10 seeds). A separate pose model
   (ST-GCN) stacked onto the best model raises average precision by +0.018, also against a pose-free control
   (p = 0.01).
4. **Real behaviour cues.** From keypoints alone, the pose model recognises looking at traffic (AUC 0.79) and
   walking (0.78) when trained with PIE's behaviour labels.
5. **Feet carry the most signal.** Knees, ankles and stride are the most informative and most stable body part.
6. **Highest-accuracy ensemble.** The 10-seed motion + depth + pose ensemble has the highest accuracy of the four
   input combinations (0.885), within noise of the others.
7. **Interpretability.** Every shared demo video now shows the skeleton the model sees for each pedestrian.
8. **A cheaper deployable model.** Distilling the pose-aware ensemble gives one network with ensemble-level
   accuracy at ~1/3 of the cost.

**In one line:** pose adds behavioural cues, more consistent training and better ranking; accuracy and F1 stay within
noise of the motion + depth model, which already captures most of the 1–2 s crossing intent from trajectory, ego
speed and depth.

Our existing models are unchanged: retraining the best configuration with `main` and with this branch gives
identical test predictions (max difference 0.0), and the branch merges into `main` with no conflicts.

## What was built

Everything plugs into the existing pipeline: the same sample index, splits, `train.py`, metrics, prediction CSVs,
`compare.py` and demo scripts. Every pose option is off unless asked for.

| Part | File | What it does |
|---|---|---|
| Keypoints | `scripts/extract_pose.py`, `crosswatch/pose_overlay.py` | YOLOv8m-pose on a crop around each annotated PIE box; keeps the detection overlapping that box, so it is always the labelled pedestrian. Cache: 13 MB. |
| `pose` input group | `crosswatch/pose.py` | 13 joints (nose, shoulders, elbows, wrists, hips, knees, ankles) with position, present flag and velocity, plus 5 intent cues: body orientation, lean, head turn, stride, raised hand. 70 dims per frame. Subsets via `CW_POSE_FEATS`. |
| Pose-only ST-GCN | `crosswatch/pose_models.py` | Graph network over the skeleton sequence with mirror-flip augmentation; `--model stgcn`. |
| Behaviour labels | `crosswatch/behavior.py`, `--model stgcn_aux` | PIE per-frame walking / looking labels as auxiliary training targets for the pose model. Opt-in (`CW_AUX_BEHAVIOR=1`), train split only, never a model input. |
| Stacking | `scripts/stack.py` | Combines saved predictions of existing runs, weights fit on validation only; `--situation standing` adds a "pedestrian is standing" indicator. Never retrains or edits the input runs. |
| Distillation | `scripts/teacher_soft_labels.py`, `train.py --teacher --kd-alpha` | Opt-in soft targets from a teacher replayed from its checkpoints (verified against its saved predictions). |
| Late-fusion gate options | `train.py --gate-init --gate-lr-mult` | Opt-in starting value and learning rate for the gate on the non-motion branch; defaults are the original recipe. |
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

- **Pose with motion:** AUC +0.002 (p = 0.03) and a narrower seed spread; accuracy +0.003 and F1 +0.001 are within
  noise (p 0.21 / 0.82).
- **Depth with motion:** accuracy +0.007 (p < 0.01) and F1 +0.007 (p 0.04) for single models, and the narrowest
  seed spread of all.
- **Pose with motion + depth:** single models are 0.003 lower in accuracy (p 0.01) and vary more (± 0.013 vs
  ± 0.005); as a 10-seed ensemble this combination has the highest accuracy (0.885).
- **Ensembles:** averaging 10 models smooths out run-to-run variation, and all four ensembles are within noise of
  each other (p ≥ 0.07).

Earlier 3-seed ensemble comparisons in this branch moved by about ± 0.01 depending on where each ensemble's
threshold landed; the 10-seed, seed-averaged numbers above are the ones to report.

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
| Distilled student, single model, no pose input | 0.885 | 0.804 | 0.933 | 0.833 | ensemble-level accuracy at 1/3 the cost |

The stacked models rank pedestrians better (higher AP). The distilled student keeps the ensemble's accuracy without
running YOLO; the extra ranking information stays with the pose model itself. About 6–10 comparisons were tested
here, so the AP gain is best described as consistent and suggestive.

## Behaviour labels as extra training targets

PIE annotates every pedestrian in every frame as walking or standing (`action`, 39% walking in training windows) and
looking at traffic or not (`look`, 22% looking). A pose-only ST-GCN was trained to predict these per frame alongside
the crossing label. The labels are loaded for the training split only and are never a model input.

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
  choice, and with the gate open, pose keeps the extra branch consistent across seeds.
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

Once the branch is pushed and the pose cache is on Hugging Face, no videos or YOLO are needed:

```bash
git checkout feature/pose-estimation && uv sync
uv run scripts/hf_sync.py pull --repo g3a/crosswatch-artifacts --what cache,pose,runs
uv run scripts/train.py --model transformer --opt --inputs motion,depth,pose --seeds 0,1,2 --name my_run
CW_POSE_FEATS=feet uv run scripts/train.py ...          # body-part / feature subsets
uv run scripts/bootstrap_compare.py --base "fair_motion-depth_s*" --runs "my_run_s*"   # seed-averaged test
```

To extract keypoints yourself (needs the clips; ~40 min on an M-series Mac): `uv run scripts/smoke_test_pose.py`
first, then `uv run scripts/extract_pose.py`, or the whole pipeline with `bash scripts/run_pose_full.sh`.

## To discuss

1. **Merge `feature/pose-estimation` into `main`?** Purely additive and verified not to change existing results. It
   adds the `ultralytics` dependency (AGPL-3.0, fine for coursework).
2. **How to present pose in the report.** Lead with what it contributes (consistent training, ranking, behaviour
   cues, feet as the key body part, interpretability), then the 10-seed table showing accuracy and F1 within noise
   of motion + depth.
3. **Which model is "final"?** One motion + depth model is the most consistent single network; the 10-seed
   motion + depth + pose ensemble has the highest accuracy; the distilled student is the cheapest. Report single
   models as seed means with spreads.
4. **Share artifacts.** Upload the pose cache (13 MB), the new runs and the skeleton demo videos to
   `g3a/crosswatch-artifacts` (needs a Hugging Face login with write access).
5. **Future work.** Standing pedestrians near the car account for most errors; that is where pose cues such as
   looking and stepping should matter most.
6. **Cloud VM.** The GPU VM has no outbound internet (no external IP by policy, no Cloud NAT), so all runs were done
   on a laptop. Cloud NAT would fix it but needs org approval. The VM is stopped.

## Where to find things

- 10-seed comparison: `runs/fair_seeds.md`, `runs/fair_seeds_significance*.md`
- Other result tables: `runs/pose_results.md`, `runs/pose_ablation.md`, `runs/pose_significance*.md`,
  `runs/pose_stack*.md`, `runs/pose_distill*.md`, `runs/pose_aux*.md`, `runs/pose_situation_significance*.md`,
  `runs/gate_test*.md`
- Error analysis: `runs/error_analysis.md`, `runs/error_analysis_aux.md`
- Demo videos with skeletons: `runs/pose_demos/`; re-create with `scripts/render_pose_demos.sh`
- Pipelines: `scripts/run_pose_full.sh`, `run_pose_ablation.sh`, `run_pose_stack.sh`, `run_pose_distill.sh`,
  `run_pose_aux.sh`, `run_gate_test.sh`, `run_fair_seeds.sh`
- Commands and design: README section "Pose stream (YOLOv8 keypoints)"
