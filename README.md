# CrossWatch

Predict whether a pedestrian will start crossing **1–2 s ahead**, from 0.5 s of dashcam video (PIE dataset).
Everything is PyTorch and runs on CUDA, Apple Silicon (MPS) or CPU.

**Headline (test set, `optimize` branch):** a regularised Transformer on trajectory + ego speed + metric depth
(`opt_transformer_motion-depth`, 3-seed ensemble) reaches **acc 0.884 · F1 0.804 · AUC 0.934 · auc_pab 0.872**,
against PCPA's published 0.86 / 0.77 / – / 0.86 and our PCPA reproduction 0.820 / 0.730 / 0.906 / 0.833.
See [Optimized models: results](#optimized-models-results).

## Quickstart

The environment is managed with [uv](https://docs.astral.sh/uv/) (`curl -LsSf https://astral.sh/uv/install.sh | sh`
or `brew install uv`). Python version is pinned in `.python-version`, dependencies in `pyproject.toml` + `uv.lock`.

```bash
uv sync                               # .venv with the locked packages (uv fetches Python if needed)
bash setup.sh                         # code + annotations + sample index (~2 min, no videos needed)
uv run scripts/smoke_test.py          # whole pipeline on 3 clips (~4 GB download), prints PASSED
```

`uv run scripts/smoke_test.py --synthetic` skips the download and uses fake clips: a plumbing check only, the scores mean nothing.

Full run:

```bash
bash scripts/download_clips.sh        # 53 clips, ~74 GB
uv run scripts/extract_crops.py       # pedestrian crops for PCPA     (~3 GB)
uv run scripts/extract_dinov2.py      # DINOv2 embeddings             (~0.5 GB)
uv run python -m crosswatch.depth     # metric depth from Hugging Face (~100 MB), needed for `depth`
uv run scripts/train_pcpa.py          # baseline, paper recipe (80 epochs)
uv run scripts/train.py --model gru         --name dinov2_gru --seeds 0,1,2
uv run scripts/train.py --model transformer --name dinov2_tf  --seeds 0,1,2
uv run scripts/compare.py --out results.md
uv run scripts/demo.py --runs pcpa,dinov2_gru_s0,dinov2_tf_s0 --video set03/video_0010
```

Optimized models (all input setups × {GRU, Transformer} × 3 seeds, recipe ablations, seed ensembles):

```bash
bash scripts/run_opt.sh               # -> runs/opt_results.md (mean ± std, vs PCPA paper / our PCPA / v1 runs)
                                      #    runs/opt_compare.md (per time-to-event, visible vs occluded)
```

Script docstrings say `python scripts/...`: either prefix with `uv run`, or `source .venv/bin/activate` once and use
plain `python`. Add packages with `uv add <pkg>` (never `pip install`), then commit `pyproject.toml` and `uv.lock`.

## Sharing results with teammates

Trained runs (checkpoints, predictions, metrics, logs, demo videos) and feature caches can be synced through a
**private** Hugging Face repo, so teammates skip the 74 GB download and GPU time:

```bash
uv run hf auth login                                                  # once, write token
uv run scripts/hf_sync.py push --repo <user-or-org>/crosswatch-artifacts --what runs,cache,figures
uv run scripts/hf_sync.py pull --repo <user-or-org>/crosswatch-artifacts --what runs,cache   # teammate
```

Add `dinov2` (embeddings, ~0.5 GB; run the push on the VM where they live) to let teammates retrain the visual models.
Add `pose` (YOLOv8 keypoints, ~13 MB) to train with the `pose` input group without the videos or YOLO.
Reproducibility notes for the report: `docs/reproducibility_notes.md`.

## Data flow

Each box is one module: **bold** = script / module, then what it writes (shapes per sample: 16 observed frames).

```mermaid
flowchart LR
  subgraph RAW["Raw data"]
    A["PIE annotations (XML)<br/>boxes · OBD speed · crossing label · occlusion tags"]
    V["PIE videos (MP4)<br/>53 clips · 1920×1080 · 30 fps"]
    H["HF pie-pedestrian-depth (parquet)<br/>per-pedestrian metric depth + lateral offset"]
    P["PAB OpenPose keypoints (pkl)"]
  end

  A --> S["<b>crosswatch/samples.py</b><br/>samples_split.npz<br/>frames (16) · bbox (16,4) px · speed (16) km/h<br/>occlusion (16) · label 0/1 · tte"]

  S --> CR["<b>extract_crops.py</b><br/>crops112/<br/>one 112×112 crop per (frame, ped)"]
  V --> CR
  S --> DI["<b>extract_dinov2.py</b><br/>dinov2_vits14/<br/>ped, ctx: 768-d per (frame, ped)<br/>scene: 768-d per frame"]
  V --> DI
  S --> DE["<b>crosswatch/depth.py</b><br/>depth_split.npz<br/>raw (16,4): depth, p10, lateral m, valid"]
  H --> DE

  S --> DS["<b>crosswatch/data.py</b><br/>CrossingDataset<br/>dict of input groups, each (16, D)<br/>+ label"]
  DI --> DS
  DE --> DS
  S --> PD["<b>crosswatch/pcpa_data.py</b><br/>crops (16,112,112,3) · pose (16,36)<br/>box (16,4) · speed (16,1) + label"]
  CR --> PD
  P --> PD

  DS --> TR["<b>train.py</b><br/>GRU / Transformer<br/>v1 or --opt recipe"]
  PD --> PC["<b>train_pcpa.py</b><br/>PCPA (C3D + GRUs + attention)"]

  TR --> PR["runs/name/<br/>best.pt · metrics.json<br/>val_preds.csv · test_preds.csv<br/>(one row per sample)"]
  PC --> PR
  PR --> EN["<b>ensemble.py</b><br/>mean logit over seeds<br/>-> runs/name_ens/"]
  EN --> PR
  PR --> SU["<b>summarize.py</b><br/>opt_results.md"]
  PR --> CMP["<b>compare.py</b><br/>results tables"]
  PR --> DEMO["<b>demo.py / demo_compare.py</b><br/>annotated video replay"]
```

1. **Sample index** (`data/cache/samples_{train,val,test}.npz`): every model trains and is tested on these exact samples.
   One sample = one pedestrian, 16 frames (0.53 s) of boxes + ego speed + occlusion tags; label = does this
   pedestrian cross, with the last observed frame 1–2 s before the crossing event.
2. **Video → features**: clips are decoded once, straight from MP4, with no frame extraction. Only frames used by a sample are read.
   - `crops112/`: tight pedestrian crops for PCPA
   - `dinov2_vits14/`: per frame, a pedestrian crop, a 2× context crop and a whole-scene embedding (frozen encoder)
   - `depth_{split}.npz`: per-pedestrian metric depth looked up from the HF parquet (geometry columns only, never its labels)
3. **Models** read the cached features, never the video.
4. **Predictions** all use one CSV format, and `compare.py` / `demo.py` work from those CSVs alone.

## Input groups: what each one means

`train.py --inputs` picks any subset of six groups (`pose`: see [Pose stream](#pose-stream-yolov8-keypoints)). Each is a per-frame vector over the 16 observed frames.
Occlusion tags are loaded but **never fed to a model**; they are only used to split the results into visible/occluded.

```mermaid
flowchart LR
  subgraph MOT["motion (16, 9): where the pedestrian is and how the car moves"]
    direction TB
    M1["box x1, y1, x2, y2<br/>÷ image width / height"]
    M2["box-centre velocity dx, dy<br/>(image fraction per second)"]
    M3["d log(box height) per second<br/>(growing = getting closer)"]
    M4["ego speed (km/h ÷ 30)<br/>+ its change per frame"]
  end
  subgraph DEP["depth (16, 8): metric geometry the box cannot give"]
    direction TB
    D1["log depth · |lateral offset| from camera axis<br/>(≈ distance to the vehicle's path)"]
    D2["closing speed · lateral speed (m/s)<br/>· speed towards the path"]
    D3["log time-to-contact (depth ÷ ego speed)<br/>· log time to reach the path"]
    D4["valid flag (depth found for this frame)"]
  end
  subgraph VIS["ped / ctx / scene (16, 768) each: what things look like (frozen DINOv2 ViT-S/14)"]
    direction TB
    V1["ped: tight pedestrian crop<br/>(pose, orientation, appearance)"]
    V2["ctx: square crop 2× the box<br/>(kerb, crosswalk, nearby people)"]
    V3["scene: whole frame at 448×252<br/>(road layout, traffic, signals)"]
    V4["each = [CLS token, mean patch token]<br/>--opt: PCA to 48 whitened dims, fit on train"]
  end
  MOT --> ENC
  DEP --> ENC
  VIS --> ENC
  ENC["<b>FusionEncoder</b>, per frame and group:<br/>LayerNorm → Linear → GELU → + group embedding<br/>sum over groups → LayerNorm → (16, d_model)"]
  ENC --> T["GRU (last state)<br/>or Transformer (CLS token)"]
  T --> O["logit → P(cross within 1–2 s)"]
```

| group | source | dims | in plain words |
|---|---|---|---|
| `motion` | sample index (annotated boxes + vehicle OBD) | 9 | trajectory of the pedestrian's box in the image and the ego vehicle's speed |
| `depth` | HF `DJPAUL25/pie-pedestrian-depth` (Depth Anything V2-S) | 8 | how far away the pedestrian is in metres, how far from the car's path, and how soon either closes |
| `ped` | DINOv2 on the tight box crop | 768 (48 with PCA) | the pedestrian's appearance: body pose, facing, head turn |
| `ctx` | DINOv2 on a 2× crop around the box | 768 (48 with PCA) | the local surroundings: kerb, crosswalk, other people |
| `scene` | DINOv2 on the whole frame | 768 (48 with PCA) | the global road scene |
| `pose` | YOLOv8m-pose on the annotated box (`scripts/extract_pose.py`) | 70 | head, torso, arm and foot keypoints, their velocities, and 5 intent cues (body orientation, lean, head turn, stride, raised hand) |

PCPA (`train_pcpa.py`) uses its own inputs: crops (16,112,112,3) through C3D, OpenPose (16,36), box (16,4), speed (16,1).

## Setups (input sets) compared

`run_opt.sh` trains each of these with `--opt`, for both GRU and Transformer. Each arrow adds input groups to the
previous setup. Numbers: test `auc` ↑ / `F1` ↑ (higher is better), mean of 3 seeds (GRU | Transformer).

```mermaid
flowchart LR
  M["<b>motion</b><br/>trajectory + ego speed only<br/>GRU .932 / .790 | TF .931 / .797"]
  MD["<b>motion, depth</b><br/>+ metric geometry<br/>GRU .932 / .795 | TF .933 / .799"]
  PM["<b>ped, motion</b><br/>+ pedestrian appearance<br/>GRU .920 / .741 | TF .919 / .748"]
  PCM["<b>ped, ctx, motion</b><br/>+ local context<br/>GRU .922 / .746 | TF .918 / .746"]
  PCMD["<b>ped, ctx, motion, depth</b><br/>GRU .922 / .746 | TF .921 / .739"]
  PCSM["<b>ped, ctx, scene, motion</b><br/>+ whole scene = v1 inputs<br/>GRU .926 / .742 | TF .922 / .745"]
  ALL["<b>ped, ctx, scene, motion, depth</b><br/>everything<br/>GRU .925 / .754 | TF .922 / .735"]
  M -->|"+ depth"| MD
  M -->|"+ ped"| PM
  PM -->|"+ ctx"| PCM
  PCM -->|"+ depth"| PCMD
  PCM -->|"+ scene"| PCSM
  PCSM -->|"+ depth"| ALL
  PCMD -->|"+ scene"| ALL
```

With `--opt`, the model is **late fusion**: a motion-only model plus a gated model on all the chosen groups,
`logit = base(motion) + gate · aux(all groups)`, gate initialised at 0. So every setup above starts out as the motion
model and only uses the extra groups to the extent they lower the training loss. For the `motion` setup `aux` does not exist.

## Models

| Run | What | Input |
|---|---|---|
| `train_pcpa.py` | PCPA as PAB's released code trains it (reproduces the paper) | crops→**mean colour**, pose, box, speed |
| `train_pcpa.py --image-mode crops` | PCPA as the paper describes it | crops, pose, box, speed |
| `train.py --model gru` | matched baseline (v1) | DINOv2 ped / context / scene + motion |
| `train.py --model transformer` | temporal attention (v1) | same as GRU |
| `train.py --opt --inputs …` | regularised recipe (optimize branch), GRU or Transformer | any subset of `ped,ctx,scene,motion,depth` |

v1 ablations: `train.py --inputs ped,motion` (any subset); `bash scripts/run_ablations.sh` runs the standard set for
both models × 3 seeds → `runs/ablations.md`. `depth` data is research-only licensed
([DJPAUL25/pie-pedestrian-depth](https://huggingface.co/datasets/DJPAUL25/pie-pedestrian-depth)), cached by
`uv run python -m crosswatch.depth` (`crosswatch/depth.py`).

### The `--opt` recipe

The v1 DINOv2 models memorise the training set (train loss → 0 by epoch 5). `--opt` turns on, each with its own flag
(explicit flags win over the recipe; without `--opt` the v1 results reproduce exactly):

| part | flag | value | why |
|---|---|---|---|
| PCA on each DINOv2 group (whitened, fit on train) | `--pca` | 48 | fewer dims to memorise |
| group dropout: drop a whole non-motion group per sample | `--group-drop` | 0.3 | no single input to lean on |
| Gaussian noise on non-motion inputs | `--feat-noise` | 0.1 | |
| label smoothing | `--label-smooth` | 0.05 | |
| smaller model, more dropout and weight decay | `--d-model` `--dropout` `--wd` | 64, 0.3, 0.2 | |
| EMA of weights, used for evaluation | `--ema` | 0.99 | |
| late fusion: motion model + gated rest | `--fusion` | `late` | start from the strong motion model |
| checkpoint by validation loss, early stop | `--select` `--patience` `--epochs` | `loss`, 4, 20 | val AUC is noisy |
| decision threshold tuned on validation | `--tune-thr` | max (F1 + bacc) / 2 | saved CSVs are recalibrated so 0.5 = that threshold |

`scripts/ensemble.py` averages the logits of the 3 seeds into `runs/<name>_ens` (threshold re-tuned on validation).

## Optimized models: results

Test set, mean ± std over 3 seeds (full table: `runs/opt_results.md`; breakdowns: `runs/opt_compare.md`).
↑ = higher is better (every metric here lies in 0–1; ± is the spread across seeds, where smaller means more stable).

| run | acc ↑ | F1 ↑ | auc ↑ | auc_pab ↑ | recall@fpr0.1 ↑ |
|---|---|---|---|---|---|
| PCPA paper (PAB WACV'21) | 0.86 | 0.77 | – | 0.86 | – |
| our PCPA (`pcpa`, 1 run) | 0.820 | 0.730 | 0.906 | 0.833 | 0.785 |
| v1 `dinov2_gru` (ped, ctx, scene, motion) | 0.837 ± 0.003 | 0.691 ± 0.027 | 0.898 ± 0.003 | 0.781 ± 0.025 | 0.711 ± 0.011 |
| v1 `dinov2_tf` (ped, ctx, scene, motion) | 0.851 ± 0.008 | 0.751 ± 0.022 | 0.899 ± 0.016 | 0.835 ± 0.021 | 0.731 ± 0.045 |
| opt GRU, ped, ctx, scene, motion | 0.819 ± 0.013 | 0.742 ± 0.012 | 0.926 ± 0.003 | 0.851 ± 0.006 | 0.764 ± 0.007 |
| opt TF, ped, ctx, scene, motion | 0.823 ± 0.007 | 0.745 ± 0.009 | 0.922 ± 0.007 | 0.852 ± 0.007 | 0.729 ± 0.034 |
| opt GRU, motion | 0.880 ± 0.002 | 0.790 ± 0.001 | 0.932 ± 0.001 | 0.856 ± 0.001 | 0.820 ± 0.004 |
| opt TF, motion | 0.877 ± 0.006 | 0.797 ± 0.005 | 0.931 ± 0.004 | 0.870 ± 0.004 | 0.825 ± 0.015 |
| opt GRU, motion, depth | 0.883 ± 0.002 | 0.795 ± 0.003 | 0.932 ± 0.001 | 0.860 ± 0.004 | 0.828 ± 0.003 |
| opt TF, motion, depth | 0.882 ± 0.002 | 0.799 ± 0.005 | 0.933 ± 0.002 | 0.867 ± 0.006 | 0.835 ± 0.006 |
| **opt TF, motion, depth, seed ensemble** | **0.884** | **0.804** | **0.934** | **0.872** | **0.845** |

Recipe ablations (GRU, all five groups, one part of `--opt` switched off at a time):

| variant | acc ↑ | F1 ↑ | auc ↑ | auc_pab ↑ |
|---|---|---|---|---|
| full `--opt` | 0.834 ± 0.010 | 0.754 ± 0.010 | 0.925 ± 0.006 | 0.855 ± 0.004 |
| early fusion (`--fusion early`) | 0.678 ± 0.084 | 0.627 ± 0.054 | 0.892 ± 0.004 | 0.757 ± 0.053 |
| no group dropout / noise | 0.810 ± 0.012 | 0.731 ± 0.012 | 0.917 ± 0.006 | 0.842 ± 0.009 |
| no PCA (`--pca 0`) | 0.847 ± 0.010 | 0.771 ± 0.011 | 0.930 ± 0.003 | 0.866 ± 0.006 |
| select by val AUC (`--select auc --patience 8`) | 0.836 ± 0.011 | 0.756 ± 0.010 | 0.924 ± 0.006 | 0.856 ± 0.005 |

What the numbers say:

- **The recipe fixes the v1 overfitting.** Same inputs as v1 (ped, ctx, scene, motion): AUC 0.898 → 0.926 (GRU) and
  0.899 → 0.922 (Transformer); auc_pab 0.781 → 0.851 for the GRU.
- **Motion alone is the best setup.** Box trajectory + ego speed beats our PCPA on every metric, and the PCPA paper on acc and F1 (auc_pab: TF 0.870 vs 0.86, GRU 0.856). Adding any DINOv2 group
  lowers F1 (≈ 0.79 → 0.74–0.75) and AUC slightly: the visual models predict "cross" more often (higher recall,
  lower precision, see `runs/opt_compare.md`).
- **Depth helps a little** on top of motion (F1 +0.002 to +0.005, recall@fpr0.1 +0.008 to +0.010), about one std.
- **Late fusion is essential**: early fusion on all groups collapses (auc_pab 0.757). Group dropout helps (+0.013 auc_pab).
  PCA does *not* help on the full input set: without it, auc_pab is 0.866 instead of 0.855.
- Gains hold at every horizon: ensemble AUC at 1.0–1.3 s / 1.3–1.7 s / 1.7–2 s before crossing is
  0.947 / 0.939 / 0.916 (opt TF motion+depth) vs 0.913 / 0.905 / 0.900 (our PCPA), and occluded-sample AUC rises
  from 0.880 to 0.921.

## Pose stream (YOLOv8 keypoints)

An optional sixth input group, `pose`, and models built on it. Results summary:
[`docs/pose_summary.md`](docs/pose_summary.md). Nothing here changes the existing models: the
`opt_*` runs reproduce bit-for-bit (same seed, same machine) with and without this code, and every pose option is
off unless asked for.

```bash
uv run scripts/hf_sync.py pull --repo g3a/crosswatch-artifacts --what cache,pose    # keypoints, no videos needed
# or extract them yourself (needs the clips; ~40 min on an M-series Mac):
uv run scripts/smoke_test_pose.py                 # 3 clips end to end first: unit checks, extraction, training
uv run scripts/extract_pose.py                    # -> data/cache/pose_yolov8m-pose/<set>_<video>.npz

uv run scripts/train.py --model transformer --opt --inputs motion,depth,pose --seeds 0,1,2 --name my_pose_run
CW_POSE_FEATS=feet uv run scripts/train.py ...    # feature subsets: xy, present, vel, intent, head, torso, arms, feet
CW_POSE_SMOOTH=swap+fill+sg uv run scripts/train.py ...   # temporal clean-up: L/R swap fix, gap fill, smoothing
uv run scripts/train.py --model stgcn --inputs pose --opt --fusion early --group-drop 0 --seeds 0,1,2 --name pose_only_stgcn
uv run scripts/stack.py --runs opt_transformer_motion-depth_ens,pose_only_stgcn_ens --name stack_md+stgcn
uv run scripts/bootstrap_compare.py --base opt_transformer_motion-depth_ens --runs stack_md+stgcn
uv run scripts/demo_compare.py --pose --video set03/video_0010 --start 12040 --seconds 16 --slow 1.5 --runs ...
```

- **Extraction** (`scripts/extract_pose.py`, `crosswatch/pose_overlay.py`): YOLOv8m-pose runs top-down on a crop
  around each *annotated* PIE box and keeps the detection that overlaps it most, so keypoints always belong to the
  labelled pedestrian. A pose is found in 89–94% of sample frames; pedestrians under 80 px tall are the weak spot.
- **Features** (`crosswatch/pose.py`): 13 joints (nose, shoulders, elbows, wrists, hips, knees, ankles) x (x, y,
  present, vx, vy) normalised to the box, plus orientation, lean, head yaw, stride and wrist raise = 70 dims.
  Optional temporal clean-up (`CW_POSE_SMOOTH`, off by default): YOLOv8 runs per frame, so raw joints jitter by
  ~2 px; fixing left/right swaps, filling short gaps and Savitzky–Golay smoothing halve it.
- **Models**: `pose` as a fusion input (late fusion, like `depth`); a pose-only ST-GCN (`crosswatch/pose_models.py`,
  `--model stgcn`); stacking on saved predictions (`scripts/stack.py`, fit on val only); knowledge distillation into a
  pose-free student (`scripts/teacher_soft_labels.py`, `train.py --teacher ... --kd-alpha ...`).
- **Pipelines**: `scripts/run_pose_full.sh` (download + extract + main comparison), `run_pose_ablation.sh`,
  `run_pose_stack.sh`, `run_pose_distill.sh`, `run_fair_seeds.sh`, `run_pose_smooth.sh`, `run_pose_smooth_sweep.sh`.
  Significance: pedestrian-level paired bootstrap (`scripts/bootstrap_compare.py`, 636 test pedestrians, 2000
  resamples; `name_s*` averages over seeds, each at its own threshold). Error breakdown: `scripts/error_analysis.py`.

Main comparison (test set, 10 seeds per configuration, same machine and code; seed mean with spread, and the 10-seed
ensemble):

| inputs | acc ↑ (spread) | F1 ↑ | auc ↑ | ensemble acc / F1 / auc ↑ |
|---|---|---|---|---|
| motion | 0.873 (± 0.014) | 0.790 | 0.930 | 0.881 / 0.803 / 0.932 |
| motion + pose | 0.875 (± 0.008) | 0.791 | 0.932 | 0.878 / 0.793 / 0.934 |
| motion + depth | 0.880 (± 0.005) | 0.797 | 0.931 | 0.882 / 0.801 / 0.933 |
| motion + depth + pose | 0.876 (± 0.013) | 0.792 | 0.930 | **0.885** / 0.802 / 0.934 |
| motion + pose, cleaned keypoints | 0.876 (± 0.010) | 0.793 | **0.934** | 0.879 / 0.794 / **0.936** |
| motion + depth + pose, cleaned keypoints | **0.880 (± 0.004)** | 0.796 | 0.932 | 0.883 / 0.802 / 0.935 |

Pose-specific models (3-seed ensembles; Δ vs `opt_transformer_motion-depth_ens`):

| model | acc ↑ | F1 ↑ | auc ↑ | AP ↑ | note |
|---|---|---|---|---|---|
| opt TF motion+depth (best model) | 0.884 | 0.804 | 0.934 | 0.834 | reference |
| + `pose` input, feet only | 0.885 | 0.805 | 0.936 | 0.841 | most informative body part |
| pose-only ST-GCN | 0.547 | 0.484 | 0.660 | 0.424 | pose as a standalone cue |
| pose-only ST-GCN + behaviour labels (exploratory, commit `e664b0c`) | 0.396 | 0.464 | 0.668 | 0.450 | recognises looking (val AUC 0.79), walking (0.78) |
| stack: best model + ST-GCN | 0.886 | 0.806 | 0.935 | **0.852** | AP +0.018; +0.018 vs a pose-free stack (p 0.01) |
| distilled student, motion+depth only, single model | 0.885 | 0.804 | 0.933 | 0.833 | ensemble accuracy at 1/3 the cost, no YOLO |

- Pose gives more consistent training (half the seed spread of motion only), better ranking (AUC +0.002 with
  motion, p = 0.03; AP +0.018 when stacked) and recognisable behaviour cues; feet (knees, ankles, stride) are the most
  informative body part. Accuracy and F1 stay within noise of motion + depth, which already carries most of the
  1–2 s crossing intent; with depth present, single models with pose vary more across seeds (± 0.013 vs ± 0.005),
  and the 10-seed ensemble with pose has the highest accuracy (0.885).
- Temporally cleaned keypoints (`scripts/pose_jitter.py`, `run_pose_smooth.sh`) improve the full motion + depth + pose
  model by +0.004 accuracy and F1 (p < 0.05): it then matches motion + depth (0.880) with the smallest seed spread of
  all (± 0.004), and pose's AUC gain over motion doubles to +0.004 (p < 0.01). Stronger smoothing (window 7, Kalman) and feet-only
  variants did not beat this light filter on validation (`run_pose_smooth_sweep.sh`).
- Depth gives single models +0.007 accuracy and F1 over motion only (p < 0.05) and the narrowest seed spread; an
  exploratory late-fusion gate test (commit `e664b0c`) supports the recipe's gate starting at 0.
- Distillation compresses the ensemble into one model (~1.6 ms vs ~5 ms) at the same accuracy; the pose model's extra
  ranking information stays with the pose model, which costs YOLO at inference (~27 ms per pedestrian per frame).
- Body language (`scripts/pose_timeline.py`, `figures/fig_pose_timeline.png`): crossers mostly wait at the kerb
  while non-crossers walk past, so trajectory separates them strongly; crossers' legs start moving before their box
  does (leg-motion AUC 0.48 at 2.4 s → 0.55 at 1.1 s before the event).
- Most of the best model's errors are standing pedestrians near the car, the natural target for future pose work.
- Summary and full tables: [`docs/pose_summary.md`](docs/pose_summary.md) and
  [`docs/results/pose/`](docs/results/pose/). Demo videos with skeletons: `runs/pose_demos/` (Hugging Face
  artifacts; `scripts/render_pose_demos.sh` re-creates them).

## Protocol (PedestrianActionBenchmark, WACV 2021)

16 observed frames · last one 30–60 frames (1–2 s) before the crossing event · windows every 6 frames ·
train set01/02/04, val set05/06, test set03 (split by recording, so no pedestrian appears in two splits) ·
4,770 / 1,332 / 3,816 samples. PCPA reference: accuracy 0.86, AUC 0.86, F1 0.77.

## Good to know

- **PCPA port is verified** against PAB's Keras model: identical parameter count (31,165,953), outputs equal to within 1e-7
  with copied weights (`reference/check_pcpa_port.py`; archived TensorFlow check, not part of the run).
- **PAB's released PCPA never sees the crops.** Its data generator averages each crop to a single colour before
  C3D. `--image-mode released` reproduces this so you can match the paper; `crops` is the version the paper describes.
- **Two AUCs**: `auc` is standard ROC-AUC; `auc_pab` is computed on rounded predictions, as PAB does. Use `auc_pab` to compare with
  papers and `auc` for your own analysis.
- **Seeds matter**: the test set has 636 pedestrians, so report mean ± std over 3 seeds.
- **Thresholds**: `--opt` runs save probabilities shifted so that 0.5 is the validation-tuned threshold; AUC is unchanged.
- **PCPA time**: run `uv run scripts/train_pcpa.py --epochs 1`, then multiply by 80.
- `tests/check_samples.py` checks the sample index against PAB's own windowing code.
- `reference/` is the original TensorFlow PAB code, **kept as a record only and never run**. Don't install TensorFlow.
- Running on a GCP GPU VM from VS Code: see [GCP.md](GCP.md).
