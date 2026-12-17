# CrossWatch

Predict whether a pedestrian will start crossing **1–2 s ahead**, from 0.5 s of dashcam video (PIE dataset).
Everything is PyTorch and runs on CUDA, Apple Silicon (MPS) or CPU.

## Overview

**Problem.** A driver-assistance system has to know a pedestrian will step onto the road *before* they do. CrossWatch
looks at a pedestrian for 0.5 s (16 frames at 30 fps) of dashcam video and predicts whether they will start crossing
1–2 s after the last observed frame. Data and protocol: the PIE dataset with the PedestrianActionBenchmark (PAB,
WACV 2021) splits and windowing, so results compare directly with PCPA and the other published baselines.

**Approach.**

1. **Baseline:** a verified PyTorch port of PCPA (C3D on crops + pose + box + speed), trained with the paper recipe.
2. **Inputs as feature groups,** each a per-frame vector over the 16 frames: `motion` (box trajectory + ego speed),
   `depth` (metric distance to the pedestrian and to the car's path), `ped` / `ctx` / `scene` (frozen DINOv2
   appearance embeddings) and scene context from PIE annotations (`traffic` lights / crosswalks / signs / nearby road
   users, `ego`, `pdm`).
3. **Model:** a small GRU or Transformer over the fused groups, trained with a regularisation recipe (`--opt`):
   late fusion (a motion-only model plus a gated stream for everything else), group dropout, EMA, early stopping on
   validation loss and a validation-tuned threshold.
4. **Evaluation:** every model writes one prediction CSV per split and is scored by the same code (`crosswatch/metrics.py`),
   with 3 seeds, seed ensembles, and breakdowns by time-to-event, occlusion and ego state.

**Findings.** Trajectory + ego speed with the regularised recipe already beats PCPA; DINOv2 appearance features
overfit and do not help; metric depth helps a little; scene context (above all traffic lights while the ego car is
stopped) gives the largest gain, to **acc 0.900 / F1 0.830** vs PCPA's 0.86 / 0.77.

**Repository layout.**

| path | contents |
|---|---|
| `crosswatch/` | library: config and protocol, sample index, features (context, depth, video), datasets, models, PCPA port, metrics |
| `scripts/` | command-line steps: feature extraction, training, ensembles, comparison tables, figures, demo videos, cloud runs |
| `notebooks/crosswatch_end_to_end.ipynb` | the whole pipeline run end to end, with results and plots |
| `tests/` | `check_samples.py`: our sample index equals PAB's windowing |
| `docs/`, `results.md`, `figures/` | result tables, reproducibility notes, report figures |
| `demo/` | preview clips of the models on PIE test videos |
| `reference/` | original PAB TensorFlow code, kept as a record only (never run) |
| `metric_depth_network/` | git submodule: the depth network behind the HF depth dataset |

**Headline (test set):** adding scene context (traffic lights, crosswalks, signs, nearby road users) to the
regularised Transformer on trajectory + ego speed + metric depth reaches **acc 0.900 · F1 0.830 · AUC 0.951 ·
auc_pab 0.890** (`cloud_final`, 3-seed ensemble), up from 0.884 / 0.804 / 0.934 / 0.872 without context, against
PCPA's published 0.86 / 0.77 / – / 0.86 and our PCPA reproduction 0.820 / 0.730 / 0.906 / 0.833.
See [Scene context: results](#scene-context-results) and [Optimized models: results](#optimized-models-results).

## See it in action

Three real PIE test clips (set03) where the ego car is stopped at a light. Trajectory alone can't tell who will
cross there; the full model also reads the traffic context. Each panel shows one model: green ✓ = right,
red ✗ = wrong, dashed = not predicted yet. The header counts correct predictions so far in the clip.
Top-left is the ground truth (orange = will cross, blue = won't).

**A crowd crosses at the light.** `video_0015`, frames 2950–3310: full model **35/45** correct, vs 19/45 without
context and 9/45 for PCPA.

![A crowd crossing in front of the stopped car](demo/previews/stopped_crowd_crossing.gif)

<table><tr>
<td width="50%"><b>Waiting at the light, no false alarm.</b> <code>video_0010</code>, frames 6400–6700:
full model <b>26/32</b>, vs 9/32 without context and 8/32 for PCPA.<br>
<img src="demo/previews/stopped_waiting_at_light.gif" alt="Pedestrians waiting at a light"></td>
<td width="50%"><b>A waiting pedestrian at the kerb.</b> <code>video_0015</code>, frames 6560–6800:
full model <b>18/18</b>, vs 0/18 for both other models.<br>
<img src="demo/previews/stopped_waiting_occluded.gif" alt="A pedestrian waiting at the kerb"></td>
</tr></table>

These clips were picked to show the gain. Over the whole test set, the full model is right on 0.886 of
stopped-car predictions, vs 0.825 without context
([Scene context: results](#scene-context-results)). Sharper MP4 versions are in
[`demo/previews/`](demo/previews/). To re-render one:
`uv run scripts/demo_compare.py --video set03/video_0015 --start 2950 --seconds 12 --runs pcpa,cloud_motion-depth_ens,cloud_final_ens --labels "PCPA (baseline),Ours w/o context,Ours (full model)" --panel-width 640`.

## Environment setup

**Prerequisites**

| what | needed for | notes |
|---|---|---|
| [uv](https://docs.astral.sh/uv/) | everything | `curl -LsSf https://astral.sh/uv/install.sh \| sh` or `brew install uv` |
| git, unzip, bash | `setup.sh` | clones PIE / PAB code, unzips annotations |
| Python 3.14 | everything | pinned in `.python-version`; `uv sync` downloads it if missing |
| GPU (CUDA or Apple MPS) | optional | everything runs on CPU; the final model trains in ~1 min per seed on a laptop CPU |
| ffmpeg | optional | only for `smoke_test.py --synthetic` |
| disk | ~1 GB without videos | +74 GB for the PIE videos (PCPA, DINOv2 and demo videos only) |

Network access to github.com (code, annotations) and pypi.org is required; huggingface.co is used for the depth
features and the DINOv2 / PIE video steps need their own hosts.

**Install and set up**

```bash
git clone --recurse-submodules https://github.com/OGaCu/crosswatch.git && cd crosswatch
uv sync                               # .venv with the locked packages (uv fetches Python 3.14 if needed)
bash setup.sh                         # code + annotations + sample index (~2 min, no videos needed)
```

Dependencies live in `pyproject.toml` + `uv.lock` (PyTorch, NumPy, pandas, scikit-learn, OpenCV, Hugging Face hub;
Jupyter is a dev dependency). Add packages with `uv add <pkg>` (never `pip install`) and commit both files.
`setup.sh` should end with `train: 4770 samples ... val: 1332 ... test: 3816`, the PAB sample counts.

**Run it end to end**

The notebook [`notebooks/crosswatch_end_to_end.ipynb`](notebooks/crosswatch_end_to_end.ipynb) runs the whole
pipeline without the videos: environment check → setup → scene context (+ depth when Hugging Face is reachable) →
trajectory-only baseline and the final model, 3 seeds each → seed ensembles → comparison with PCPA → breakdown plots →
inference from a saved checkpoint. It is committed with its outputs (a CPU-only run on 4 cores, about 5 minutes).

```bash
uv run --with jupyterlab jupyter lab notebooks/crosswatch_end_to_end.ipynb       # interactive
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/crosswatch_end_to_end.ipynb   # headless
```

The same final model from the command line:

```bash
uv run python -m crosswatch.depth     # metric depth from Hugging Face (~100 MB)
uv run python -m crosswatch.context   # scene context from the annotations (~20 s)
uv run scripts/train.py --model transformer --opt --seeds 0,1,2 --name final \
  --inputs motion,depth,traffic,pdm --traj-aux 0.5
uv run scripts/ensemble.py --prefix final && uv run scripts/compare.py --runs final_ens
```

**Video pipeline check** (PCPA, DINOv2, demo video):

```bash
uv run scripts/smoke_test.py          # whole pipeline on 3 clips (~4 GB download), prints PASSED
```

`uv run scripts/smoke_test.py --synthetic` skips the download and uses fake clips: a plumbing check only, the scores mean nothing.

Full run with the videos:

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

`train.py --inputs` picks any subset of five groups. Each is a per-frame vector over the 16 observed frames.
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

## Scene context: results

38% of the motion + depth model's errors are pedestrians standing near the ego car while it waits, where the box
trajectory says nothing. `crosswatch/context.py` adds three input groups from PIE's own annotations (observed
frames only): `traffic` (traffic-light and pedestrian-signal state, crosswalk distance, signs, vehicles, nearby
pedestrians, red-minus-green gated by "ego stopped"), `ego` (IMU, heading and GPS-speed change) and `pdm`
(GTransPDM-style box position relative to the centre line). `--traj-aux 0.5` adds a training-only head that
predicts the next 1 s of pedestrian offsets and ego speed.

```bash
uv run python -m crosswatch.context                     # -> data/cache/context_{split}.npz (~20 s)
uv run scripts/train.py --model transformer --opt --seeds 0,1,2 --name final \
  --inputs motion,depth,traffic,pdm --traj-aux 0.5
bash scripts/run_context_cloud.sh                       # all rows below + timing -> runs/context_cloud.md
```

Cloud L4, seeds 0,1,2. The motion + depth rerun matches `opt_transformer_motion-depth` exactly. Ensemble on test;
Δ = pedestrian bootstrap 95% CI vs motion + depth.

| inputs | acc ↑ | F1 ↑ | AUC ↑ | ΔF1 | ms / prediction ↓ |
|---|---|---|---|---|---|
| motion, depth | 0.884 | 0.804 | 0.934 | – | 7.5 |
| + traffic | 0.898 | **0.832** | 0.950 | +0.028 [+0.005, +0.051] | |
| + traffic, `--traj-aux 0.5` | 0.896 | 0.823 | 0.949 | +0.019 [−0.002, +0.041] | |
| **+ traffic, pdm, `--traj-aux 0.5`** | **0.900** | 0.830 | 0.951 | +0.026 [+0.002, +0.052] | 8.6 |
| + traffic, ego, pdm, `--traj-aux 0.5` | 0.892 | 0.825 | **0.952** | +0.021 [+0.002, +0.043] | 9.0 |

- **Traffic gives the robust gain.** Accuracy on stopped-ego samples rises 0.825 → 0.876–0.886, and missed crossings
  fall from 168 to 109–150. A red light is visible for 43% of crossers vs 6% of non-crossers (train).
- **Trajectory aux, pdm and ego** each change scores within seed noise. Traffic in the ungated base stream
  (`--base motion,traffic`) did not help (laptop ablation: `docs/results/context_results.md`).
- **Cost:** +1 ms per prediction (3-model ensemble, batch 1, `scripts/time_context.py`) and +0.44 ms of CPU to
  build the features; parameters +5%.
- **Caveat:** traffic objects and IMU are PIE ground-truth annotations, like the boxes the benchmark uses. A deployed
  system would need a traffic-light detector and a state classifier (not timed here).

Full tables: `docs/results/context_cloud.md` (cloud) and `docs/results/context_results.md` (laptop, 5 seeds).

## Pose estimation (unmerged branch)

We also tried body pose as an input. The code, runs and full results are on the
[`feature/pose-estimation`](https://github.com/OGaCu/crosswatch/tree/feature/pose-estimation) branch; start with
[`docs/pose_summary.md`](https://github.com/OGaCu/crosswatch/blob/feature/pose-estimation/docs/pose_summary.md).
YOLOv8m-pose runs on each annotated pedestrian box (skeleton found in 89–94% of frames, vs ~40% for PAB's OpenPose
files), the keypoints are cleaned over the 16 observed frames, and a `pose` group (70 values per frame) enters the
gated stream like `depth`.

Ablation: Transformer, `--opt`, 10 seeds per row, test set, cleaned keypoints. Run on a laptop GPU before the scene
context work, so the motion + depth row differs slightly from the cloud table above.

| inputs | acc ↑ (seed std) | F1 ↑ | AUC ↑ | 10-seed ensemble acc ↑ |
|---|---|---|---|---|
| motion | 0.873 (0.014) | 0.790 | 0.930 | 0.881 |
| motion, pose | 0.876 (0.010) | 0.793 | 0.934 | 0.879 |
| motion, depth | 0.880 (0.005) | 0.797 | 0.931 | 0.882 |
| motion, depth, pose | 0.880 (0.004) | 0.796 | 0.932 | 0.883 |

- **No accuracy gain.** With motion + depth, pose gives the same accuracy (0.880, pedestrian bootstrap p = 0.69).
  Pose slightly improves ranking on motion alone (AUC +0.004, p < 0.01) and makes seeds a little more consistent.
  A separate pose-only ST-GCN stacked on top raises AP 0.834 → 0.852, +0.018 over a pose-free stacking control
  (p = 0.01), but not accuracy or F1.
- **Not worth the cost.** YOLOv8m adds ~27 ms per pedestrian per frame (laptop GPU) on top of the crossing model,
  and `ultralytics` would change everyone's environment.
- **Why it is not merged.** It does not change the decisions, so the final model (`cloud_final`) does not use it and
  `main` stays exactly the code behind the results above. Pose was not retested together with the scene context.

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
