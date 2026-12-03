# CrossWatch

Predict whether a pedestrian will start crossing **1–2 s ahead**, from 0.5 s of dashcam video (PIE dataset).
Everything is PyTorch and runs on CUDA, Apple Silicon (MPS) or CPU.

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
uv run scripts/train_pcpa.py          # baseline, paper recipe (80 epochs)
uv run scripts/train.py --model gru         --name dinov2_gru --seeds 0,1,2
uv run scripts/train.py --model transformer --name dinov2_tf  --seeds 0,1,2
uv run scripts/compare.py --out results.md
uv run scripts/demo.py --runs pcpa,dinov2_gru_s0,dinov2_tf_s0 --video set03/video_0010
```

Script docstrings say `python scripts/...`: either prefix with `uv run`, or `source .venv/bin/activate` once and use
plain `python`. Add packages with `uv add <pkg>` (never `pip install`), then commit `pyproject.toml` and `uv.lock`.

### Optimized models (`optimize` branch)

The v1 DINOv2 models memorise the training set (train loss → 0 by epoch 5). `train.py --opt` adds a regularised
recipe: PCA-compressed DINOv2 (48 dims), group dropout + feature noise, label smoothing, a smaller model, EMA weights,
late fusion (motion model + gated visual/depth model, gate starts at 0), checkpoint by validation loss with early
stopping, and a decision threshold tuned on validation. `depth` uses physical features (time-to-contact, distance to
the vehicle's path, speed towards it). Every part has its own flag; without `--opt` the v1 results reproduce exactly.

```bash
bash scripts/run_opt.sh               # 7 input sets x {GRU, Transformer} + 4 recipe ablations, 3 seeds, ensembles
                                      # -> runs/opt_results.md (vs PCPA paper, our PCPA, v1 runs), runs/opt_compare.md
```

## Data flow

```mermaid
flowchart LR
  A[PIE annotations<br/>XML] --> S[samples.py<br/>sample index]
  V[PIE videos<br/>MP4] --> CR[extract_crops.py<br/>112px crops]
  V --> DI[extract_dinov2.py<br/>DINOv2 embeddings]
  S --> CR & DI
  P[PAB OpenPose<br/>keypoints] --> PC
  CR --> PC[train_pcpa.py<br/>PCPA]
  DI --> TR[train.py<br/>GRU / Transformer]
  S --> PC & TR
  PC --> PR[test_preds.csv<br/>one row per test sample]
  TR --> PR
  PR --> CMP[compare.py<br/>results table]
  PR --> DEMO[demo.py<br/>video replay]
```

1. **Sample index** (`data/cache/samples_{train,val,test}.npz`): every model trains and is tested on these exact samples.
   One sample = one pedestrian, 16 frames of boxes + ego speed + occlusion tags, label = crosses or not.
2. **Video → features**: clips are decoded once, straight from MP4, with no frame extraction. Only frames used by a sample are read.
   - `crops112/`: tight pedestrian crops for PCPA
   - `dinov2_vits14/`: per frame, a pedestrian crop, a 2× context crop and a whole-scene embedding (frozen encoder)
3. **Models** read the cached features, never the video.
4. **Predictions** all use one CSV format, and `compare.py` / `demo.py` work from those CSVs alone.

## Models

| Run | What | Input |
|---|---|---|
| `train_pcpa.py` | PCPA as PAB's released code trains it (reproduces the paper) | crops→**mean colour**, pose, box, speed |
| `train_pcpa.py --image-mode crops` | PCPA as the paper describes it | crops, pose, box, speed |
| `train.py --model gru` | matched baseline | DINOv2 ped / context / scene + motion |
| `train.py --model transformer` | temporal attention | same as GRU |

Ablations: `train.py --inputs ped,motion` (any subset of `ped,ctx,scene,motion,depth`); `bash scripts/run_ablations.sh`
runs the standard set for both models × 3 seeds → `runs/ablations.md`. `depth` = per-pedestrian metric depth from
[DJPAUL25/pie-pedestrian-depth](https://huggingface.co/datasets/DJPAUL25/pie-pedestrian-depth) (research-only licence),
cached by `uv run python -m crosswatch.depth` (`crosswatch/depth.py`).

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
- **PCPA time**: run `uv run scripts/train_pcpa.py --epochs 1`, then multiply by 80.
- `tests/check_samples.py` checks the sample index against PAB's own windowing code.
- `reference/` is the original TensorFlow PAB code, **kept as a record only and never run**. Don't install TensorFlow.
- Running on a GCP GPU VM from VS Code: see [GCP.md](GCP.md).
