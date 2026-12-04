# Reproducibility notes (for the report)

Working notes, written 2026-12-04 from the runs in `runs/` (branch `optimize`). Numbers are on the PIE test set
(set03, 3,816 windows, 636 pedestrians) unless stated. Figures: `figures/` (regenerate with
`uv run scripts/make_figures.py`).

## 1. What we reproduced

**Protocol: PedestrianActionBenchmark (PAB, Kotseruba et al., WACV 2021) for PIE.**
- 16 observed frames, the last 30–60 frames (1–2 s) before the crossing event, windows every 6 frames.
- Split by recording: train set01/02/04, val set05/06, test set03.
- 4,770 / 1,332 / 3,816 samples.
- `tests/check_samples.py` checks that our sample index matches PAB's own windowing code (same samples, same order).
  Every model, PCPA included, trains and tests on exactly these samples.

**PCPA baseline: our PyTorch port** (`crosswatch/pcpa.py`, `scripts/train_pcpa.py`).
- **Checked against PAB's Keras model:** identical parameter count (31,165,953), and outputs equal to within 1e-7 when
  the weights are copied (`reference/check_pcpa_port.py`, an archived TensorFlow check).
- **Recipe as released by PAB:** Adam, lr 1e-6, batch 8, 80 epochs, class-weighted BCE, no validation set, final
  model kept.
- **Image mode `released`:** PAB's released data generator averages each pedestrian crop to one colour before the
  C3D branch, so the released PCPA never sees crop content. We reproduce that by default; `--image-mode crops` is the
  variant the paper describes (not run yet).

| | acc | F1 | AUC (paper conv.) | ROC-AUC |
|---|---|---|---|---|
| PCPA, paper (PAB Table) | 0.86 | 0.77 | 0.86 | – |
| PCPA, our reproduction (1 seed, seed 0) | 0.820 | 0.730 | 0.833 | 0.906 |
| gap | −0.04 | −0.04 | −0.03 | |

**Possible reasons for the gap.** These are hypotheses, not tested:
1. **One seed only.** PCPA trains for 2 h. Our DINOv2 models vary by about ±0.02 F1 across seeds, so PCPA's single seed
   could plausibly sit 0.02–0.04 below its mean.
2. **Pose input:** PAB's OpenPose keypoints are used as released. Any keypoints missing for our samples are zero-filled
   (check `crosswatch/pcpa_data.py` before claiming otherwise).
3. **Framework differences:** Keras vs PyTorch initialisation, Adam epsilon (we set 1e-7, the Keras default), and
   GRU-cell details. The forward pass matches exactly; the training dynamics are not guaranteed to.
4. **Data versions:** the PIE annotation and video versions downloaded in 2026 may differ slightly from those used in
   2021.
5. **"AUC" convention:** PAB computes AUC on *thresholded* predictions (this equals balanced accuracy).
   `crosswatch/metrics.py` reports it as `auc_pab`; the standard ROC-AUC is `auc`. Always compare the paper's AUC
   to `auc_pab`.

**Suggested follow-ups:** run PCPA with seeds 1 and 2 (about 2 h each on the VM GPU), and run `--image-mode crops`.

## 2. Our models: what makes them reproducible

**Fixed and versioned**
- Python 3.14 (`.python-version`).
- All packages pinned in `uv.lock`, including torch 2.15.0.
- `opencv-python-headless`, so no system libGL is needed on VMs.

**Seeds**
- `torch.manual_seed` and `np.random.seed` are set per run.
- Every reported configuration is run with **3 seeds (0, 1, 2)**; we report mean ± std, plus a seed ensemble
  (average of logits).
- cuDNN determinism is **not** forced, so GPU reruns can differ by about 1e-3. Seed variation is much larger than that.

**Every decision uses validation only:** checkpoint choice (validation loss, early stopping with patience 4),
decision threshold (maximise (F1 + balanced accuracy) / 2 on validation) and the PCA fit (train only). The test set
is touched once, at the end.

**One metrics implementation for every model:**
- `crosswatch/metrics.py` reads the `test_preds.csv` files.
- Every run writes `test_preds.csv`, `val_preds.csv`, `metrics.json` (which includes the chosen threshold and best
  epoch) and a checkpoint.

**One-command pipelines**
- `scripts/run_all.sh` runs the baseline pipeline.
- `scripts/run_opt.sh` runs the optimised models and ablations.
- `scripts/make_figures.py` builds the figures.
- `scripts/summarize.py` and `scripts/compare.py` build the tables.
- `scripts/fetch_and_stop.sh` copies results back from the VM.
- All of them are safe to re-run: finished work is skipped.

**Statistics.** The test set has only 636 pedestrians, and windows from the same pedestrian are correlated. So the
confidence intervals come from a **bootstrap over pedestrians** (1,000 resamples), not over windows.

**Without `--opt`, `train.py` reproduces the v1 results exactly.** We checked that the motion-only GRU, seed 0, gives
an identical test row before and after the change.

## 3. Compute and cost (for the report's "resources" paragraph)

**Hardware:** GCP VM `crosswatch-vm` (us-central1-a), flex-start provisioning.
- GPU: L4 or T4 (the create script falls back from L4 to T4). **TODO: confirm which one we got** with
  `gcloud compute instances describe crosswatch-vm --format='value(guestAccelerators[0].acceleratorType)'`.

**Run times**

| step | time |
|---|---|
| Crop extraction | about 55–60 s per clip on the VM CPU decoder |
| PCPA training | 80 epochs at ~90 s/epoch = **120 min** (`train_minutes` in `runs/pcpa/metrics.json`) |
| v1 DINOv2 Transformer (3 seeds) | about 2 h, sharing the GPU with PCPA |
| Optimised models | stop early at epochs 5–13, about 1–3 min per seed for the motion / depth models |
| Motion / depth models on a laptop (Apple Silicon, MPS) | a few minutes for 3 seeds |

**Data:** PIE clips are about 74 GB for 53 videos; caches are about 3 GB (crops) and about 0.5 GB (DINOv2 embeddings).

## 4. External data: the depth input

- **Source:** per-pedestrian metric depth from the Hugging Face dataset `DJPAUL25/pie-pedestrian-depth` (Depth
  Anything V2-S fine-tuned on DDAD LiDAR plus Depth Pro 2 pseudo-labels).
- **Licence:** research-only, because of the Depth Pro 2 model licence. Cite it.
- **Join check:** the rows join on (set, video, frame, pedestrian id), and the boxes are identical to PIE's
  annotations (verified). Valid depth for 93.7% / 96.0% / 94.6% of train / val / test sample frames.
- **No label leakage:** the dataset also carries PIE labels (`cross`, `action`, `crossing_point`, …).
  `crosswatch/depth.py` reads only the geometry columns.
- **Caveat:** the depth network was trained with frames from 95% of the test-set rows' videos. It learned depth
  targets, not crossing labels, so this is not label leakage, but say so. A cleaner check would restrict the test set
  to rows with `depth_model_trained_on_video == False`. **TODO:** report that subset.
- **Calibration and undistortion:** the dataset also ships PIE's fisheye calibration. `crosswatch/undistort.py` uses it
  for undistorted demo videos only. Our box mapping matches the dataset's undistorted boxes exactly (median and
  95th-percentile error 0 px).

## 5. Findings to report honestly

1. **Our model vs PCPA.** The best model (Transformer, motion + depth, 3-seed ensemble) reaches acc 0.884, F1 0.804,
   auc_pab 0.872, ROC-AUC 0.934. Against our PCPA reproduction, every difference is clear of zero under a paired
   pedestrian bootstrap (e.g. acc +0.064 [+0.045, +0.085]).
2. **Our model vs the paper's numbers.** Above on accuracy and F1. On auc_pab the paper's 0.86 lies inside our 95% CI
   [0.846, 0.895], so write "matches or exceeds".
3. **Where the gain comes from: fewer false alarms, not earlier warnings.** At threshold 0.5 there are 274 false
   alarms vs 535 (−49%), with recall 0.844 vs 0.860 (18 more missed crossings). At PCPA's false-alarm rate, our recall
   is 0.924.
4. **The image features do not help.** DINOv2 pedestrian, context and scene features lower F1 (about 0.74–0.75 vs
   0.79–0.80 for motion-only) while ROC-AUC stays about 0.92. They rank well, but their decision threshold does not
   transfer from validation (set05/06) to test (set03).
5. **The v1 DINOv2 models overfit.** Training loss reached ≈0 by epoch 5. The anti-overfitting recipe raised auc_pab
   0.781 → 0.855 and cut the seed std on F1 from 0.027 to 0.010.
6. **Recipe ablation:** late fusion matters most (without it: acc 0.678 ± 0.084). Group dropout helps. The checkpoint
   criterion barely matters. **PCA hurts:** without it, auc_pab is 0.866 vs 0.855. Not yet run: the Transformer with
   `--opt --pca 0`.
7. **Depth:** a small gain on F1 and accuracy for both models, within 1–2 seed std. auc_pab is mixed (down 0.003 for
   the Transformer).
8. **Plain ablations missing:** `run_ablations.sh` (no recipe) results were not copied back from the VM. The
   optimised ablations answer the same questions.

## 6. Re-running everything from scratch

```bash
uv sync && bash setup.sh                       # env + annotations + sample index
bash scripts/download_clips.sh                 # 74 GB (YorkU server drops connections: wget -c / curl -C - resume)
bash scripts/run_all.sh                        # crops, DINOv2, PCPA, v1 GRU/Transformer, compare
bash scripts/run_opt.sh                        # depth cache, optimised models + ablations, ensembles, tables
uv run scripts/make_figures.py                 # figures + captions
```

Shortcut once the results are shared (see `scripts/hf_sync.py`): pull `runs/` and the feature caches instead of
recomputing them.
