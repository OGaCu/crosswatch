# Making demo videos from the shared results

For an interactive, step-by-step walk through the pipeline (undistortion, depth maps, model inputs, the
Transformer's internals, outputs), see the local web app in [`demo/app/`](app/README.md).

All trained runs and test predictions are on Hugging Face (`g3a/crosswatch-artifacts`), so no training or GPU is needed.
You only need the annotations, the predictions and the raw clips you want to show.

## 1. Setup (once)

```bash
uv sync && bash setup.sh                                                  # code + PIE annotations (~2 min)
uv run scripts/hf_sync.py pull --repo g3a/crosswatch-artifacts --what runs,cache,figures
brew install ffmpeg                                                       # used to encode the mp4
```

Finished demos are already in `runs/*.mp4` (e.g. `demo_opt_v0010_crossing_group.mp4`). Watch them first.

## 2. Pick a clip

All demo clips come from the test set (`set03`). Each `runs/<run>/test_preds.csv` has one row per prediction:
`set_id, vid_id, pid, last_frame, tte, label, prob, occluded` (`label` 1 = will cross, `prob` > 0.5 = predicts cross).
The snippet below lists pedestrians where our best model is right and PCPA is wrong:

```python
import pandas as pd
ours = pd.read_csv("runs/opt_transformer_motion-depth_ens/test_preds.csv")
base = pd.read_csv("runs/pcpa/test_preds.csv")
k = ["set_id", "vid_id", "pid", "last_frame"]
df = ours.merge(base[k + ["prob"]], on=k, suffixes=("_ours", "_pcpa"))
wins = df[((df.prob_ours > 0.5) == df.label) & ((df.prob_pcpa > 0.5) != df.label)]
print(wins.groupby(["vid_id", "pid"]).agg(n=("last_frame", "size"), first=("last_frame", "min"),
      label=("label", "first")).sort_values("n", ascending=False).head(10))
```

Use `vid_id` and a start frame a few seconds before `first` (30 fps, so 90 frames = 3 s).
Flip the conditions to find false alarms or cases where PCPA wins.

## 3. Download only that clip (~1.5 GB each)

```bash
mkdir -p data/PIE/PIE_clips/set03
wget -c -P data/PIE/PIE_clips/set03 https://data.nvision2.eecs.yorku.ca/PIE_dataset/PIE_clips/set03/video_0010.mp4
```

## 4. Render

2x2 grid with ground truth plus three models. This is the command behind `demo_compare_set03_video_0010_12040.mp4`:

```bash
uv run scripts/demo_compare.py --video set03/video_0010 --start 12040 --seconds 16 --slow 1.5 \
  --runs pcpa,opt_transformer_motion-depth_ens,opt_gru_ped-ctx-scene-motion-depth_ens \
  --labels "PCPA (baseline),Ours: Transformer motion+depth,Ours: GRU full visual"
```

- `--undistort` shows the fisheye-corrected view. `--out runs/my_demo.mp4` sets the file name.
- `--crop auto` (default) zooms into a smoothed 2:1 window that follows the pedestrians, cutting sky and hood
  (`--aspect` sets the panel shape, `--max-zoom` caps the zoom). `--crop none` shows the whole 16:9 frame.
- `--runs` takes exactly 3 folder names from `runs/`. `*_ens` is the 3-seed ensemble (best); `_s0/_s1/_s2` are single seeds.
- Colours: ground-truth panel orange = will cross, blue = won't. Model panels green box + check badge = right,
  red box + X badge = wrong (the badges read in grayscale and for colour-blind viewers), dashed gray = not yet predicted.

`demo_opt_v0004_early_warning_undistorted_zoom.mp4` (the early-warning clip, zoomed):

```bash
uv run scripts/demo_compare.py --video set03/video_0004 --start 15640 --seconds 6 --slow 2 --undistort \
  --runs pcpa,opt_transformer_motion-depth_ens,opt_gru_ped-ctx-scene-motion-depth_ens \
  --labels "PCPA (baseline),Ours: Transformer motion+depth,Ours: GRU full visual" \
  --out runs/demo_opt_v0004_early_warning_undistorted_zoom.mp4
```
- Single-panel version with probability curves: `uv run scripts/demo.py --runs pcpa,opt_transformer_motion-depth_ens --video set03/video_0010 --start 12040 --seconds 20`.

Headline numbers for each run are in its `runs/<run>/metrics.json` and in `runs/opt_results.md`.
