# CrossWatch demo

A local web app that plays one short clip through the whole pipeline on a single screen, every panel in sync.
The left column shows the stages, the right shows the result:

| Panel | What it shows | Where it comes from |
|---|---|---|
| Video | raw fisheye dashcam frame, ego speed | raw PIE video (local), PIE annotations |
| Undistort + track | pinhole view (960×540, f = 403 px) with the pedestrian tracks | calibration from `DJPAUL25/pie-pedestrian-depth`, PIE annotations |
| Depth | metric depth map, metres per scored pedestrian | `pie_da2` weights from `DJPAUL25/metric_depth_network-dp2`, run here; per-pedestrian values from `DJPAUL25/pie-pedestrian-depth` |
| Ground truth · Transformer · PCPA · GRU | zoomed view: truth (orange will cross / blue won't), each model ✓/✗ per pedestrian, running tally | `test_preds.csv` from `g3a/crosswatch-artifacts` |

**Upload.** The app opens on a drop zone. Drop a clip (or click a sample under it) and it plays a short,
simulated inference run: Undistort → Motion (boxes, trajectories, ego speed) → Depth, about 7 s in all, then opens the comparison above. Nothing is
computed in the browser: the pauses stand in for inference time, and every value shown is the precomputed result.
A dropped file is matched to a built clip by its SHA-256 (the `<id>.mp4` files `build.py` writes; the sample chips'
↓ links download them) or by a clip id / `video_XXXX` in its name. Any other file is refused, not guessed.

Everything except the raw video is pulled from the team's Hugging Face repos on first use. PIE's licence does not
allow redistributing the videos, so each clip's video (~1.4 GB) is read from `data/PIE/PIE_clips/` and downloaded
from the PIE server if it is missing. The re-run Transformer is checked against the published predictions; the
largest difference is under 1e-6.

## Run it

```bash
bash demo/app/setup.sh                          # once: CPU-only Python env in .venv-demo (~2 min)
hf auth login                                   # once, if not logged in: g3a/crosswatch-artifacts is private
.venv-demo/bin/python demo/app/build.py         # precompute the 4 clips in clips.json (~4 min each on CPU)
python3 demo/app/serve.py                       # then open http://127.0.0.1:8000 (any Python 3: stdlib only)
```

`build.py --clip v0008_curb` rebuilds one clip. In the app, the **+** button lists every test video and the
pedestrians predicted in it (with how many predictions each model gets right), and builds the clip you pick in the
background. Or from the shell:

```bash
.venv-demo/bin/python demo/app/build.py --video set03/video_0010 --start 12040 --seconds 5 --title "Crossing group"
```

The clip plays once its frames load. `space` or a click on any panel plays/pauses, `←`/`→` steps a frame
(`shift` for 10), and the timeline seeks.

## Files

- `clips.json`: the prepared clips (id, video, start frame, seconds, title, note)
- `build.py`: makes `data/demo_app/<id>/` (frames, depth maps, `clip.json`, `<id>.mp4`) and `data/demo_app/index.json`.
  A clip is about 50 MB; `data/` is gitignored.
- `serve.py`: standard-library HTTP server on 127.0.0.1 (static app + clips + a small API for building clips).
  It runs under any Python 3; clips it builds use `.venv-demo`'s Python.
- `static/`: the app (plain HTML/CSS/JS, no build step, no external requests)

The depth model needs the Depth-Anything-V2 code; `build.py` clones it into `third_party/` at the commit
`metric_depth_network` pins. Depth runs on CPU at about 2 s per frame, using half the cores by default
(set `OMP_NUM_THREADS` to change that).
