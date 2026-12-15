"""Precompute clips for the CrossWatch pipeline explorer (demo/app): every intermediate step, frame by frame.

    .venv-demo/bin/python demo/app/build.py                       # every clip in demo/app/clips.json
    .venv-demo/bin/python demo/app/build.py --clip v0008_curb     # one of them
    .venv-demo/bin/python demo/app/build.py --video set03/video_0010 --start 12040 --seconds 5 --title "My clip"

Inputs come from Hugging Face and are downloaded on first use:
    g3a/crosswatch-artifacts            test predictions (PCPA, Transformer, GRU), Transformer checkpoints,
                                        sample index (samples_test.npz) and depth features (depth_test.npz)
    DJPAUL25/pie-pedestrian-depth       per-pedestrian metric depth (parquet), camera calibration, valid mask
    DJPAUL25/metric_depth_network-dp2   the depth model's weights (pie_dp2_run1/epoch_1.pth, DA-V2 Small)
The raw PIE video is the one input that is not on Hugging Face (its licence does not allow redistribution):
it is read from data/PIE/PIE_clips/, and downloaded from the PIE server (~1.4 GB per video) if missing.

Per clip, writes data/demo_app/<id>/:
    raw/NNNN.jpg        the fisheye frame (downscaled to 960x540)
    und/NNNN.jpg        the undistorted 960x540 pinhole view (what the depth model sees)
    depth/NNNN.jpg      metric depth map from pie_da2 (Spectral colours, red = near, blue = 60 m+)
    depthq/NNNN.png     the same depth, 8-bit log-encoded at 480x270, for the app's hover readout
    <id>.mp4            the raw clip as H.264 video: the sample file for the app's upload area
    clip.json           boxes, ego speed, per-pedestrian depth, samples with their model inputs, every model's
                        predictions, and the Transformer re-run live (per-seed logits, depth gate, attention)
and refreshes data/demo_app/index.json. Runs on CPU: the depth model takes ~1.5-2.5 s per frame.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as Fn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from crosswatch import config as C  # noqa: E402
from crosswatch import samples as S  # noqa: E402

APP = Path(__file__).resolve().parent
OUT = C.ROOT / "data" / "demo_app"
ARTIFACTS = "g3a/crosswatch-artifacts"
DEPTH_REPO = "DJPAUL25/pie-pedestrian-depth"
HF_DIR = C.ROOT / "data" / "depth_hf"
WEIGHTS_REPO, WEIGHTS_FILE = "DJPAUL25/metric_depth_network-dp2", "pie_dp2_run1/epoch_1.pth"
DA2_DIR, DA2_COMMIT = C.THIRD_PARTY / "Depth-Anything-V2", "a561b849ebae10a6f5ef49e26c83cbbcd36c71bf"
PIE_URL = "https://data.nvision2.eecs.yorku.ca/PIE_dataset/PIE_clips/{set}/{vid}.mp4"
# the traffic-light model (motion + depth + traffic + pdm, --traj-aux 0.5): the team's cloud runs when present
# (scripts/run_context_cloud.sh, pulled with scripts/hf_sync.py), else a CPU retrain of the same recipe:
#   python -m crosswatch.context
#   python scripts/train.py --model transformer --opt --seeds 0,1,2 --name cpu_final \
#       --inputs motion,depth,traffic,pdm --traj-aux 0.5 --device cpu && python scripts/ensemble.py --prefix cpu_final
TRAFFIC_RUNS = ["cloud_final_ens", "cpu_final_ens"]
RUNS = {"pcpa": ("pcpa", "PCPA (baseline)"),
        "tf": ("opt_transformer_motion-depth_ens", "Ours: Transformer motion+depth"),
        "tfc": (None, "Ours: Transformer + traffic"),
        "gru": ("opt_gru_ped-ctx-scene-motion-depth_ens", "Ours: GRU full visual")}
TF_PREFIX = "opt_transformer_motion-depth"
W, H = 960, 540                                    # undistorted pinhole view
NET_H, NET_W, MAX_D, COLOR_MAX = 518, 924, 80.0, 60.0
Q_MIN, Q_MAX = 0.5, 80.0                           # depthq: q = 1 + 254 * log(d / 0.5) / log(160), 0 = invalid
SPECTRAL = ["#9e0142", "#d53e4f", "#f46d43", "#fdae61", "#fee08b", "#ffffbf", "#e6f598", "#abdda4", "#66c2a5",
            "#3288bd", "#5e4fa2"]                  # matplotlib 'Spectral', as metric_depth_network's figures use
MOTION_NAMES = ["box x1", "box y1", "box x2", "box y2", "centre dx/dt", "centre dy/dt", "d log(height)/dt",
                "ego speed", "ego speed change"]
DEPTH_NAMES = ["log depth", "|lateral offset|", "closing speed", "lateral speed", "speed toward path",
               "log time-to-contact", "log time to path", "depth valid"]


def log(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------- inputs (Hugging Face, PIE)

def hf_download(**kw):
    from huggingface_hub import hf_hub_download, snapshot_download
    return (snapshot_download if "allow_patterns" in kw else hf_hub_download)(**kw)


def ensure_artifacts():
    need = [f"runs/{r}/{f}" for r, _ in RUNS.values() if r for f in ("test_preds.csv", "metrics.json")]
    need += ["data/cache/samples_test.npz", "data/cache/depth_test.npz"]
    seeds = sorted(C.RUNS_DIR.glob(f"{TF_PREFIX}_s[0-9]*/best.pt"))
    if any(not (C.ROOT / p).exists() for p in need) or not seeds:
        log(f"downloading predictions, checkpoints and caches from {ARTIFACTS} ...")
        hf_download(repo_id=ARTIFACTS, repo_type="model", local_dir=str(C.ROOT),
                    allow_patterns=need + [f"runs/{TF_PREFIX}_s*/best.pt", f"runs/{TF_PREFIX}_s*/metrics.json"])
    if not any((C.RUNS_DIR / r / "test_preds.csv").exists() for r in TRAFFIC_RUNS):
        try:                                                  # published after the first artifacts upload
            hf_download(repo_id=ARTIFACTS, repo_type="model", local_dir=str(C.ROOT),
                        allow_patterns=[f"runs/{r}/{f}" for r in TRAFFIC_RUNS for f in ("test_preds.csv", "metrics.json")])
        except Exception as e:
            log(f"  (no traffic-light runs on {ARTIFACTS}: {type(e).__name__})")
    run = next((r for r in TRAFFIC_RUNS if (C.RUNS_DIR / r / "test_preds.csv").exists()), None)
    if run is None:
        sys.exit("no traffic-light model predictions (runs/cloud_final_ens or runs/cpu_final_ens): "
                 "pull them with scripts/hf_sync.py, or train them (see TRAFFIC_RUNS in demo/app/build.py)")
    RUNS["tfc"] = (run, RUNS["tfc"][1])
    log(f"  traffic-light model: runs/{run}")


def ensure_pie_annotations():
    if (C.PIE_PATH / "annotations").exists() and (C.PIE_REPO / "utilities").exists():
        return
    log("fetching the PIE annotations (github.com/aras62/PIE) ...")
    if not C.PIE_REPO.exists():
        subprocess.run(["git", "clone", "-q", "--depth", "1", "https://github.com/aras62/PIE.git", str(C.PIE_REPO)],
                       check=True)
    C.PIE_PATH.mkdir(parents=True, exist_ok=True)
    for z in ("annotations", "annotations_attributes", "annotations_vehicle"):
        if not (C.PIE_PATH / z).exists():
            zipfile.ZipFile(C.PIE_REPO / "annotations" / f"{z}.zip").extractall(C.PIE_PATH)


def ensure_video(set_id, vid_id):
    path = C.clip_path(set_id, vid_id)
    if path.exists():
        return path
    url = PIE_URL.format(set=set_id, vid=vid_id)
    log(f"downloading {url} (~1.4 GB, the raw video is not on Hugging Face) ...")
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".mp4.part")
    with urllib.request.urlopen(url) as r, open(part, "wb") as f:
        total, done, last = int(r.headers.get("Content-Length", 0)), 0, 0
        while chunk := r.read(1 << 22):
            f.write(chunk); done += len(chunk)
            if total and done * 20 // total > last:
                last = done * 20 // total; log(f"  {done / 1e9:.2f} / {total / 1e9:.2f} GB")
    part.rename(path)
    return path


def ensure_depth_inputs(set_id, vid_id):
    split = {"set01": "train", "set02": "train", "set04": "train", "set05": "validation", "set06": "validation",
             "set03": "test"}[set_id]
    pq = HF_DIR / "data" / f"{split}-{set_id}_{vid_id}.parquet"
    for f in (pq.relative_to(HF_DIR), Path("meta/valid_mask.png"), Path("meta/calibration_data.json")):
        if not (HF_DIR / f).exists():
            hf_download(repo_id=DEPTH_REPO, filename=str(f), repo_type="dataset", local_dir=str(HF_DIR))
    weights = HF_DIR / "weights" / WEIGHTS_FILE
    if not weights.exists():
        log(f"downloading the depth model {WEIGHTS_REPO}/{WEIGHTS_FILE} ...")
        hf_download(repo_id=WEIGHTS_REPO, filename=WEIGHTS_FILE, local_dir=str(HF_DIR / "weights"))
    return pq, weights


def load_depth_model(weights):
    if not (DA2_DIR / "metric_depth").exists():
        log("cloning Depth-Anything-V2 (model code) ...")
        subprocess.run(["git", "clone", "-q", "https://github.com/DepthAnything/Depth-Anything-V2.git", str(DA2_DIR)],
                       check=True)
        subprocess.run(["git", "-C", str(DA2_DIR), "checkout", "-q", DA2_COMMIT], check=True)
    sys.path.insert(0, str(DA2_DIR / "metric_depth"))
    from depth_anything_v2.dpt import DepthAnythingV2
    m = DepthAnythingV2(encoder="vits", features=64, out_channels=[48, 96, 192, 384], max_depth=MAX_D)
    sd = torch.load(weights, map_location="cpu", weights_only=False)
    m.load_state_dict(sd.get("model", sd) if isinstance(sd, dict) and "model" in sd else sd)
    return m.eval()


# ---------------------------------------------------------------- depth

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


@torch.inference_mode()
def predict_depth(model, und_bgr):
    """As metric_depth_network/tools/export_pie_ped_depth.py: 960x540 -> 924x518 bicubic, ImageNet norm, back."""
    x = torch.from_numpy(np.stack(und_bgr)[..., ::-1].copy()).permute(0, 3, 1, 2).float() / 255.0
    x = Fn.interpolate(x, (NET_H, NET_W), mode="bicubic", align_corners=False).clamp(0, 1)
    d = model((x - MEAN) / STD)
    return Fn.interpolate(d[:, None], (H, W), mode="bilinear", align_corners=True)[:, 0].numpy()


def spectral_lut():
    rgb = np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in SPECTRAL], np.float32)
    x = np.linspace(0, 1, 256)
    lut = np.stack([np.interp(x, np.linspace(0, 1, len(rgb)), rgb[:, k]) for k in range(3)], 1)
    return lut[:, ::-1].astype(np.uint8)                                       # BGR


def colorize(d, valid, lut):
    img = lut[np.clip(d / COLOR_MAX * 255, 0, 255).astype(np.uint8)]
    img[~valid] = 0
    return img


def quantize(d, valid):
    q = 1 + 254 * np.log(np.clip(d, Q_MIN, Q_MAX) / Q_MIN) / np.log(Q_MAX / Q_MIN)
    q = np.where(valid, np.round(q), 0).astype(np.uint8)
    return cv2.resize(q, (W // 2, H // 2), interpolation=cv2.INTER_NEAREST)


def core_depth(depth, valid, box):
    """Median depth in the box core (middle 40% of width, 15-85% of height), as the HF dataset computes it."""
    u0, v0, u1, v1 = box
    bw, bh = u1 - u0, v1 - v0
    x0, x1 = int(np.floor(u0 + 0.3 * bw)), int(np.ceil(u1 - 0.3 * bw))
    y0, y1 = int(np.floor(v0 + 0.15 * bh)), int(np.ceil(v1 - 0.15 * bh))
    if x0 >= W or y0 >= H or x1 <= 0 or y1 <= 0:
        return None
    x0, y0 = max(x0, 0), max(y0, 0)
    x1, y1 = min(max(x1, x0 + 1), W), min(max(y1, y0 + 1), H)
    v = depth[y0:y1, x0:x1][valid[y0:y1, x0:x1]]
    return float(np.median(v)) if v.size else None


# ---------------------------------------------------------------- Transformer, re-run live

def tf_forward(m, x):
    """TransformerClassifier.forward, unrolled to also return the CLS token's attention in every layer."""
    z = m.enc(x)
    z = torch.cat([m.cls.expand(len(z), -1, -1), z], 1) + m.pos[:, :z.shape[1] + 1]
    attn = []
    for layer in m.tf.layers:                                                  # norm_first=True layers
        h = layer.norm1(z)
        a, w = layer.self_attn(h, h, h, need_weights=True, average_attn_weights=True)
        z = z + layer.dropout1(a)
        z = z + layer._ff_block(layer.norm2(z))
        attn.append(w[:, 0, :])                                                # (B, 1 + T): CLS row
    if m.tf.norm is not None:
        z = m.tf.norm(z)
    return m.head(z[:, 0]).squeeze(-1), torch.stack(attn, 1)                   # (B,), (B, layers, 1 + T)


def logit(p):
    p = np.clip(np.asarray(p, np.float64), 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


@torch.inference_mode()
def run_transformer(feats):
    from crosswatch.models import build_model
    x = {g: torch.from_numpy(v.astype(np.float32)) for g, v in feats.items()}
    seeds = []
    for d in sorted(C.RUNS_DIR.glob(f"{TF_PREFIX}_s[0-9]*")):
        ck = torch.load(d / "best.pt", map_location="cpu", weights_only=False)
        a = ck["args"]
        m = build_model(a["model"], ck["dims"], fusion=a["fusion"], d_model=a["d_model"], dropout=a["dropout"],
                        layers=a["layers"], group_drop=a["group_drop"], feat_noise=a["feat_noise"])
        m.load_state_dict(ck["model"]); m.eval()
        base, attn_b = tf_forward(m.base, x)
        aux, attn_a = tf_forward(m.aux, x)
        gate = float(m.gate.item())
        total = (base + gate * aux).numpy()
        ref = m(x).numpy()
        assert np.allclose(total, ref, atol=1e-4), f"unrolled forward differs from the model ({d.name})"
        thr = json.loads((d / "metrics.json").read_text())["threshold"]
        seeds.append(dict(name=d.name, thr=thr, gate=gate, base=base.numpy(), aux=aux.numpy(), logit=total,
                          shifted=total - logit(thr), attn_base=attn_b.numpy(), attn_aux=attn_a.numpy(),
                          params=sum(p.numel() for p in m.parameters())))
    ens_thr = json.loads((C.RUNS_DIR / RUNS["tf"][0] / "metrics.json").read_text())["threshold"]
    ens_logit = np.mean([s["shifted"] for s in seeds], 0) - logit(ens_thr)
    return seeds, ens_thr, ens_logit


# ---------------------------------------------------------------- one clip

def r(x, n=3):
    """Round floats (recursively) so clip.json stays small."""
    if isinstance(x, (list, tuple)):
        return [r(v, n) for v in x]
    if isinstance(x, np.ndarray):
        return r(x.tolist(), n)
    if isinstance(x, (float, np.floating)):
        return None if not np.isfinite(x) else round(float(x), n)
    if isinstance(x, np.integer):
        return int(x)
    return x


def pie_db():
    import pickle
    db_file = C.PIE_PATH / "data_cache" / "pie_database.pkl"
    if db_file.exists():
        return pickle.loads(db_file.read_bytes())
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        return C.pie_interface()(data_path=str(C.PIE_PATH)).generate_database()


def traffic_objects(vdb, f0, end):
    """Traffic lights (with their state) and crosswalks per frame, in the undistorted view: {frame: [[kind, state, box]]}."""
    from crosswatch.undistort import Undistorter
    U, STATE, out = Undistorter(), {1: "red", 2: "yellow", 3: "green"}, {}
    for o in vdb["traffic_annotations"].values():
        if o["obj_class"] not in ("traffic_light", "crosswalk"):
            continue
        kind = "crosswalk" if o["obj_class"] == "crosswalk" else ("ped_light" if o["obj_type"] == 2 else "light")
        for i, f in enumerate(o["frames"]):
            if f0 <= f < end:
                b = U.box(o["bbox"][i])
                if b is not None:
                    out.setdefault(f, []).append([kind, STATE.get(o["state"][i], "") if o["state"] else "", r(b, 1)])
    return out


def model_preds(set_id, vid_id):
    preds = {}
    for k, (run, _) in RUNS.items():
        df = pd.read_csv(C.RUNS_DIR / run / "test_preds.csv", dtype={"pid": str})
        df = df[(df.set_id == set_id) & (df.vid_id == vid_id)]
        preds[k] = {(p, int(f)): float(v) for p, f, v in zip(df.pid, df.last_frame, df.prob)}
    return preds


def run_metrics():
    metrics = {}
    for k, (run, label) in RUNS.items():
        m = json.loads((C.RUNS_DIR / run / "metrics.json").read_text())["overall"]
        metrics[k] = dict(run=run, label=label, acc=r(m["acc"]), auc=r(m["auc"]), f1=r(m["f1"]))
    return metrics


def refresh_clip(cdir):
    """Update a built clip's predictions, model metrics and traffic objects without re-running depth."""
    c = json.loads((cdir / "clip.json").read_text())
    set_id, vid_id = c["video"].split("/")
    preds = model_preds(set_id, vid_id)
    for s in c["samples"]:
        s["preds"] = {k: r(preds[k].get((s["pid"], s["last"]), np.nan), 4) for k in RUNS}
    traffic = traffic_objects(pie_db()[set_id][vid_id], c["f0"], c["end"])
    for fr in c["frames"]:
        fr["traffic"] = traffic.get(fr["f"], [])
    c["runs"] = run_metrics()
    (cdir / "clip.json").write_text(json.dumps(c, separators=(",", ":")))
    log(f"  refreshed {c['id']}: {len(c['samples'])} samples, traffic objects in "
        f"{sum(bool(f['traffic']) for f in c['frames'])}/{len(c['frames'])} frames")


def build_clip(spec, depth_model_cache={}, depth_every=1):
    t0 = time.time()
    set_id, vid_id = spec["video"].split("/")
    start, end = int(spec["start"]), int(spec["start"]) + int(round(float(spec["seconds"]) * C.FPS))
    out = OUT / spec["id"]
    log(f"== {spec['id']}: {spec['video']} frames {start}-{end - 1}")

    ensure_artifacts(); ensure_pie_annotations()
    video = ensure_video(set_id, vid_id)
    pq_path, weights = ensure_depth_inputs(set_id, vid_id)

    # samples predicted inside the clip, and their model inputs
    from crosswatch.data import motion_features
    from crosswatch.depth import depth_features
    test = S.load("test")
    last = test["frames"][:, -1]
    idx = np.where((test["set_id"] == set_id) & (test["vid_id"] == vid_id) & (last >= start) & (last < end))[0]
    if not len(idx):
        sys.exit(f"no test predictions in {spec['video']} frames {start}-{end - 1}: pick a window with pedestrians")
    f0 = int(min(start, test["frames"][idx, 0].min()))                   # include every observed frame
    motion = motion_features(test)[idx]
    dfeat = depth_features("test", test)[idx]
    draw = np.load(C.CACHE_DIR / "depth_test.npz")["raw"][idx]
    seeds, ens_thr, ens_logit = run_transformer({"motion": motion, "depth": dfeat})
    preds = model_preds(set_id, vid_id)
    ens_prob = 1 / (1 + np.exp(-ens_logit))
    csv_tf = np.array([preds["tf"][(str(test["pid"][i]), int(last[i]))] for i in idx])
    err = float(np.abs(ens_prob - csv_tf).max())
    log(f"  Transformer re-run on {len(idx)} samples: max |p - test_preds.csv| = {err:.2e}")

    samples = []
    for j, i in enumerate(idx):
        pid, lf = str(test["pid"][i]), int(last[i])
        samples.append(dict(
            pid=pid, frames=test["frames"][i].tolist(), last=lf, label=int(test["label"][i]),
            tte=int(test["tte"][i]), event=int(test["event_frame"][i]), bbox=r(test["bbox"][i], 1),
            speed=r(test["speed"][i], 2), motion=r(motion[j]), depth=r(dfeat[j]), depth_raw=r(draw[j]),
            preds={k: r(preds[k].get((pid, lf), np.nan), 4) for k in RUNS},
            tf=dict(prob=r(ens_prob[j], 5), logit=r(ens_logit[j], 4), csv=r(csv_tf[j], 5),
                    seeds=[dict(base=r(s["base"][j], 4), aux=r(s["aux"][j], 4), logit=r(s["logit"][j], 4),
                                shifted=r(s["shifted"][j], 4), prob=r(1 / (1 + np.exp(-s["shifted"][j])), 4),
                                attn_base=r(s["attn_base"][j], 4), attn_aux=r(s["attn_aux"][j], 4))
                           for s in seeds])))

    # annotations: every pedestrian box (with its HF depth) + ego speed, per frame
    vdb = pie_db()[set_id][vid_id]
    pq = pd.read_parquet(pq_path)
    pq = pq[(pq.frame >= f0) & (pq.frame < end)]
    evaluated = {s["pid"] for s in samples} | set(test["pid"][(test["set_id"] == set_id) & (test["vid_id"] == vid_id)])
    peds = {}
    for pid, g in pq.groupby("ped_id"):
        a = vdb["ped_annotations"].get(pid, {}).get("attributes", {})
        peds[pid] = dict(crossing=int(g.crossing.iloc[0]), evaluated=pid in evaluated,
                         intention=r(float(g.intention_prob.iloc[0]), 2),
                         crossing_point=int(a.get("crossing_point", g.crossing_point.iloc[0])),
                         critical_point=int(a.get("critical_point", g.critical_point.iloc[0])),
                         age=str(g.age.iloc[0]), intersection=str(g.intersection.iloc[0]),
                         signalized=str(g.signalized.iloc[0]))
    by_frame = {f: g for f, g in pq.groupby("frame")}
    traffic = traffic_objects(vdb, f0, end)

    # frames: decode, undistort, depth
    from crosswatch.undistort import Undistorter
    und = Undistorter()
    valid = cv2.imread(str(HF_DIR / "meta" / "valid_mask.png"), cv2.IMREAD_GRAYSCALE)
    valid = cv2.resize(valid, (W, H), interpolation=cv2.INTER_NEAREST) > 127
    if out.exists():
        shutil.rmtree(out)
    for d in ("raw", "und", "depth", "depthq"):
        (out / d).mkdir(parents=True)
    if "m" not in depth_model_cache:
        if "OMP_NUM_THREADS" not in os.environ:                       # SMT threads only add contention here
            torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
        depth_model_cache["m"] = load_depth_model(weights)
    model = depth_model_cache["m"]
    lut = spectral_lut()
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    speed = {f: float(vdb["vehicle_annotations"].get(f, {}).get("OBD_speed", np.nan)) for f in range(f0, end)}
    frames, batch, depth_prev = [], [], None

    def flush(batch):
        nonlocal depth_prev
        need = [k for k, (f, _, _) in enumerate(batch) if (f - f0) % depth_every == 0]
        ds = predict_depth(model, [batch[k][2] for k in need]) if need else []
        dmap = dict(zip(need, ds))
        for k, (f, raw, u) in enumerate(batch):
            dep = dmap.get(k, depth_prev)
            depth_prev = dep
            n = f - f0
            cv2.imwrite(str(out / "raw" / f"{n:04d}.jpg"), cv2.resize(raw, (W, H), interpolation=cv2.INTER_AREA),
                        [cv2.IMWRITE_JPEG_QUALITY, 85])
            cv2.imwrite(str(out / "und" / f"{n:04d}.jpg"), u, [cv2.IMWRITE_JPEG_QUALITY, 85])
            cv2.imwrite(str(out / "depth" / f"{n:04d}.jpg"), colorize(dep, valid, lut), [cv2.IMWRITE_JPEG_QUALITY, 88])
            cv2.imwrite(str(out / "depthq" / f"{n:04d}.png"), quantize(dep, valid))
            rows = []
            g = by_frame.get(f)
            if g is not None:
                for p in g.itertuples():
                    box_u = [p.u0, p.v0, p.u1, p.v1] if p.in_view else None
                    rows.append(dict(
                        id=p.ped_id, raw=r([p.xtl, p.ytl, p.xbr, p.ybr], 1), und=r(box_u, 1),
                        d=r(p.depth_median_m, 2), p10=r(p.depth_p10_m, 2), lat=r(p.lateral_m, 2),
                        fwd=r(p.forward_m, 2), occ=str(p.occlusion), action=str(p.action), look=str(p.look),
                        cross=str(p.cross),
                        d_ours=r(core_depth(dep, valid, box_u), 2) if box_u is not None else None))
            frames.append(dict(f=f, speed=r(speed.get(f), 2), peds=rows, traffic=traffic.get(f, [])))

    for f in range(f0, end):
        ok, raw = cap.read()
        if not ok:
            sys.exit(f"could not read frame {f} of {video}")
        batch.append((f, raw, und.frame(raw)))
        if len(batch) == 4:
            flush(batch); batch = []
            n = f - f0 + 1
            if n % 20 == 0:
                el = time.time() - t0
                log(f"  frame {n}/{end - f0}  ({el:.0f} s)")
    if batch:
        flush(batch)
    cap.release()

    metrics = run_metrics()
    clip = dict(
        id=spec["id"], title=spec.get("title", spec["id"]), note=spec.get("note", ""), video=spec["video"],
        start=start, end=end, f0=f0, n=end - f0, fps=C.FPS, size=[W, H], raw_size=[C.IMG_W, C.IMG_H],
        depth=dict(model=f"{WEIGHTS_REPO}/{WEIGHTS_FILE}", arch="Depth Anything V2 Small (24.8M params, metric head)",
                   net_input=[NET_W, NET_H], max_depth=MAX_D, color_max=COLOR_MAX, q_min=Q_MIN, q_max=Q_MAX,
                   spectral=SPECTRAL, every=depth_every),
        camera=dict(f=403.0, cx=W / 2, cy=H / 2),
        runs=metrics, feature_names=dict(motion=MOTION_NAMES, depth=DEPTH_NAMES),
        transformer=dict(seeds=[dict(name=s["name"], thr=r(s["thr"], 4), gate=r(s["gate"], 4), params=s["params"])
                                for s in seeds], ens_thr=r(ens_thr, 4), check_max_abs_err=err),
        peds=peds, samples=samples, frames=frames)
    (out / "clip.json").write_text(json.dumps(clip, separators=(",", ":")))
    write_index()
    log(f"  wrote {out} ({len(frames)} frames, {len(samples)} samples) in {time.time() - t0:.0f} s")


def export_mp4(cdir, cid, fps):
    """The clip's raw frames as a small H.264 file, to drop into the app's upload area. Needs ffmpeg."""
    out = cdir / f"{cid}.mp4"
    if not out.exists() and shutil.which("ffmpeg") and (cdir / "raw" / "0000.jpg").exists():
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", str(cdir / "raw" / "%04d.jpg"),
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", "-movflags", "+faststart", str(out)],
                       check=True)
    return out if out.exists() else None


def write_index():
    order = {c["id"]: i for i, c in enumerate(json.loads((APP / "clips.json").read_text()))}
    items = []
    for p in OUT.glob("*/clip.json"):
        c = json.loads(p.read_text())
        tally = {k: [sum((s["preds"].get(k) is not None and (s["preds"][k] > 0.5) == bool(s["label"]))
                         for s in c["samples"]), len(c["samples"])] for k in c["runs"]}
        mp4 = export_mp4(p.parent, c["id"], c["fps"])
        items.append(dict(id=c["id"], title=c["title"], note=c["note"], video=c["video"], start=c["start"],
                          end=c["end"], tally=tally, sample=mp4.name if mp4 else None,
                          sha256=hashlib.sha256(mp4.read_bytes()).hexdigest() if mp4 else None))
    items.sort(key=lambda x: (order.get(x["id"], 1e9), x["id"]))
    (OUT / "index.json").write_text(json.dumps(items, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clip", default=None, help="id from demo/app/clips.json (default: all of them)")
    ap.add_argument("--video", default=None, help="setXX/video_XXXX for a custom clip (test split: set03)")
    ap.add_argument("--start", type=int, default=None)
    ap.add_argument("--seconds", type=float, default=4)
    ap.add_argument("--id", default=None)
    ap.add_argument("--title", default=None)
    ap.add_argument("--note", default="")
    ap.add_argument("--depth-every", type=int, default=1, help="run the depth model on every Nth frame (faster)")
    ap.add_argument("--refresh", action="store_true",
                    help="update the built clips' predictions and traffic objects only (no video, no depth)")
    a = ap.parse_args()
    if a.refresh:
        ensure_artifacts(); ensure_pie_annotations()
        for p in sorted(OUT.glob("*/clip.json")):
            if not a.clip or p.parent.name == a.clip:
                refresh_clip(p.parent)
        write_index()
        return
    if a.video:
        if not re.fullmatch(r"set03/video_\d{4}", a.video) or a.start is None:
            sys.exit("--video must be set03/video_XXXX (the test split) and needs --start")
        if not 1 <= a.seconds <= 12:
            sys.exit("--seconds must be between 1 and 12")
        cid = a.id or f"{a.video.split('/')[1].replace('video_', 'v')}_{a.start}"
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", cid):
            sys.exit("--id: letters, digits, _ and - only")
        specs = [dict(id=cid, video=a.video, start=a.start, seconds=a.seconds, title=a.title or f"{a.video} @ {a.start}",
                      note=a.note)]
    else:
        specs = json.loads((APP / "clips.json").read_text())
        if a.clip:
            specs = [s for s in specs if s["id"] == a.clip]
            if not specs:
                sys.exit(f"no clip {a.clip!r} in demo/app/clips.json")
    OUT.mkdir(parents=True, exist_ok=True)
    for s in specs:
        build_clip(s, depth_every=a.depth_every)


if __name__ == "__main__":
    main()
