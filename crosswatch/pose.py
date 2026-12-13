"""2D body-keypoint features for the `pose` input group (16 frames per sample).

Keypoints come from YOLOv8-pose run on each *annotated* pedestrian box (scripts/extract_pose.py), cached in
data/cache/pose_<model>/<set>_<vid>.npz: keys "<frame>_<pid>" -> 17 COCO joints (x, y, conf), x/y normalised to
the PIE box (0..1 inside it). PAB's released OpenPose keypoints can be used instead for comparison
(CW_POSE_SRC=openpose; ~45% of frames have no detection).

Source: CW_POSE_SRC = yolov8m-pose (default) | yolov8n-pose | ... | openpose
Temporal clean-up (opt-in, within the 16 observed frames only): CW_POSE_SMOOTH = '+'-joined steps, default none
  swap   fix left/right swaps (swap a pair when that brings both joints closer to the previous frame)
  fill   linearly fill joint gaps of <= 2 frames between detections
  sg     Savitzky-Golay smoothing (window 5, order 2) of x, y over each run of detected frames (interior frames)
  sg7    Savitzky-Golay, window 7, also smoothing the first / last frames (off-centre fit at the window edges)
  kalman constant-velocity Kalman filter + RTS smoother per joint, measurement noise scaled by 1 / confidence;
         fills gaps of <= 2 frames itself and smooths up to the last observed frame
YOLOv8-pose runs per frame, so raw joints jitter by ~2 px (about 70% of a joint's real motion per frame).

Per frame the `pose` vector (POSE_DIM = 70) is built from the joints that carry crossing intent:
  head    nose                      (where the pedestrian is looking)
  torso   shoulders, hips           (body orientation and lean)
  arms    elbows, wrists            (arm swing, gestures, phone)
  feet    knees, ankles             (stepping, stride, starting to walk)
Raw (13 joints):     x, y (26) · present flag (13) · velocity dx, dy per second (26)
Engineered (5):      shoulder width / torso length   (~0 side-on = walking along/across the view, ~0.6 facing camera)
                     torso lean, x-offset of shoulders over hips per torso length (leaning into a step)
                     head yaw, nose x vs shoulder centre per shoulder width (looking left/right, i.e. at traffic)
                     stride, ankle separation per leg length (feet apart = walking)
                     wrist-raise, highest wrist above shoulders per torso length (hand gesture / waving)
Missing / low-confidence joints are 0 with present = 0; engineered terms are 0 when their joints are missing.

Feature subsets for ablations: CW_POSE_FEATS = '+'-joined tokens (default: all 70 dims)
  blocks  xy, present, vel, intent         e.g. "intent" (5 dims), "intent+vel" (31 dims)
  parts   head, torso, arms, feet          restrict joints and intent terms to these parts, e.g. "feet"
                                           (a part token alone = all blocks for that part)
"""
import os

import numpy as np

from . import config as C

DEFAULT_SRC = "yolov8m-pose"
MIN_CONF = 0.3                     # joints below this confidence count as missing
# COCO-17 indices
NOSE, L_SH, R_SH, L_EL, R_EL, L_WR, R_WR, L_HIP, R_HIP, L_KN, R_KN, L_AN, R_AN = 0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16
JOINTS = [NOSE, L_SH, R_SH, L_EL, R_EL, L_WR, R_WR, L_HIP, R_HIP, L_KN, R_KN, L_AN, R_AN]
PARTS = {"head": [NOSE], "torso": [L_SH, R_SH, L_HIP, R_HIP], "arms": [L_EL, R_EL, L_WR, R_WR],
         "feet": [L_KN, R_KN, L_AN, R_AN]}
N_ENG = 5
POSE_DIM = len(JOINTS) * 5 + N_ENG
ENG_NAMES = ["orientation", "lean", "head_yaw", "stride", "wrist_raise"]
ENG_PART = {"torso": [0, 1], "head": [2], "feet": [3], "arms": [4]}       # which intent terms belong to which part
BLOCKS = ("xy", "present", "vel", "intent")
# OpenPose-18 (PAB) -> COCO-17 index, for the joints we use
OP2COCO = {0: NOSE, 2: R_SH, 3: R_EL, 4: R_WR, 5: L_SH, 6: L_EL, 7: L_WR, 8: R_HIP, 9: R_KN, 10: R_AN,
           11: L_HIP, 12: L_KN, 13: L_AN}


def cache_dir(src):
    return C.CACHE_DIR / f"pose_{src}"


def load_yolo(s, src, min_conf=MIN_CONF):
    """(N,16,17,3) keypoints aligned with samples `s`, conf set to 0 where below min_conf / not found."""
    root = cache_dir(src)
    N, T = s["frames"].shape
    kp = np.zeros((N, T, 17, 3), np.float32)
    missing = set()
    for key in sorted(set(zip(map(str, s["set_id"]), map(str, s["vid_id"])))):
        f = root / f"{key[0]}_{key[1]}.npz"
        if not f.exists():
            missing.add(f.name); continue
        z = np.load(f)
        pos = {k: i for i, k in enumerate(z["key"])}
        for i in np.where((s["set_id"] == key[0]) & (s["vid_id"] == key[1]))[0]:
            rows = [pos.get(f"{int(fr)}_{s['pid'][i]}", -1) for fr in s["frames"][i]]
            ok = np.array(rows) >= 0
            kp[i, ok] = z["kp"][np.array(rows)[ok]]
    if missing:
        raise FileNotFoundError(f"missing pose files in {root}: {sorted(missing)[:5]} ... "
                                f"run scripts/extract_pose.py --model {src}")
    kp[..., 2] *= kp[..., 2] >= min_conf
    return kp


def load_openpose(s):
    from .pcpa_data import load_poses, pose_array
    p = pose_array(s, load_poses(sorted(set(map(str, s["set_id"])))))    # (N,16,36), [0,1] in the crop
    N, T, _ = p.shape
    op = p.reshape(N, T, 18, 2)
    kp = np.zeros((N, T, 17, 3), np.float32)
    for o, c in OP2COCO.items():
        kp[:, :, c, :2] = op[:, :, o]
        kp[:, :, c, 2] = (op[:, :, o] != 0).any(-1)
    return kp


def load_keypoints(s, src=None, smooth=None):
    src = src or os.environ.get("CW_POSE_SRC", DEFAULT_SRC)
    kp = load_openpose(s) if src == "openpose" else load_yolo(s, src)
    smooth = smooth if smooth is not None else os.environ.get("CW_POSE_SMOOTH", "")
    return temporal_cleanup(kp, smooth) if smooth else kp


LR_PAIRS = [(L_SH, R_SH), (L_EL, R_EL), (L_WR, R_WR), (L_HIP, R_HIP), (L_KN, R_KN), (L_AN, R_AN)]
SMOOTH_STEPS = ("swap", "fill", "sg", "sg7", "kalman")
KALMAN_R, KALMAN_Q = 0.015, 0.01     # measurement noise (~ measured jitter) and acceleration noise, box heights / frame


def _gap_mask(ok, max_gap=2):
    """(N,T,J) present after filling gaps of <= max_gap frames between detections."""
    out = ok.copy()
    T = ok.shape[1]
    for gap in range(1, max_gap + 1):
        for t in range(1, T - gap):
            hole = (~ok[:, t:t + gap]).all(1)
            out[:, t:t + gap] |= (ok[:, t - 1] & ok[:, t + gap] & hole)[:, None]
    return out


def _sg_edges(kp, w):
    from scipy.signal import savgol_coeffs
    ok = kp[..., 2] > 0
    T, h = kp.shape[1], w // 2
    xy = kp[..., :2].copy()
    for t in range(T):
        s = min(max(t - h, 0), T - w)
        c = savgol_coeffs(w, 2, pos=t - s, use="dot")
        win = ok[:, s:s + w].all(1)
        v = np.tensordot(c, kp[:, s:s + w, :, :2], axes=([0], [1]))
        xy[:, t] = np.where(win[..., None], v, xy[:, t])
    return xy


def _kalman(kp, r=KALMAN_R, q=KALMAN_Q):
    """RTS-smoothed (N,T,J,2) positions, constant-velocity model, unit time step."""
    N, T, J, _ = kp.shape
    ok, z = kp[..., 2] > 0, kp[..., :2].astype(np.float64)
    F = np.array([[1.0, 1.0], [0.0, 1.0]])
    Q = q ** 2 * np.array([[0.25, 0.5], [0.5, 1.0]])
    first = np.where(ok.any(1), ok.argmax(1), 0)                               # (N,J)
    x = np.zeros((N, J, 2, 2))                                                 # [..., coord, (pos, vel)]
    x[..., 0] = np.take_along_axis(z, first[:, None, :, None], 1)[:, 0]
    P = np.broadcast_to(np.diag([1.0, 0.1]), (N, J, 2, 2)).copy()
    xs_f, Ps_f, xs_p, Ps_p = [], [], [], []
    for t in range(T):
        if t > 0:
            x = x @ F.T
            P = F @ P @ F.T + Q
        xs_p.append(x.copy()); Ps_p.append(P.copy())
        R = r ** 2 / np.maximum(kp[:, t, :, 2], 0.3)                          # (N,J)
        S_ = P[..., 0, 0] + R
        K = P[..., :, 0] / S_[..., None]                                       # (N,J,2)
        m = ok[:, t][..., None, None]
        innov = z[:, t] - x[..., 0]                                            # (N,J,2)
        x = np.where(m, x + innov[..., None] * K[:, :, None, :], x)
        P = np.where(m, P - K[..., :, None] * P[..., None, 0, :], P)
        xs_f.append(x.copy()); Ps_f.append(P.copy())
    xs = xs_f[-1]
    out = np.zeros((N, T, J, 2))
    out[:, -1] = xs[..., 0]
    for t in range(T - 2, -1, -1):
        C_ = Ps_f[t] @ F.T @ np.linalg.inv(Ps_p[t + 1])                         # (N,J,2,2)
        xs = xs_f[t] + np.einsum("njab,njcb->njca", C_, xs - xs_p[t + 1])
        out[:, t] = xs[..., 0]
    return out.astype(np.float32)


def temporal_cleanup(kp, spec):
    """Clean (N,T,17,3) keypoint tracks over time; steps from CW_POSE_SMOOTH (see module docstring)."""
    steps = {t.strip() for t in spec.split("+") if t.strip()}
    bad = steps - set(SMOOTH_STEPS)
    if bad:
        raise ValueError(f"unknown CW_POSE_SMOOTH steps {sorted(bad)}; use {SMOOTH_STEPS}")
    kp = kp.copy()
    T = kp.shape[1]
    if "swap" in steps:
        for a, b in LR_PAIRS:
            for t in range(1, T):
                ok = (kp[:, t, [a, b], 2] > 0).all(-1) & (kp[:, t - 1, [a, b], 2] > 0).all(-1)
                pa, pb, ca, cb = kp[:, t - 1, a, :2], kp[:, t - 1, b, :2], kp[:, t, a, :2], kp[:, t, b, :2]
                keep = np.linalg.norm(ca - pa, axis=-1) + np.linalg.norm(cb - pb, axis=-1)
                swap = np.linalg.norm(cb - pa, axis=-1) + np.linalg.norm(ca - pb, axis=-1)
                m = ok & (swap < keep)
                kp[m, t, a], kp[m, t, b] = kp[m, t, b].copy(), kp[m, t, a].copy()
    if "fill" in steps:
        for gap in (1, 2):
            for t in range(1, T - gap):
                hole = (kp[:, t:t + gap, :, 2] == 0).all(1)
                m = (kp[:, t - 1, :, 2] > 0) & (kp[:, t + gap, :, 2] > 0) & hole       # (N,17)
                for k in range(gap):
                    w = (k + 1) / (gap + 1)
                    v = (1 - w) * kp[:, t - 1] + w * kp[:, t + gap]
                    kp[:, t + k] = np.where(m[..., None], v, kp[:, t + k])
    if "sg" in steps:
        from scipy.signal import savgol_coeffs
        c = savgol_coeffs(5, 2)                                        # centred 5-tap filter
        ok = kp[..., 2] > 0
        xy = kp[..., :2].copy()
        for t in range(2, T - 2):
            win = ok[:, t - 2:t + 3].all(1)                            # (N,17): all 5 frames detected
            v = np.tensordot(c, kp[:, t - 2:t + 3, :, :2], axes=([0], [1]))
            xy[:, t] = np.where(win[..., None], v, xy[:, t])
        kp[..., :2] = xy
    if "sg7" in steps:
        kp[..., :2] = _sg_edges(kp, 7)
    if "kalman" in steps:
        ok = kp[..., 2] > 0
        pres = _gap_mask(ok)
        sm = _kalman(kp)
        kp[..., :2] = np.where(pres[..., None], sm, kp[..., :2])
        conf = np.where(ok, kp[..., 2], 0.5)
        kp[..., 2] = np.where(pres, conf, 0)
    return kp


def _mid(kp, a, b):
    ok = (kp[..., a, 2] > 0) & (kp[..., b, 2] > 0)
    return (kp[..., a, :2] + kp[..., b, :2]) / 2, ok


def engineered(kp):
    """(N,T,N_ENG) intent features from shoulders / hips / nose / ankles / wrists, 0 where joints are missing."""
    sh, sh_ok = _mid(kp, L_SH, R_SH)
    hip, hip_ok = _mid(kp, L_HIP, R_HIP)
    an_ok = (kp[..., L_AN, 2] > 0) & (kp[..., R_AN, 2] > 0)
    torso = np.linalg.norm(sh - hip, axis=-1)
    t_ok = sh_ok & hip_ok & (torso > 1e-3)
    torso = np.where(t_ok, torso, 1.0)
    sh_w = np.abs(kp[..., L_SH, 0] - kp[..., R_SH, 0])
    width = np.where(t_ok, sh_w / torso, 0)
    lean = np.where(t_ok, (sh[..., 0] - hip[..., 0]) / torso, 0)
    nose_ok = sh_ok & (kp[..., NOSE, 2] > 0) & (sh_w > 1e-3)
    yaw = np.where(nose_ok, (kp[..., NOSE, 0] - sh[..., 0]) / np.maximum(sh_w, 1e-3), 0)
    leg = np.where(hip_ok & an_ok, np.abs(hip[..., 1] - (kp[..., L_AN, 1] + kp[..., R_AN, 1]) / 2), 1.0)
    stride = np.where(hip_ok & an_ok & (leg > 1e-3),
                      np.linalg.norm(kp[..., L_AN, :2] - kp[..., R_AN, :2], axis=-1) / np.maximum(leg, 1e-3), 0)
    wr_y = np.where(kp[..., [L_WR, R_WR], 2] > 0, kp[..., [L_WR, R_WR], 1], np.inf).min(-1)
    raise_ = np.where(t_ok & np.isfinite(wr_y), (sh[..., 1] - np.where(np.isfinite(wr_y), wr_y, 0)) / torso, 0)
    out = np.stack([width, lean, np.clip(yaw, -2, 2), np.clip(stride, 0, 2), np.clip(raise_, -2, 2)], -1)
    return out.astype(np.float32)


def feature_columns(spec=None):
    """Column indices of the POSE_DIM vector selected by a CW_POSE_FEATS spec (see module docstring)."""
    spec = spec if spec is not None else os.environ.get("CW_POSE_FEATS", "")
    toks = {t.strip() for t in spec.split("+") if t.strip()}
    bad = toks - set(BLOCKS) - set(PARTS)
    if bad:
        raise ValueError(f"unknown CW_POSE_FEATS tokens {sorted(bad)}; use {BLOCKS} and/or {tuple(PARTS)}")
    blocks = [b for b in BLOCKS if b in toks] or list(BLOCKS)
    parts = [p for p in PARTS if p in toks] or list(PARTS)
    joints = [JOINTS.index(j) for p in parts for j in PARTS[p]]
    eng = sorted(k for p in parts for k in ENG_PART[p])
    n = len(JOINTS)
    cols = []
    for j in sorted(joints):
        if "xy" in blocks: cols += [2 * j, 2 * j + 1]
        if "present" in blocks: cols += [2 * n + j]
        if "vel" in blocks: cols += [3 * n + 2 * j, 3 * n + 2 * j + 1]
    if "intent" in blocks:
        cols += [5 * n + k for k in eng]
    return sorted(cols)


def pose_features(s, src=None, verbose=True, spec=None):
    kp = load_keypoints(s, src)
    N, T = kp.shape[:2]
    sel = kp[:, :, JOINTS]                                              # (N,T,13,3)
    present = sel[..., 2] > 0
    xy = np.clip(sel[..., :2], -0.5, 1.5) * present[..., None]
    both = present[:, 1:] & present[:, :-1]
    vel = np.zeros_like(xy)
    vel[:, 1:] = np.clip((xy[:, 1:] - xy[:, :-1]) * C.FPS, -10, 10) * both[..., None]
    feats = np.concatenate([xy.reshape(N, T, -1), present.astype(np.float32), vel.reshape(N, T, -1) / 5,
                            engineered(kp)], -1).astype(np.float32)
    assert feats.shape[-1] == POSE_DIM and np.isfinite(feats).all()
    cols = feature_columns(spec)
    if verbose:
        parts = " ".join(f"{p} {(kp[:, :, j, 2] > 0).mean():.0%}" for p, j in PARTS.items())
        sel = os.environ.get("CW_POSE_FEATS", "") if spec is None else spec
        print(f"pose[{src or os.environ.get('CW_POSE_SRC', DEFAULT_SRC)}]: "
              f"{present.any(-1).mean():.1%} of frames with a pose; joints present: {parts}; "
              f"features '{sel or 'all'}' -> {len(cols)} dims")
    return feats[..., cols]
