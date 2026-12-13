"""Unit checks for crosswatch/pose.py on hand-made skeletons (no data needed).

    python tests/test_pose_features.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crosswatch import pose as P  # noqa: E402


def skeleton(facing=True, stride=0.0, wrist_up=False, nose_dx=0.0):
    """One standing person in box coordinates (0..1), all joints confident."""
    kp = np.zeros((17, 3), np.float32)
    half = 0.15 if facing else 0.0                                       # shoulder half-width
    kp[P.NOSE] = [0.5 + nose_dx, 0.1, 1]
    kp[P.L_SH], kp[P.R_SH] = [0.5 + half, 0.25, 1], [0.5 - half, 0.25, 1]
    kp[P.L_EL], kp[P.R_EL] = [0.6, 0.4, 1], [0.4, 0.4, 1]
    kp[P.L_WR], kp[P.R_WR] = [0.6, 0.1 if wrist_up else 0.55, 1], [0.4, 0.55, 1]
    kp[P.L_HIP], kp[P.R_HIP] = [0.55, 0.55, 1], [0.45, 0.55, 1]
    kp[P.L_KN], kp[P.R_KN] = [0.55, 0.75, 1], [0.45, 0.75, 1]
    kp[P.L_AN], kp[P.R_AN] = [0.5 + stride / 2, 0.95, 1], [0.5 - stride / 2, 0.95, 1]
    return kp


def eng(**kw):
    return P.engineered(skeleton(**kw)[None, None])[0, 0]        # width, lean, yaw, stride, wrist-raise


def main():
    assert P.POSE_DIM == 70
    # orientation: facing the camera -> wide shoulders; side-on -> ~0
    assert eng(facing=True)[0] > 0.5 and eng(facing=False)[0] < 0.05
    # stride grows when the feet are apart
    assert eng(stride=0.3)[3] > eng(stride=0.0)[3] + 0.5
    # raised wrist
    assert eng(wrist_up=True)[4] > 0 > eng(wrist_up=False)[4]
    # head yaw sign follows the nose offset
    assert eng(nose_dx=0.1)[2] > 0 > eng(nose_dx=-0.1)[2]
    # missing joints -> engineered terms 0, never NaN
    kp = skeleton()[None, None].copy(); kp[..., 2] = 0
    assert np.all(P.engineered(kp) == 0)
    # full feature vector: shape, finite, velocity only where joints exist in consecutive frames
    seq = np.stack([skeleton(stride=0.02 * t) for t in range(16)])[None]   # (1,16,17,3), feet opening
    seq[0, 5, :, 2] = 0                                                     # frame 5: no pose
    feats = pose_from_kp(seq)
    assert feats.shape == (1, 16, P.POSE_DIM) and np.isfinite(feats).all()
    n = len(P.JOINTS)
    assert feats[0, 5, :2 * n].sum() == 0 and feats[0, 5, 2 * n:3 * n].sum() == 0          # missing frame zeroed
    vel = feats[0, :, 3 * n:5 * n]
    assert np.all(vel[5] == 0) and np.all(vel[6] == 0) and np.abs(vel[8]).sum() > 0         # no velocity across gap
    # feature subsets for ablations
    n = len(P.JOINTS)
    assert P.feature_columns("") == list(range(P.POSE_DIM))
    assert P.feature_columns("intent") == list(range(5 * n, P.POSE_DIM))
    assert len(P.feature_columns("intent+vel")) == 5 + 2 * n
    assert len(P.feature_columns("feet")) == 4 * 5 + 1                  # knees + ankles, all blocks, + stride
    assert len(P.feature_columns("torso")) == 4 * 5 + 2                 # shoulders + hips, + orientation, lean
    assert len(P.feature_columns("head")) == 1 * 5 + 1                  # nose + head yaw
    assert len(P.feature_columns("arms")) == 4 * 5 + 1                  # elbows + wrists + wrist raise
    assert P.feature_columns("feet+intent") == [5 * n + 3]               # stride only
    try:
        P.feature_columns("legs"); raise AssertionError("bad token accepted")
    except ValueError:
        pass
    # temporal clean-up (CW_POSE_SMOOTH)
    rng = np.random.default_rng(0)
    clean = np.stack([skeleton(stride=0.02 * t) for t in range(16)])[None]
    noisy = clean.copy(); noisy[..., :2] += rng.normal(0, 0.02, noisy[..., :2].shape)
    sm = P.temporal_cleanup(noisy, "sg")
    assert np.abs(sm[..., 2:-2, :, :2] - clean[..., 2:-2, :, :2]).mean() < \
        np.abs(noisy[..., 2:-2, :, :2] - clean[..., 2:-2, :, :2]).mean()                      # less noise
    sw = clean.copy(); sw[0, 7, [P.L_AN, P.R_AN]] = sw[0, 7, [P.R_AN, P.L_AN]]               # ankles swapped
    assert np.allclose(P.temporal_cleanup(sw, "swap"), clean)
    gap = clean.copy(); gap[0, 7:9, P.NOSE, 2] = 0
    filled = P.temporal_cleanup(gap, "fill")
    assert (filled[0, 7:9, P.NOSE, 2] > 0).all() and np.allclose(filled[0, 7:9, P.NOSE, :2], clean[0, 7:9, P.NOSE, :2])
    long_gap = clean.copy(); long_gap[0, 4:7, P.NOSE, 2] = 0                                    # 3 frames: kept missing
    assert (P.temporal_cleanup(long_gap, "fill")[0, 4:7, P.NOSE, 2] == 0).all()
    assert np.array_equal(P.temporal_cleanup(clean, "swap+fill+sg")[..., 2], clean[..., 2])
    for st in ("sg7", "swap+kalman"):
        out = P.temporal_cleanup(noisy, st)
        assert np.abs(out[..., :2] - clean[..., :2]).mean() < np.abs(noisy[..., :2] - clean[..., :2]).mean(), st
    kg = P.temporal_cleanup(gap, "kalman")                                   # Kalman fills the 2-frame gap
    assert (kg[0, 7:9, P.NOSE, 2] > 0).all() and np.abs(kg[0, 7:9, P.NOSE, :2] - clean[0, 7:9, P.NOSE, :2]).max() < 0.02
    assert (P.temporal_cleanup(long_gap, "kalman")[0, 4:7, P.NOSE, 2] == 0).all()
    try:
        P.temporal_cleanup(clean, "blur"); raise AssertionError("bad step accepted")
    except ValueError:
        pass
    print("test_pose_features: all checks passed")


def pose_from_kp(kp):
    orig = P.load_keypoints
    P.load_keypoints = lambda s, src=None, smooth=None: kp
    try:
        return P.pose_features({"frames": np.zeros(kp.shape[:2])}, src="unit", verbose=False)
    finally:
        P.load_keypoints = orig


if __name__ == "__main__":
    main()
