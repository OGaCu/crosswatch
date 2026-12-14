"""Scene-context input groups from PIE's own annotations, plus future-trajectory targets for an auxiliary loss.

    python -m crosswatch.context          # -> data/cache/context_{train,val,test}.npz

Input groups (per observed frame, so (N, 16, D)); every value uses observed frames only:
  traffic (16, 16)  traffic lights (any red / green, state of the largest light, pedestrian signal),
                    crosswalk (present, distance from the pedestrian's feet, feet inside), pedestrian-crossing
                    and stop signs, vehicles (count, near the pedestrian), other pedestrians near the target
                    (count, how many stand still), and the same light / crosswalk cues gated by "ego stopped"
  ego     (16, 9)   vehicle IMU: accelerations X/Y/Z, gyro X/Y/Z, heading change, GPS speed and its change
  pdm     (16, 6)   GTransPDM-style box geometry: offset from the image centre line, displacement from the
                    first frame, movement towards the centre line, feet height, box-area ratio

Auxiliary target (training only, never an input):
  future  (12,)     pedestrian centre offset (dx, dy in box heights) at +5..+30 frames (6 steps), and
  fspeed  (6,)      ego speed at the same steps (km/h / 30). 30 frames <= the minimum time-to-event, so the
                    target exists for every sample and its availability says nothing about the label.

Traffic objects, signs, IMU and other pedestrians' boxes come from PIE annotations (like the pedestrian boxes
the benchmark already uses); a deployed system would need a detector and a light-state classifier.
Static per-pedestrian attributes (intention_prob, crossing_point, critical_point, ...) are never read.
"""
import contextlib
import io

import numpy as np

from . import config as C
from . import samples as S

TL_RED, TL_GREEN = 1, 3
GROUP_DIMS = {"traffic": 16, "ego": 9, "pdm": 6}
FUT_STEPS = (5, 10, 15, 20, 25, 30)


def _frame_index(objs):
    idx = {}
    for o in objs.values():
        for i, f in enumerate(o["frames"]):
            idx.setdefault(f, []).append((o, i))
    return idx


def _area(b):
    return max(b[2] - b[0], 0) * max(b[3] - b[1], 0)


def _traffic_frame(objs, peds, me, f, box, stopped):
    x1, y1, x2, y2 = box
    h = max(y2 - y1, 1.0)
    cx, foot = (x1 + x2) / 2, y2
    tl = [(o, i) for o, i in objs if o["obj_class"] == "traffic_light"]
    reg = [(o, i) for o, i in tl if o["obj_type"] != 2]
    pedtl = [(o, i) for o, i in tl if o["obj_type"] == 2]
    red = float(any(o["state"][i] == TL_RED for o, i in reg))
    green = float(any(o["state"][i] == TL_GREEN for o, i in reg))
    big = max(reg, key=lambda oi: _area(oi[0]["bbox"][oi[1]]), default=None)
    big_state = big[0]["state"][big[1]] if big else 0
    cw = [o["bbox"][i] for o, i in objs if o["obj_class"] == "crosswalk"]
    if cw:
        d = min(np.hypot(max(b[0] - cx, 0, cx - b[2]), max(b[1] - foot, 0, foot - b[3])) / h for b in cw)
    else:
        d = 10.0
    signs = [o["obj_type"] for o, i in objs if o["obj_class"] == "sign"]
    veh = [o["bbox"][i] for o, i in objs if o["obj_class"] == "vehicle"]
    near = [(o, i) for o, i in peds if o is not me and abs((o["bbox"][i][0] + o["bbox"][i][2]) / 2 - cx) < 3 * h]
    still = 0
    for o, i in near:
        j = max(i - 15, 0)
        if i > j:
            b0, b1 = o["bbox"][j], o["bbox"][i]
            still += abs((b1[0] + b1[2]) / 2 - (b0[0] + b0[2]) / 2) / max(b1[3] - b1[1], 1) < 0.2
    cw_d = np.log1p(min(d, 10.0)) / 2.4
    return [red, green, float(big_state == TL_RED), float(big_state == TL_GREEN), np.log1p(len(reg)) / 2,
            float(any(o["state"][i] == TL_GREEN for o, i in pedtl)),
            float(any(o["state"][i] == TL_RED for o, i in pedtl)),
            float(len(cw) > 0), cw_d, float(d < 0.05),
            float(any(s in (0, 1, 2, 3) for s in signs)), float(4 in signs),
            np.log1p(len(veh)) / 2, np.log1p(len(near)) / 2, np.log1p(still) / 2,
            # explicit "ego stopped" interactions: the cue that matters most when the box is not moving
            stopped * (red - green)]


def build(split, imdb=None):
    s = S.load(split)
    if imdb is None:
        imdb = C.pie_interface()(data_path=str(C.PIE_PATH))
    with contextlib.redirect_stdout(io.StringIO()):
        db = imdb.generate_database()
    N, T = s["frames"].shape
    out = {g: np.zeros((N, T, d), np.float32) for g, d in GROUP_DIMS.items()}
    future = np.zeros((N, 2 * len(FUT_STEPS)), np.float32)
    fspeed = np.zeros((N, len(FUT_STEPS)), np.float32)
    cache = {}
    for n in range(N):
        key = (str(s["set_id"][n]), str(s["vid_id"][n]))
        if key not in cache:
            v = db[key[0]][key[1]]
            cache[key] = (v, _frame_index(v["traffic_annotations"]), _frame_index(v["ped_annotations"]))
        v, tidx, pidx = cache[key]
        me = v["ped_annotations"][str(s["pid"][n])]
        frames, bbox, spd = s["frames"][n], s["bbox"][n].astype(np.float64), s["speed"][n]
        va = v["vehicle_annotations"]
        for t, f in enumerate(frames):
            f = int(f)
            out["traffic"][n, t] = _traffic_frame(tidx.get(f, []), pidx.get(f, []), me, f, bbox[t], float(spd[t] < 1))
            # heading and GPS are logged at a low rate: measure their change since the first observed frame
            a, a0 = va[f], va[int(frames[0])]
            dh = (a["heading_angle"] - a0["heading_angle"] + 180) % 360 - 180
            out["ego"][n, t] = np.clip([a["accX"] * 3, a["accY"] + 1, a["accZ"] * 2,
                                        a["gyroX"] / 10, a["gyroY"] / 10, a["gyroZ"] / 10, dh / 10,
                                        a["GPS_speed"] / 30, (a["GPS_speed"] - a0["GPS_speed"]) / 5], -3, 3)
        # pdm: box geometry relative to the image centre line (the ego lane, roughly)
        xs, h = (bbox[:, 0] + bbox[:, 2]) / 2, np.maximum(bbox[:, 3] - bbox[:, 1], 1)
        off = np.abs(xs - C.IMG_W / 2) / C.IMG_W
        ar = (bbox[:, 2] - bbox[:, 0]) * h
        out["pdm"][n] = np.stack([off * 4, (xs - xs[0]) / h, (bbox[:, 3] - bbox[0, 3]) / h,
                                  (off[0] - off) * C.IMG_W / h, bbox[:, 3] / C.IMG_H, np.log(ar / ar[0]) * 2], -1)
        # future targets (training only)
        last = int(frames[-1])
        fidx = {f: i for i, f in enumerate(me["frames"])}
        c0 = np.array([xs[-1], (bbox[-1, 1] + bbox[-1, 3]) / 2])
        for k, step in enumerate(FUT_STEPS):
            j = fidx.get(last + step)
            if j is None:                                     # gap in the track: keep the last known offset
                future[n, 2 * k:2 * k + 2] = future[n, 2 * k - 2:2 * k] if k else 0
            else:
                b = me["bbox"][j]
                future[n, 2 * k:2 * k + 2] = (np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]) - c0) / h[-1]
            fspeed[n, k] = va[last + step]["OBD_speed"] / 30 if (last + step) in va else spd[-1] / 30
    np.savez_compressed(C.CACHE_DIR / f"context_{split}.npz", future=future, fspeed=fspeed, **out)
    pos = s["label"] == 1
    print(f"{split:5s}: {N} samples | red light visible: crossers {out['traffic'][pos, -1, 0].mean():.2f} "
          f"non-crossers {out['traffic'][~pos, -1, 0].mean():.2f} | crosswalk present "
          f"{out['traffic'][:, -1, 7].mean():.2f}")


def load(split, groups):
    z = np.load(C.CACHE_DIR / f"context_{split}.npz")
    return {g: z[g] for g in groups}


def main():
    imdb = C.pie_interface()(data_path=str(C.PIE_PATH))
    for split in ("train", "val", "test"):
        build(split, imdb)


if __name__ == "__main__":
    main()
