"""PIE per-frame behaviour labels used as AUXILIARY TRAINING TARGETS only (never as model inputs).

    python -m crosswatch.behavior          # -> data/cache/behavior_{train,val,test}.npz, (N, 16, 2) uint8

Channels: walking (PIE `action` = 1) and looking (PIE `look` = 1) for every observed frame of every sample.
`gesture` is too rare (~0.2% of frames) and `cross` is too close to the target, so neither is used.

CrossingDataset attaches these to the batch only when CW_AUX_BEHAVIOR=1 and only for the train split, so val/test
batches never contain them. Models read them only inside `aux_loss` during training.
"""
import numpy as np

from . import config as C
from . import samples as S

NAMES = ("walking", "looking")
_FIELDS = ("action", "look")


def build(split, db=None):
    db = db or C.pie_interface()(data_path=str(C.PIE_PATH)).generate_database()
    s = S.load(split)
    N, T = s["frames"].shape
    out = np.zeros((N, T, len(_FIELDS)), np.uint8)
    for i, (set_id, vid_id, pid) in enumerate(zip(s["set_id"], s["vid_id"], s["pid"])):
        an = db[str(set_id)][str(vid_id)]["ped_annotations"][str(pid)]
        pos = {f: j for j, f in enumerate(an["frames"])}
        for t, f in enumerate(s["frames"][i]):
            j = pos[int(f)]
            out[i, t] = [an["behavior"][k][j] for k in _FIELDS]
    np.savez_compressed(C.CACHE_DIR / f"behavior_{split}.npz", y=out)
    print(f"{split:5s}: {N} samples, " + ", ".join(f"{n} {out[..., k].mean():.1%}" for k, n in enumerate(NAMES)))
    return out


def load(split):
    f = C.CACHE_DIR / f"behavior_{split}.npz"
    if not f.exists():
        raise FileNotFoundError(f"{f} missing - run python -m crosswatch.behavior")
    return np.load(f)["y"]


def main():
    db = C.pie_interface()(data_path=str(C.PIE_PATH)).generate_database()
    for split in ("train", "val", "test"):
        build(split, db)


if __name__ == "__main__":
    main()
