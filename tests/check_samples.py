"""Check our sample index is exactly PedestrianActionBenchmark's (count, order, labels, boxes, speed, TTE).

PAB's windowing code (ActionPredict.get_data_sequence) is pure numpy but lives in a module that imports
TensorFlow, so this test lifts that one function out of PAB's source and runs it - no TensorFlow needed.

    python tests/check_samples.py [--splits train,val,test] [--videos setXX/video_XXXX,...]
"""
import argparse
import ast
import copy
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crosswatch import config as C  # noqa: E402
from crosswatch import samples as S  # noqa: E402


def pab_get_data_sequence():
    src = (C.PAB_DIR / "action_predict.py").read_text()
    tree = ast.parse(src)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ActionPredict")
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "get_data_sequence")
    ns = {"np": np}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "pab_get_data_sequence", "exec"), ns)
    return ns["get_data_sequence"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="train,val,test")
    ap.add_argument("--videos", default="")
    a = ap.parse_args()
    videos = [v for v in a.videos.split(",") if v] or None
    pab_fn = pab_get_data_sequence()
    imdb = C.pie_interface()(data_path=str(C.PIE_PATH))
    opts = {"obs_length": C.OBS_LEN, "time_to_event": list(C.TTE), "overlap": C.OVERLAP,
            "normalize_boxes": False, "balance_data": False}            # PCPA's settings
    ok = True
    for split in a.splits.split(","):
        raw = S.load_raw(split, imdb, videos)
        ours = S.to_arrays(S.windows(raw))
        import contextlib, io  # noqa: E401
        with contextlib.redirect_stdout(io.StringIO()):
            pab, neg, pos = pab_fn(None, split, copy.deepcopy(raw), opts)
        checks = {
            "count": len(pab["crossing"]) == len(ours["label"]),
            "label": np.array_equal(pab["crossing"][:, 0], ours["label"]),
            "pid": np.array_equal(pab["ped_id"][:, 0, 0], ours["pid"]),
            "bbox": np.allclose(pab["box_org"].astype(float), ours["bbox"], atol=1e-3),
            "speed": np.allclose(pab["speed"][..., 0].astype(float), ours["speed"], atol=1e-3),
            "tte": np.array_equal(np.array(pab["tte"])[:, 0], ours["tte"]),
            "frames": np.array_equal(np.vectorize(lambda p: int(Path(p).stem))(pab["image"]), ours["frames"]),
        }
        ok &= all(checks.values())
        print(f"{split:5s}: {len(ours['label']):5d} samples ({pos} crossing / {neg} not) ->",
              "IDENTICAL to PAB" if all(checks.values()) else f"MISMATCH {checks}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
