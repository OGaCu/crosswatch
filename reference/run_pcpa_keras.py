"""Train + test PCPA with PedestrianActionBenchmark's own code, on the shared sample protocol.

Runs in the PAB (TensorFlow) environment. Equivalent to `python train_test.py -c config_files/PCPA.yaml`
for PIE, except that:
  * tracks can be restricted with --videos (same filter as crosswatch.samples, for smoke tests),
  * test predictions are exported in the shared CSV format and scored with crosswatch.metrics.

    python reference/run_pcpa_keras.py                       # paper settings: 80 epochs, lr 1e-6, batch 8
    python reference/run_pcpa_keras.py --test-only runs/pcpa/<dir>/pab_model   # re-score a trained model
"""
import argparse
import copy
import os
import pickle
import sys
from pathlib import Path

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crosswatch import config as C  # noqa: E402
from crosswatch import metrics as M  # noqa: E402
from crosswatch import samples as S  # noqa: E402

import numpy as np  # noqa: E402
import yaml  # noqa: E402


def pab_configs(epochs=None, lr=None, batch=None):
    """Reproduce train_test.run()'s config assembly for dataset 'pie'."""
    with open(C.PAB_DIR / "config_files" / "configs_default.yaml") as f:
        cfg = yaml.safe_load(f)
    with open(C.PAB_DIR / "config_files" / "PCPA.yaml") as f:
        mcfg = yaml.safe_load(f)
    for k in ["model_opts", "net_opts"]:
        cfg[k].update(mcfg.get(k, {}))
    i = mcfg["exp_opts"]["datasets"].index("pie")
    cfg["data_opts"]["min_track_size"] = cfg["model_opts"]["obs_length"] + cfg["model_opts"]["time_to_event"][1]
    cfg["data_opts"]["sample_type"] = "all"
    cfg["model_opts"].update(overlap=0.6, dataset="pie")
    cfg["train_opts"].update(batch_size=8,                                   # forced for PCPA in train_test.py
                             lr=mcfg["exp_opts"]["lr"][i], epochs=mcfg["exp_opts"]["epochs"][i])
    if epochs: cfg["train_opts"]["epochs"] = epochs
    if lr: cfg["train_opts"]["lr"] = lr
    if batch: cfg["train_opts"]["batch_size"] = batch
    # guard: the shared protocol must be what PAB uses
    mo = cfg["model_opts"]
    assert mo["obs_length"] == C.OBS_LEN and tuple(mo["time_to_event"]) == C.TTE and mo["overlap"] == C.OVERLAP
    assert {k: cfg["data_opts"][k] for k in C.PAB_DATA_OPTS} == C.PAB_DATA_OPTS
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", default="")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--test-only", default=None, help="folder with model.h5 + configs.yaml from a previous run")
    ap.add_argument("--name", default="pcpa_keras")
    a = ap.parse_args()
    videos = [v for v in a.videos.split(",") if v] or None

    cfg = pab_configs(a.epochs, a.lr, a.batch)
    imdb = C.pie_interface()(data_path=str(C.PIE_PATH))
    raw_train = S.load_raw("train", imdb, videos)
    raw_test = S.load_raw("test", imdb, videos)

    cwd = os.getcwd()
    os.chdir(C.PAB_DIR)                     # PAB uses paths relative to its folder (data/features, models/)
    sys.path.insert(0, str(C.PAB_DIR))
    try:
        from action_predict import action_prediction
        method = action_prediction("PCPA")(**cfg["net_opts"])
        if a.test_only:
            model_dir = str(Path(cwd, a.test_only).resolve())
        else:
            model_dir = method.train(copy.deepcopy(raw_train), None, **cfg["train_opts"],
                                     model_opts=copy.deepcopy(cfg["model_opts"]))
            model_dir = str(Path(model_dir).resolve())
        method.test(copy.deepcopy(raw_test), model_dir)
        with open(os.path.join(model_dir, "test_output.pkl"), "rb") as f:
            out = pickle.load(f)
    finally:
        os.chdir(cwd)

    # Align PAB's outputs with the shared index (same order by construction; verify anyway)
    test = S.build("test", imdb, videos)
    assert len(out["y"]) == len(test["label"]), (len(out["y"]), len(test["label"]))
    assert np.array_equal(np.asarray(out["gt"]).reshape(-1), test["label"])
    assert np.array_equal(np.asarray(out["pid"])[:, 0, 0], test["pid"])

    run_dir = C.RUNS_DIR / a.name
    run_dir.mkdir(parents=True, exist_ok=True)
    df = M.save_predictions(run_dir / "test_preds.csv", test, np.asarray(out["y"]).reshape(-1))
    res = M.evaluate(df)
    M.save_metrics(run_dir / "metrics.json", res, {"model": "PCPA (PAB)", "pab_model_dir": model_dir,
                                                   "train_opts": cfg["train_opts"]})
    print("PCPA test:", M.fmt(res["overall"]))
    print("saved", run_dir)


if __name__ == "__main__":
    main()
