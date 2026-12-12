"""Train a model on cached DINOv2 features; early-stop on validation AUC; score on test.

    python scripts/train.py --model gru --name dinov2_gru
    python scripts/train.py --model transformer --name dinov2_tf
    python scripts/train.py --model gru --inputs ped,motion --name ablate_no_context
    python scripts/train.py --model gru --seeds 0,1,2          # report mean +- std across seeds
    python scripts/train.py --model gru --inputs ped,ctx,motion,depth --opt --name opt_gru   # regularised recipe

--opt turns on the anti-overfitting recipe (each part also has its own flag):
    PCA 48 dims per DINOv2 group, group dropout 0.3, feature noise 0.1, label smoothing 0.05,
    d_model 64, dropout 0.3, weight decay 0.2, EMA of weights, late fusion (motion + gated rest),
    checkpoint chosen by validation loss, early stop after 4 epochs without improvement, max 20 epochs,
    decision threshold tuned on validation (max (F1 + balanced accuracy) / 2).

Writes runs/<name>[_s<seed>]/{best.pt, test_preds.csv, metrics.json}.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crosswatch.device import get_device, sync  # noqa: E402  (sets MPS fallback before torch import)
from crosswatch import config as C  # noqa: E402
from crosswatch import metrics as M  # noqa: E402
from crosswatch.data import CrossingDataset, apply_pca, fit_pca  # noqa: E402
from crosswatch.models import MODELS, build_model  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402


def to_dev(x, dev):
    return {k: v.to(dev, non_blocking=True) for k, v in x.items()}


@torch.no_grad()
def predict(model, loader, dev):
    model.eval()
    return np.concatenate([torch.sigmoid(model(to_dev(x, dev))).float().cpu().numpy() for x, _ in loader])


@torch.no_grad()
def latency_ms(model, ds, dev, n=50):
    """Per-sample latency of the trainable part (features cached), batch size 1."""
    model.eval()
    x, _ = ds[0]
    x = to_dev({k: v[None] for k, v in x.items()}, dev)
    for _ in range(5): model(x)
    sync(dev)
    t = time.perf_counter()
    for _ in range(n): model(x)
    sync(dev)
    return (time.perf_counter() - t) / n * 1000


def best_threshold(y, p):
    """Threshold on validation maximising (F1 + balanced accuracy) / 2: F1 alone trades away auc_pab
    (= balanced accuracy for hard predictions), the paper's headline metric."""
    cands = np.unique(np.quantile(p, np.linspace(0.02, 0.98, 97)))
    obj = [(lambda r: r["f1"] + r["bacc"])(M.scores(y, p, t)) for t in cands]
    return float(cands[int(np.argmax(obj))])


def shift_to_half(p, thr):
    """Monotone recalibration so that `thr` maps to 0.5: AUC unchanged, thresholded metrics use `thr`.
    Lets compare.py / demo.py keep using 0.5 on the saved CSVs."""
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-7, 1 - 1e-7)
    logit = np.log(p / (1 - p)) - np.log(thr / (1 - thr))
    return 1 / (1 + np.exp(-logit))


def distill_targets(tr, teacher, alpha):
    """Replace the train targets by alpha * teacher probability + (1 - alpha) * hard label (val/test untouched)."""
    import pandas as pd
    soft = pd.read_csv(C.RUNS_DIR / teacher / "train_soft.csv", dtype={"pid": str})
    look = {(r.set_id, r.vid_id, r.pid, int(r.last_frame)): r.prob for r in soft.itertuples()}
    s = tr.s
    keys = zip(s["set_id"], s["vid_id"], s["pid"].astype(str), s["frames"][:, -1].astype(int))
    t = np.array([look[(str(a), str(b), c, int(d))] for a, b, c, d in keys], np.float32)
    tr.y = (alpha * t + (1 - alpha) * tr.y).astype(np.float32)
    print(f"distillation from {teacher}: alpha {alpha}, mean target {tr.y.mean():.3f}")


def run(a, seed, data):
    torch.manual_seed(seed); np.random.seed(seed)
    dev = get_device(a.device)
    tr, va, te = data
    model = build_model(a.model, tr.dims(), fusion=a.fusion, d_model=a.d_model, dropout=a.dropout, layers=a.layers,
                        group_drop=a.group_drop, feat_noise=a.feat_noise,
                        **({"gate_init": a.gate_init} if a.fusion == "late" else {})).to(dev)
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(a.ema)) if a.ema > 0 else None
    evalm = lambda: ema.module if ema is not None else model  # noqa: E731
    if a.gate_lr_mult != 1 and getattr(model, "gate", None) is not None:      # late-fusion gate learns faster
        rest = [p for n, p in model.named_parameters() if n != "gate"]
        opt = torch.optim.AdamW([{"params": rest}, {"params": [model.gate], "lr": a.lr * a.gate_lr_mult}],
                                lr=a.lr, weight_decay=a.wd)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    pos = tr.y.mean()
    pw = torch.tensor((1 - pos) / pos, device=dev)                   # class balance
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pw)
    mk = lambda ds, sh: DataLoader(ds, batch_size=a.batch, shuffle=sh, num_workers=a.workers)  # noqa: E731
    ltr, lva, lte = mk(tr, True), mk(va, False), mk(te, False)

    name = a.name + (f"_s{seed}" if len(a.seed_list) > 1 else "")
    run_dir = C.RUNS_DIR / name
    run_dir.mkdir(parents=True, exist_ok=True)
    best, bad, best_ep, hist = -np.inf, 0, 0, []
    for ep in range(a.epochs):
        model.train(); tot = 0
        for x, y in ltr:
            x, y = to_dev(x, dev), y.to(dev)
            yt = y * (1 - a.label_smooth) + 0.5 * a.label_smooth
            loss = loss_fn(model(x), yt)
            if "behavior" in x and hasattr(model, "aux_loss"):      # auxiliary behaviour targets (train only)
                loss = loss + model.aux_loss(x)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); tot += loss.item() * len(y)
            if ema is not None:
                ema.update_parameters(model)
        sched.step()
        pv = predict(evalm(), lva, dev)
        val = M.scores(va.y, pv)
        pt = torch.tensor(np.clip(pv, 1e-6, 1 - 1e-6), dtype=torch.float64)
        vloss = F.binary_cross_entropy(pt, torch.tensor(va.y, dtype=torch.float64)).item()
        auc = val["auc"] if not np.isnan(val["auc"]) else val["acc"]
        hist.append(auc)
        crit = {"auc": auc, "loss": -vloss, "auc_ma3": float(np.mean(hist[-3:]))}[a.select]
        gate = f"  gate {model.gate.item():+.3f}" if getattr(model, "aux", None) is not None else ""
        print(f"[{name}] ep {ep + 1:3d} loss {tot / len(tr):.4f}  val loss {vloss:.4f} auc {val['auc']:.3f} "
              f"f1 {val['f1']:.3f}{gate}")
        if crit > best:
            best, bad, best_ep = crit, 0, ep + 1
            torch.save({"model": evalm().state_dict(), "args": {k: v for k, v in vars(a).items() if k != "pca_state"},
                        "dims": tr.dims(), "pca": a.pca_state},
                       run_dir / "best.pt")
        else:
            bad += 1
            if bad >= a.patience:
                print(f"[{name}] early stop: no val {a.select} improvement for {a.patience} epochs "
                      f"(best epoch {best_ep})"); break

    final = evalm()
    final.load_state_dict(torch.load(run_dir / "best.pt", map_location=dev, weights_only=False)["model"])
    pv, pt = predict(final, lva, dev), predict(final, lte, dev)
    thr = best_threshold(va.y, pv) if a.tune_thr else 0.5
    if a.tune_thr:
        pv, pt = shift_to_half(pv, thr), shift_to_half(pt, thr)
    M.save_predictions(run_dir / "val_preds.csv", va.s, pv)
    df = M.save_predictions(run_dir / "test_preds.csv", te.s, pt)
    res = M.evaluate(df)
    extra = {"model": a.model, "inputs": a.inputs, "seed": seed, "best_val": best, "best_epoch": best_ep,
             "select": a.select, "threshold": thr, "fusion": a.fusion,
             "params": sum(p.numel() for p in model.parameters()),
             "latency_ms_per_sample_excl_backbone": latency_ms(final, te, dev)}
    if getattr(final, "aux", None) is not None:
        extra["gate"] = final.gate.item()
    if a.teacher:
        extra.update(teacher=a.teacher, kd_alpha=a.kd_alpha)
    M.save_metrics(run_dir / "metrics.json", res, extra)
    print(f"[{name}] TEST (thr {thr:.3f})", M.fmt(res["overall"]))
    return res["overall"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS), default="gru")
    ap.add_argument("--inputs", default="ped,ctx,scene,motion")
    ap.add_argument("--emb", default="dinov2_vits14")
    ap.add_argument("--name", default=None)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--d-model", dest="d_model", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--device", default="auto", help="auto = cuda > mps > cpu")
    # --- anti-overfitting options (optimize branch); defaults reproduce the v1 runs ---
    ap.add_argument("--opt", action="store_true", help="regularised recipe, see the docstring")
    ap.add_argument("--pca", type=int, default=0, help="PCA dims per DINOv2 group, fit on train (0 = off)")
    ap.add_argument("--group-drop", dest="group_drop", type=float, default=0.0)
    ap.add_argument("--feat-noise", dest="feat_noise", type=float, default=0.0)
    ap.add_argument("--label-smooth", dest="label_smooth", type=float, default=0.0)
    ap.add_argument("--ema", type=float, default=0.0, help="EMA decay of weights for eval (0 = off)")
    ap.add_argument("--fusion", choices=["early", "late"], default="early")
    ap.add_argument("--gate-init", dest="gate_init", type=float, default=0.0,
                    help="late fusion: initial gate on the non-motion model (0 = original recipe)")
    ap.add_argument("--gate-lr-mult", dest="gate_lr_mult", type=float, default=1.0,
                    help="late fusion: learning-rate multiplier for the gate only (1 = original recipe)")
    ap.add_argument("--select", choices=["auc", "loss", "auc_ma3"], default="auc",
                    help="validation criterion for checkpoint choice and early stopping")
    ap.add_argument("--tune-thr", dest="tune_thr", action="store_true", help="threshold = max (F1 + bacc) / 2 on val")
    ap.add_argument("--teacher", default=None,
                    help="knowledge distillation: run under runs/ with train_soft.csv (scripts/teacher_soft_labels.py); "
                         "train targets become kd_alpha * teacher prob + (1 - kd_alpha) * label. Off by default.")
    ap.add_argument("--kd-alpha", dest="kd_alpha", type=float, default=0.5)
    a = ap.parse_args()
    if a.opt:
        user = {k.split("=")[0].lstrip("-").replace("-", "_") for k in sys.argv[1:] if k.startswith("--")}
        recipe = dict(pca=48, group_drop=0.3, feat_noise=0.1, label_smooth=0.05, d_model=64, dropout=0.3,
                      wd=0.2, ema=0.99, fusion="late", select="loss", patience=4, epochs=20, tune_thr=True)
        for k, v in recipe.items():
            if k not in user:                       # explicit flags win over the recipe
                setattr(a, k, v)
    a.seed_list = [int(s) for s in a.seeds.split(",")]
    a.name = a.name or f"dinov2_{a.model}"
    inputs = a.inputs.split(",")
    data = [CrossingDataset(s, inputs, a.emb) for s in ("train", "val", "test")]
    if a.teacher:
        distill_targets(data[0], a.teacher, a.kd_alpha)
    a.pca_state = None
    if a.pca:
        pca = fit_pca(data[0], a.pca)
        for ds in data:
            apply_pca(ds, pca)
        a.pca_state = pca or None                    # {group: (mean, components)} stored in best.pt
    print(f"{a.model} on {get_device(a.device)}: train {len(data[0])}  val {len(data[1])}  test {len(data[2])}  "
          f"inputs {data[0].dims()}")
    res = [run(a, s, data) for s in a.seed_list]
    if len(res) > 1:
        print("mean +- std over seeds:", {k: f"{np.mean([r[k] for r in res]):.3f}+-{np.std([r[k] for r in res]):.3f}"
                                           for k in ("acc", "f1", "auc", "auc_pab", "recall@fpr0.1")})


if __name__ == "__main__":
    main()
