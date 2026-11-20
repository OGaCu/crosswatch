"""Train a model on cached DINOv2 features; early-stop on validation AUC; score on test.

    python scripts/train.py --model gru --name dinov2_gru
    python scripts/train.py --model transformer --name dinov2_tf
    python scripts/train.py --model gru --inputs ped,motion --name ablate_no_context
    python scripts/train.py --model gru --seeds 0,1,2          # report mean +- std across seeds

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
from crosswatch.data import CrossingDataset  # noqa: E402
from crosswatch.models import MODELS  # noqa: E402

import torch  # noqa: E402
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


def run(a, seed, data):
    torch.manual_seed(seed); np.random.seed(seed)
    dev = get_device(a.device)
    tr, va, te = data
    model = MODELS[a.model](tr.dims(), d_model=a.d_model, dropout=a.dropout, layers=a.layers).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    pos = tr.y.mean()
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - pos) / pos, device=dev))  # class balance
    mk = lambda ds, sh: DataLoader(ds, batch_size=a.batch, shuffle=sh, num_workers=a.workers)  # noqa: E731
    ltr, lva, lte = mk(tr, True), mk(va, False), mk(te, False)

    name = a.name + (f"_s{seed}" if len(a.seed_list) > 1 else "")
    run_dir = C.RUNS_DIR / name
    run_dir.mkdir(parents=True, exist_ok=True)
    best, bad = -1, 0
    for ep in range(a.epochs):
        model.train(); tot = 0
        for x, y in ltr:
            x, y = to_dev(x, dev), y.to(dev)
            loss = loss_fn(model(x), y)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); tot += loss.item() * len(y)
        sched.step()
        val = M.scores(va.y, predict(model, lva, dev))
        crit = val["auc"] if not np.isnan(val["auc"]) else val["acc"]
        print(f"[{name}] ep {ep + 1:3d} loss {tot / len(tr):.4f}  val auc {val['auc']:.3f} f1 {val['f1']:.3f}")
        if crit > best:
            best, bad = crit, 0
            torch.save({"model": model.state_dict(), "args": vars(a), "dims": tr.dims()}, run_dir / "best.pt")
        else:
            bad += 1
            if bad >= a.patience:
                print(f"[{name}] early stop"); break

    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=dev)["model"])
    df = M.save_predictions(run_dir / "test_preds.csv", te.s, predict(model, lte, dev))
    res = M.evaluate(df)
    extra = {"model": a.model, "inputs": a.inputs, "seed": seed, "best_val": best,
             "params": sum(p.numel() for p in model.parameters()),
             "latency_ms_per_sample_excl_backbone": latency_ms(model, te, dev)}
    M.save_metrics(run_dir / "metrics.json", res, extra)
    print(f"[{name}] TEST", M.fmt(res["overall"]))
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
    a = ap.parse_args()
    a.seed_list = [int(s) for s in a.seeds.split(",")]
    a.name = a.name or f"dinov2_{a.model}"
    inputs = a.inputs.split(",")
    data = [CrossingDataset(s, inputs, a.emb) for s in ("train", "val", "test")]
    print(f"{a.model} on {get_device(a.device)}: train {len(data[0])}  val {len(data[1])}  test {len(data[2])}  "
          f"inputs {data[0].dims()}")
    res = [run(a, s, data) for s in a.seed_list]
    if len(res) > 1:
        print("mean +- std over seeds:", {k: f"{np.mean([r[k] for r in res]):.3f}+-{np.std([r[k] for r in res]):.3f}"
                                           for k in ("acc", "f1", "auc", "auc_pab", "recall@fpr0.1")})


if __name__ == "__main__":
    main()
