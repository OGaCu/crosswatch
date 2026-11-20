"""Train + test PCPA (PyTorch port) with the paper's recipe, on the shared samples.

Recipe (PAB, PIE): Adam lr 1e-6 (eps 1e-7, Keras default), batch 8, 80 epochs, class-weighted BCE,
GRU L2 + output activity regulariser, no validation, keep the final model.

    python scripts/train_pcpa.py                                   # reproduce: released image mode
    python scripts/train_pcpa.py --image-mode crops --name pcpa_crops   # PCPA as described in the paper
    python scripts/train_pcpa.py --epochs 1                        # time one epoch, multiply by 80

Writes runs/<name>/{model.pt, test_preds.csv, metrics.json}.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crosswatch.device import get_device, sync  # noqa: E402  (sets MPS fallback before torch import)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from crosswatch import config as C  # noqa: E402
from crosswatch import metrics as M  # noqa: E402
from crosswatch.pcpa import PCPA  # noqa: E402
from crosswatch.pcpa_data import PCPADataset  # noqa: E402


def to_dev(x, dev):
    return {k: v.to(dev) for k, v in x.items()}


@torch.no_grad()
def predict(model, loader, dev):
    model.eval()
    return np.concatenate([torch.sigmoid(model(to_dev(x, dev))).float().cpu().numpy() for x, _ in loader])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image-mode", choices=["released", "crops"], default="released")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--name", default=None)
    a = ap.parse_args()
    name = a.name or ("pcpa" if a.image_mode == "released" else "pcpa_crops")
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = get_device(a.device)

    tr, te = PCPADataset("train", a.image_mode), PCPADataset("test", a.image_mode)
    pos = tr.y.mean()
    w_neg, w_pos = pos, 1 - pos                       # PAB class weights: neg = pos/total, pos = neg/total
    print(f"PCPA ({a.image_mode}) on {dev}: train {len(tr)} test {len(te)}  class weights neg {w_neg:.3f} pos {w_pos:.3f}")

    model = PCPA().to(dev)
    print(f"parameters: {sum(p.numel() for p in model.parameters()):,}")
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, eps=1e-7)
    ltr = DataLoader(tr, batch_size=a.batch, shuffle=True, num_workers=a.workers)
    lte = DataLoader(te, batch_size=32, shuffle=False, num_workers=a.workers)

    run_dir = C.RUNS_DIR / name
    run_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for ep in range(a.epochs):
        model.train(); tot, n = 0.0, 0
        for x, y in ltr:
            x, y = to_dev(x, dev), y.to(dev)
            logit = model(x)
            w = torch.where(y > 0.5, torch.full_like(y, w_pos), torch.full_like(y, w_neg))
            loss = (w * F.binary_cross_entropy_with_logits(logit, y, reduction="none")).mean()
            loss = loss + model.regularization_loss(torch.sigmoid(logit))
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(y); n += len(y)
        sync(dev)
        el = time.time() - t0
        print(f"[{name}] epoch {ep + 1}/{a.epochs} loss {tot / n:.4f}  "
              f"({el / (ep + 1):.0f}s/epoch, ~{el / (ep + 1) * (a.epochs - ep - 1) / 60:.0f} min left)")
    torch.save({"model": model.state_dict(), "args": vars(a)}, run_dir / "model.pt")

    df = M.save_predictions(run_dir / "test_preds.csv", te.s, predict(model, lte, dev))
    res = M.evaluate(df)
    M.save_metrics(run_dir / "metrics.json", res, {"model": f"PCPA (PyTorch port, {a.image_mode})", **vars(a),
                                                   "train_minutes": (time.time() - t0) / 60})
    print(f"[{name}] TEST", M.fmt(res["overall"]))


if __name__ == "__main__":
    main()
