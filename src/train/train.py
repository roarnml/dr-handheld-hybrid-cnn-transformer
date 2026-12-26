"""Training loop for DRHybridNet.

Run from the repo root (Kaggle T4 or any CUDA/CPU box):
    python src/train/train.py --epochs 40 --batch-size 16 --out outputs/run1

What it does (Section 3.2.4 of the paper):
  - reads data/manifest.csv with its `split` column (run src/train/splits.py first)
  - builds train/val loaders with the CLAHE+gamma front-end and
    degradation-aware augmentation (train only)
  - trains with multi-class focal loss (gamma=2.0) + AdamW, cosine LR
  - selects the best checkpoint by validation quadratic weighted kappa
  - logs per-epoch metrics to <out>/history.csv and metrics.json
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import cohen_kappa_score


def macro_f1(y_true, y_pred) -> float:
    """Macro-F1 without relying on sklearn's version-specific kwargs."""
    from sklearn.metrics import f1_score

    try:
        return float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    except TypeError:  # very old sklearn
        return float(f1_score(y_true, y_pred, average="macro"))

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.manifest import read_manifest  # noqa: E402
from src.models.hybrid import DRHybridNet, count_params  # noqa: E402
from src.train.dataset import DRDataset  # noqa: E402
from src.train.focal import FocalLoss  # noqa: E402
from src.utils.config import load_yaml  # noqa: E402


def build_model(cfg: dict, num_classes: int = 5) -> DRHybridNet:
    m = cfg.get("model", {})
    t = m.get("transformer", {})
    params_path = ROOT / "outputs" / "pretrained_patch"
    return DRHybridNet(
        backbone=m.get("backbone", "mobilenetv3_small_100"),
        pretrained=bool(m.get("pretrained", True)),
        num_classes=num_classes,
        transformer_depth=int(t.get("depth", 2)),
        transformer_heads=int(t.get("num_heads", 4)),
        window_size=int(t.get("window_size", 7)),
        drop_path=float(t.get("drop_path", 0.1)),
        fusion_dim=int(m.get("fusion_dim", 256)),
    )


def evaluate(model, loader, criterion, device, train_top1_note=None):
    model.eval()
    losses, ys, preds = [], [], []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            losses.append(float(criterion(logits, y).item()))
            preds.append(logits.argmax(dim=1).cpu())
            ys.append(y.cpu())
    y_true = torch.cat(ys).numpy()
    y_pred = torch.cat(preds).numpy()
    return {
        "loss": float(np.mean(losses)),
        "qwk": float(cohen_kappa_score(y_true, y_pred, weights="quadratic")),
        "f1": macro_f1(y_true, y_pred),
        "acc": float((y_true == y_pred).mean()),
    }


def train_one_epoch(model, loader, criterion, optimizer, device, grad_clip=1.0, max_steps=0):
    model.train()
    losses = []
    for i, (x, y) in enumerate(loader):
        if max_steps and i >= max_steps:
            break
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        losses.append(float(loss.item()))
    return float(np.mean(losses))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    ap.add_argument("--manifest", default=str(ROOT / "data" / "manifest.csv"))
    ap.add_argument("--out", default=str(ROOT / "outputs" / "run1"))
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--num-workers", type=int, default=None)
    ap.add_argument("--max-steps", type=int, default=0,
                    help="debug: stop each epoch after this many optimizer steps (0 = full)")
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    t = cfg.get("train", {})
    epochs = args.epochs if args.epochs is not None else int(t.get("epochs", 40))
    batch_size = args.batch_size if args.batch_size is not None else int(t.get("batch_size", 16))
    lr = args.lr if args.lr is not None else float(t.get("lr", 3e-4))
    wd = float(t.get("weight_decay", 0.02))
    focal_gamma = float(t.get("focal_gamma", 2.0))
    seed = int(t.get("seed", 42))
    image_size = int(cfg.get("image_size", 384))
    tile = int(cfg.get("clahe_tile", 8))
    clip = float(cfg.get("clahe_clip", 2.0))
    gamma = float(cfg.get("gamma", 1.2))

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "config.json").open("w", encoding="utf-8") as fh:
        json.dump(cfg, fh, indent=2)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)

    df = read_manifest(args.manifest)
    if "split" not in df.columns:
        raise SystemExit("manifest has no `split` column — run src/train/splits.py first")
    train_ds = DRDataset(df, split="train", train=True, image_size=image_size,
                         clahe_tile=tile, clahe_clip=clip, gamma=gamma)
    val_ds = DRDataset(df, split="val", train=False, image_size=image_size,
                       clahe_tile=tile, clahe_clip=clip, gamma=gamma)

    workers = args.num_workers if args.num_workers is not None else (2 if device.type == "cuda" else 0)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=workers, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=workers, pin_memory=(device.type == "cuda"))
    print(f"device={device} train={len(train_ds)} val={len(val_ds)} epochs={epochs}")

    model = build_model(cfg).to(device)
    print("params:", count_params(model))

    criterion = FocalLoss(gamma=focal_gamma)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    best_qwk, best_path = -1.0, out_dir / "best.pt"
    history_path = out_dir / "history.csv"
    with history_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["epoch", "train_loss", "val_loss", "val_qwk", "val_f1", "val_acc", "lr", "secs"])

    for ep in range(1, epochs + 1):
        t0 = time.time()
        tr_loss = train_one_epoch(model, train_loader, criterion, optimizer, device,
                                  max_steps=args.max_steps)
        val = evaluate(model, val_loader, criterion, device)
        scheduler.step()
        secs = time.time() - t0
        with history_path.open("a", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerow([ep, round(tr_loss, 5), round(val["loss"], 5),
                                     round(val["qwk"], 5), round(val["f1"], 5),
                                     round(val["acc"], 5), optimizer.param_groups[0]["lr"], round(secs, 1)])
        print(f"[{ep:02d}/{epochs}] train_loss={tr_loss:.4f} val_loss={val['loss']:.4f} "
              f"qwk={val['qwk']:.4f} f1={val['f1']:.4f} acc={val['acc']:.4f} ({secs:.0f}s)")
        if val["qwk"] > best_qwk:
            best_qwk = val["qwk"]
            torch.save({"model": model.state_dict(), "cfg": cfg,
                        "epoch": ep, "val": val}, best_path)
            print(f"   -> new best (qwk={best_qwk:.4f}) saved to {best_path}")

    torch.save({"model": model.state_dict(), "cfg": cfg, "epoch": epochs}, out_dir / "last.pt")
    with (out_dir / "metrics.json").open("w", encoding="utf-8") as fh:
        json.dump({"best_val_qwk": best_qwk, "epochs": epochs, "params": count_params(model)}, fh, indent=2)
    print(f"done. best val qwk={best_qwk:.4f}; artifacts in {out_dir}")


if __name__ == "__main__":
    main()
