"""Kaggle experiment runner (single entrypoint, thin wrapper).

Run from a Kaggle notebook cell while GPU T4 is enabled:

    !git -C /kaggle/working/dr-hybrid pull --ff-only
    !python scripts/run_experiment.py --name smoke --epochs 2 --max-steps 3
    !python scripts/run_experiment.py --name aptos_v1 --epochs 40

What it does:
  1. python scripts/register_dataset.py --datasets all   -> data/manifest.csv
  2. python src/train/splits.py                          -> adds `split` column
  3. python src/train/train.py --out outputs/<name> ...

`--help` shows every training knob. Outputs (best.pt, history.csv, metrics.json)
land in outputs/<name>/ — copy them to a Kaggle Dataset or /kaggle/working if you
want them to survive the session.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(cmd: list[str]) -> None:
    print("\n$", " ".join(cmd), flush=True)
    subprocess.check_call(cmd, cwd=str(ROOT))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="run1", help="output folder under outputs/")
    ap.add_argument("--skip-manifest", action="store_true")
    ap.add_argument("--skip-split", action="store_true")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--max-steps", type=int, default=0)
    args, extra = ap.parse_known_args()

    py = sys.executable or "python"
    if not args.skip_manifest:
        run([py, "scripts/register_dataset.py", "--datasets", "all"])
    if not args.skip_split:
        run([py, "src/train/splits.py"])

    cmd = [py, "src/train/train.py", "--out", str(Path("outputs") / args.name)]
    if args.epochs is not None:
        cmd += ["--epochs", str(args.epochs)]
    if args.batch_size is not None:
        cmd += ["--batch-size", str(args.batch_size)]
    if args.lr is not None:
        cmd += ["--lr", str(args.lr)]
    if args.max_steps:
        cmd += ["--max-steps", str(args.max_steps)]
    cmd += extra
    run(cmd)


if __name__ == "__main__":
    main()
