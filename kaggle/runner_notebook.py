"""Thin Kaggle runner — paste into the first cell of a Kaggle notebook.

This file is a template, not imported by the package.

    !python kaggle/runner_notebook.py --repo <github-user/dr-handheld-hybrid-cnn-transformer>

What it does:
  1. clone (or pull) the GitHub repo into /kaggle/working
  2. install requirements.txt (only what's missing / needed)
  3. run the training entrypoint with the default config

The notebook itself contains no model/preprocessing logic — teammates edit on
GitHub and push; Kaggle just executes.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def sh(cmd: list[str], cwd: Path | None = None) -> None:
    print("+", " ".join(cmd))
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="roarnml/dr-handheld-hybrid-cnn-transformer")
    ap.add_argument("--branch", default="main")
    ap.add_argument("--workdir", default="/kaggle/working/dr-hybrid")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--datasets", nargs="+", default=["all"])
    ap.add_argument("--skip-install", action="store_true")
    args = ap.parse_args()

    workdir = Path(args.workdir)
    url = f"https://github.com/{args.repo}.git"
    if (workdir / ".git").exists():
        sh(["git", "-C", str(workdir), "fetch", "origin", args.branch])
        sh(["git", "-C", str(workdir), "checkout", args.branch])
        sh(["git", "-C", str(workdir), "pull", "origin", args.branch])
    else:
        workdir.parent.mkdir(parents=True, exist_ok=True)
        sh(["git", "clone", "--branch", args.branch, url, str(workdir)])

    if not args.skip_install:
        sh([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"], cwd=workdir)

    sh([sys.executable, "scripts/register_dataset.py", "--datasets", *args.datasets], cwd=workdir)
    sh([sys.executable, "-m", "src.train", "--config", args.config], cwd=workdir)


if __name__ == "__main__":
    main()
