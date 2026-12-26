"""Verify that every image_path in the manifest actually exists on disk.

    !python scripts/check_manifest.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.image_io import resolve_image_path as resolve  # noqa: E402
from src.data.manifest import read_manifest  # noqa: E402

IMG_EXT = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(ROOT / "data" / "manifest.csv"))
    ap.add_argument("--show", type=int, default=3, help="how many missing paths to print")
    args = ap.parse_args()

    df = read_manifest(args.manifest)
    paths = [resolve(p) for p in df["image_path"]]
    missing = [p for p in paths if not p.exists()]
    exts = pd.Series([str(p.suffix).lower() for p in paths if p.suffix]).value_counts().to_dict()

    print("manifest rows:", len(df))
    print("existing:", len(df) - len(missing))
    print("missing: ", len(missing))
    print("extensions:", exts)
    if missing:
        print("first missing:", [str(p) for p in missing[: args.show]])
        # show what sits next to a missing file, to expose a layout mismatch
        near = missing[0].parent
        if near.exists():
            print(f"contents of {near} (first 5):", sorted(x.name for x in near.iterdir())[:5])
        else:
            print(f"directory does not exist: {near}")
        sys.exit(1)


if __name__ == "__main__":
    main()
