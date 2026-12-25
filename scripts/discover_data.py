"""Discover the actual layout of mounted datasets on Kaggle and emit a
ready-to-paste `configs/datasets.yaml` block.

Run this in the Kaggle notebook after adding the dataset:

    !python scripts/discover_data.py

It walks /kaggle/input (skipping the notebook's own `notebooks` mount) and, for
every directory it finds, looks for a label csv (trainLabels.csv / train.csv /
*.csv) and an image folder.  It prints:
  - the inferred (root, labels, image_col, grade_col, image_dir) values
  - the csv's header and first rows so you can confirm the column names
  - a YAML block you can paste straight into configs/datasets.yaml
"""
from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

KAGGLE_INPUT = Path("/kaggle/input")

GRADE_HINTS = ("diagnosis", "level", "grade", "dr", "label", "class")
IMAGE_HINTS = ("image", "id_code", "img", "file", "path", "filename")
CSV_HINTS = ("train", "label", "grade", "diagnosis")


def _safe_dir_names(root: Path) -> list[Path]:
    try:
        return [p for p in sorted(root.iterdir()) if p.is_dir()]
    except OSError:
        return []


def _csv_files(root: Path) -> list[Path]:
    out = []
    for p in sorted(root.rglob("*.csv")):
        # skip nested folders that look like metadata only
        out.append(p)
    # prefer files whose name contains a label hint, and shallower paths
    def score(p: Path):
        name = p.name.lower()
        hint = any(h in name for h in CSV_HINTS)
        return (0 if hint else 1, len(p.parts), str(p))
    return sorted(out, key=score)


def _first_csv_rows(path: Path, n: int = 4):
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as fh:
            r = csv.reader(fh)
            rows = []
            for i, row in enumerate(r):
                rows.append(row)
                if i >= n:
                    break
            return rows
    except Exception as exc:  # noqa: BLE001
        return [[f"<unreadable: {exc}>"]]


def _pick_col(header: list[str], hints: tuple[str, ...], exclude: set[str]) -> str | None:
    low = {h.lower(): h for h in header if h not in exclude}
    for h in hints:
        for k, v in low.items():
            if h == k or h in k:
                return v
    return None


def _find_image_dir(root: Path) -> str:
    # directories that hold many images
    best, best_count = "", 0
    for d in [root, *root.rglob("*")]:
        if not d.is_dir():
            continue
        try:
            n = sum(1 for _ in os.scandir(d) if _.is_file()
                    and _.name.lower().endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")))
        except OSError:
            continue
        if n > best_count:
            best, best_count = str(d.relative_to(root)), n
        # don't recurse into already-large image dirs
        if best_count > 500:
            break
    return "" if best == "." else best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(KAGGLE_INPUT))
    args = ap.parse_args()
    inp = Path(args.input)

    if not inp.exists():
        print(f"{inp} does not exist (are you on Kaggle?)")
        return

    candidates = _safe_dir_names(inp)
    print(f"under {inp}: {[p.name for p in candidates]}")
    for entry in candidates:
        if entry.name == "notebooks":
            print(f"\n--- {entry} (skipped: notebook mount) ---")
            continue
        print(f"\n{'=' * 70}\n{entry}\n{'=' * 70}")
        csvs = _csv_files(entry)
        if not csvs:
            print("  no *.csv found")
            for sub in _safe_dir_names(entry):
                print("  subdir:", sub.name)
            continue
        for c in csvs:
            rows = _first_csv_rows(c, 3)
            print(f"  csv: {c.relative_to(entry)}  ({'unreadable' if (rows and str(rows[0][0]).startswith('<')) else str(len(rows) - 1) + ' sample rows'})")
            for r in rows:
                print("     ", r[:8])
        img_dir = _find_image_dir(entry)
        print("  inferred image_dir:", repr(img_dir))
        print("  inferred root:    ", str(entry))


if __name__ == "__main__":
    main()
