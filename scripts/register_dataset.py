"""Register (validate + harmonise) one or more datasets into manifest CSV.

Run from the repo root:
    python scripts/register_dataset.py --datasets all
    python scripts/register_dataset.py --datasets aptos2019 messidor2
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.manifest import (  # noqa: E402
    MANIFEST_COLUMNS,
    concat_manifests,
    manifest_stats,
    write_manifest,
)
from src.data.registry import load_registry  # noqa: E402
from src.utils.config import load_yaml  # noqa: E402


def register_one(spec, configs_dir: Path) -> pd.DataFrame:
    labels_path = spec.labels_path
    if not labels_path.exists():
        raise FileNotFoundError(f"[{spec.name}] labels csv not found: {labels_path}")
    df = pd.read_csv(labels_path)
    for col in (spec.image_col, spec.grade_col):
        if col not in df.columns:
            raise ValueError(f"[{spec.name}] column {col!r} not in {labels_path}")

    root = Path(spec.root)
    rows = []
    for _, r in df.iterrows():
        raw_grade = r[spec.grade_col]
        try:
            g = int(raw_grade)
        except (TypeError, ValueError):
            raise ValueError(f"[{spec.name}] non-integer grade: {raw_grade!r}")
        if spec.label_map and g not in spec.label_map:
            raise ValueError(f"[{spec.name}] grade {g} not in label_map")
        grade = spec.label_map.get(g, g)
        img_name = str(r[spec.image_col])
        image_path = root / spec.image_dir / img_name
        rows.append(
            {
                "image_path": str(image_path).replace("\\", "/"),
                "grade": grade,
                "quality": int(r[spec.quality_col]) if spec.has_quality and spec.quality_col else -1,
                "source": spec.name,
                "patient_id": r.get("patient_id", float("nan")),
                "eye": r.get("eye", float("nan")),
                "visit": r.get("visit", float("nan")),
            }
        )
    return pd.DataFrame(rows, columns=MANIFEST_COLUMNS)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    ap.add_argument("--datasets", nargs="+", default=["all"],
                    help="dataset names from configs/datasets.yaml, or 'all'")
    ap.add_argument("--out", default=str(ROOT / "data" / "manifest.csv"))
    args = ap.parse_args()

    reg = load_registry()
    names = list(reg) if args.datasets == ["all"] else args.datasets
    frames = [register_one(reg[n], Path(args.config).parent) for n in names]
    combined = concat_manifests(frames)
    write_manifest(combined, args.out)
    st = manifest_stats(combined)
    print(f"manifest: {st.total} rows -> {args.out}")
    print("per_source:", st.per_source)
    print("per_grade:", st.per_grade)


if __name__ == "__main__":
    main()
