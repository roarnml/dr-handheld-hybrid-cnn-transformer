"""Uniform manifest schema shared by every dataset.

Every dataset (APTOS, EyePACS, Messidor-2, IDRiD, EyeQ, mBRSET, ...) is
harmonised into rows of this shape. The rest of the pipeline only ever reads
a manifest CSV, so adding a dataset never touches model code.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd

MANIFEST_COLUMNS = [
    "image_path",   # absolute or repo-relative path to the image
    "grade",        # harmonised DR grade 0..4
    "quality",      # 0/1 gradability, or -1 when the source has no quality labels
    "source",       # dataset name from configs/datasets.yaml
    "patient_id",   # optional, NaN when the dataset has no patient identifiers
    "eye",          # optional, L/R/NaN
    "visit",        # optional, NaN
]


@dataclass
class ManifestStats:
    total: int
    per_source: dict[str, int]
    per_grade: dict[int, int]


def read_manifest(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [c for c in MANIFEST_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"manifest missing columns: {missing}")
    return df


def write_manifest(df: pd.DataFrame, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def manifest_stats(df: pd.DataFrame) -> ManifestStats:
    per_source = df["source"].value_counts().to_dict() if len(df) else {}
    per_grade = {
        int(k): int(v)
        for k, v in df["grade"].value_counts().sort_index().items()
    } if len(df) else {}
    return ManifestStats(total=len(df), per_source=per_source, per_grade=per_grade)


def concat_manifests(frames: Iterable[pd.DataFrame]) -> pd.DataFrame:
    frames = [f for f in frames if len(f)]
    if not frames:
        return pd.DataFrame(columns=MANIFEST_COLUMNS)
    return pd.concat(frames, ignore_index=True)
