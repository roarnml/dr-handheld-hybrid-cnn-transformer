"""Stratified 70:15:15 split (by DR grade).

APTOS 2019's train.csv only carries (id_code, diagnosis) — no patient IDs, so a
patient-level split is impossible on APTOS alone. For now we stratify by grade
with a fixed seed so the split is reproducible. The manifest contract still
carries `patient_id`; datasets that ship it (EyePACS, Messidor-2, ...) will be
split at the patient level by `split_patient_level` below — the paper's
limitation ("no patient-level grouping available on APTOS") is recorded here.

Writes split labels into the manifest as a `split` column ('train'/'val'/'test'),
so every downstream component (dataset, eval) reads one file.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.manifest import read_manifest, write_manifest  # noqa: E402
from src.utils.config import load_yaml  # noqa: E402


def stratified_split(
    df: pd.DataFrame,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> pd.DataFrame:
    """Return `df` with a `split` column using grade-stratified random splits."""
    g = df["grade"].values

    # first carve off test, then val out of the remainder
    sss_test = StratifiedShuffleSplit(n_splits=1, test_size=test_ratio, random_state=seed)
    tr, te = next(sss_test.split(df, g))
    rest = df.iloc[tr].reset_index(drop=True)
    test = df.iloc[te].reset_index(drop=True)

    sss_val = StratifiedShuffleSplit(
        n_splits=1, test_size=val_ratio / (1.0 - test_ratio), random_state=seed
    )
    tr2, va = next(sss_val.split(rest, rest["grade"].values))
    train = rest.iloc[tr2].reset_index(drop=True)
    val = rest.iloc[va].reset_index(drop=True)

    out = pd.concat(
        [train.assign(split="train"), val.assign(split="val"), test.assign(split="test")],
        ignore_index=True,
    )
    return out


def split_patient_level(
    df: pd.DataFrame,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> pd.DataFrame:
    """Group-preserving split: all images of one patient_id land in one split.

    Kept as the contract for datasets that carry `patient_id`. Not usable on
    APTOS (patient_id is empty).
    """
    if df["patient_id"].isna().any():
        raise ValueError("patient-level split requires a patient_id on every row")
    rng = pd.Series(df["patient_id"].unique())
    rng = rng.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    n = len(rng)
    n_test = int(round(n * test_ratio))
    n_val = int(round(n * val_ratio))
    test_ids = set(rng[:n_test])
    val_ids = set(rng[n_test:n_test + n_val])
    split = df["patient_id"].map(
        lambda p: "test" if p in test_ids else ("val" if p in val_ids else "train")
    )
    return df.assign(split=split)


def add_split(
    manifest_path: str | Path = ROOT / "data" / "manifest.csv",
    config_path: str | Path = ROOT / "configs" / "default.yaml",
) -> pd.DataFrame:
    df = read_manifest(manifest_path)
    cfg = load_yaml(config_path).get("train", {})
    val_ratio = float(cfg.get("val_ratio", 0.15))
    test_ratio = float(cfg.get("test_ratio", 0.15))
    seed = int(cfg.get("seed", 42))

    has_patient_ids = df["patient_id"].notna().all() and len(df) > 0
    if has_patient_ids:
        out = split_patient_level(df, val_ratio, test_ratio, seed)
    else:
        out = stratified_split(df, val_ratio, test_ratio, seed)

    cols = list(df.columns)
    if "split" not in cols:
        cols.append("split")
    out = out[cols]
    write_manifest(out, manifest_path)
    print("split counts:", out["split"].value_counts().to_dict())
    for s, part in out.groupby("split"):
        dist = part["grade"].value_counts().sort_index().to_dict()
        print(f"  {s:5s} n={len(part):4d}  grades={dist}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(ROOT / "data" / "manifest.csv"))
    ap.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    args = ap.parse_args()
    add_split(args.manifest, args.config)


if __name__ == "__main__":
    main()
