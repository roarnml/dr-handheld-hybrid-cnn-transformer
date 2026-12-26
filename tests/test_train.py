"""Tests for the training utilities: focal loss, stratified split, preprocessing."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tests.conftest import HAS_TORCH, requires_cv2, requires_torch


@requires_torch
def test_focal_loss_value_matches_manual():
    import torch
    from src.train.focal import FocalLoss

    logits = torch.tensor([[2.0, 0.0]], dtype=torch.float32)
    target = torch.tensor([0])
    loss = FocalLoss(gamma=2.0)(logits, target).item()
    logp = torch.log_softmax(logits, dim=-1)[0, 0].item()
    pt = np.exp(logp)
    manual = -((1 - pt) ** 2.0) * logp
    assert loss == pytest.approx(manual, rel=1e-5)


def test_stratified_split_preserves_class_ratios():
    from src.train.splits import stratified_split

    df = pd.DataFrame({"grade": [0] * 1805 + [1] * 370 + [2] * 999 + [3] * 193 + [4] * 295})
    s = stratified_split(df, 0.15, 0.15, 42)
    assert set(s["split"]) == {"train", "val", "test"}
    assert len(s) == len(df)
    for split in ("train", "val", "test"):
        part = s[s["split"] == split]
        assert part["grade"].nunique() == 5
    # test and val are equal in size by construction
    assert (s["split"] == "val").sum() == (s["split"] == "test").sum() == 550


def test_split_patient_level_keeps_patients_together():
    from src.train.splits import split_patient_level

    df = pd.DataFrame({
        "patient_id": [f"p{i%100}" for i in range(400)],
        "grade": np.random.RandomState(0).randint(0, 5, 400),
    })
    s = split_patient_level(df, 0.15, 0.15, 42)
    # a patient_id must appear in exactly one split
    per_pid = s.groupby("patient_id")["split"].nunique()
    assert (per_pid == 1).all()
    assert set(s["split"]) == {"train", "val", "test"}


@requires_cv2
def test_preprocess_output_shape_and_range():
    from src.train.dataset import preprocess

    bgr = np.zeros((800, 800, 3), dtype=np.uint8)
    yy, xx = np.mgrid[0:800, 0:800]
    bgr[((yy - 400) ** 2 + (xx - 400) ** 2) < 300 ** 2] = (40, 120, 90)
    rgb = preprocess(bgr, image_size=384)
    assert rgb.shape == (384, 384, 3)
    assert rgb.dtype == np.float32
    assert 0.0 <= rgb.min() and rgb.max() <= 1.0


def test_train_scripts_can_import_src_when_run_as_files():
    """Regression: src/train/*.py are run as scripts from the repo root, so
    their ROOT must point at the repo root (parents[2]), not src/ (parents[1])."""
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[1]
    for script in ("src/train/splits.py", "src/train/train.py"):
        proc = subprocess.run(
            [sys.executable, "-c",
             "import runpy, sys; "
             f"sys.argv=['x','--help']; "
             f"runpy.run_path(r'{root / script}', run_name='__main__')"],
            capture_output=True, text=True, cwd=str(root),
        )
        # --help should exit 0, proving `from src...` resolved during import
        assert proc.returncode == 0, proc.stderr[-500:]
