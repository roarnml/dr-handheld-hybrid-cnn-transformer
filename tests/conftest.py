"""Lazy ML imports for local-only smoke tests.

On Kaggle all of torch / torchvision / timm / albumentations / cv2 are present.
On the dev laptop they are not all installed; tests that need them are skipped
with a clear message instead of failing collection.
"""
import importlib.util
import pytest


def _has(mod: str) -> bool:
    return importlib.util.find_spec(mod) is not None


HAS_TORCH = _has("torch") and _has("torchvision")
HAS_CV2 = _has("cv2")
HAS_ALB = _has("albumentations")
HAS_TIMM = _has("timm")

requires_torch = pytest.mark.skipif(not HAS_TORCH, reason="torch/torchvision not installed locally")
requires_cv2 = pytest.mark.skipif(not HAS_CV2, reason="opencv not installed locally")
requires_alb = pytest.mark.skipif(not HAS_ALB, reason="albumentations not installed locally")
requires_timm = pytest.mark.skipif(not HAS_TIMM, reason="timm not installed locally")
