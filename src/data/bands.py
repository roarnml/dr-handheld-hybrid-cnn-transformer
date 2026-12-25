"""Contrast-adaptive front-end: green channel, tile CLAHE, gamma correction.

Mirrors Section 3.2.2 of the paper:
    I_enhanced = 255 * (I_CLAHE / 255) ** gamma
with the green channel isolated because it carries the best microvascular
contrast on fundus images.
"""
from __future__ import annotations

import numpy as np

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore


def enhance_fundus(
    bgr: np.ndarray,
    clahe_tile: int = 8,
    clahe_clip: float = 2.0,
    gamma: float = 1.2,
) -> np.ndarray:
    """Apply green-channel CLAHE + gamma correction to a BGR uint8 image.

    Returns a single-channel uint8 image of the same spatial shape.
    """
    if cv2 is None:  # pragma: no cover
        raise SystemExit("opencv-python-headless is required: pip install -r requirements.txt")
    if bgr.ndim != 3 or bgr.shape[2] != 3:
        raise ValueError(f"expected a HxWx3 BGR image, got {bgr.shape}")
    green = bgr[:, :, 1]
    clahe = cv2.createCLAHE(clipLimit=float(clahe_clip), tileGridSize=(clahe_tile, clahe_tile))
    eq = clahe.apply(green)
    x = eq.astype(np.float32) / 255.0
    x = np.power(x, float(gamma)) * 255.0
    return np.clip(x, 0.0, 255.0).astype(np.uint8)
