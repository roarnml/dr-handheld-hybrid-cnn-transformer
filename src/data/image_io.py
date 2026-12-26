"""Fundus image path resolution + loading.

Kaggle's APTOS competition ships images as `<id_code>.png` on disk, but the
label sheet only carries the id_code. The manifest therefore holds the
extension-less path and resolution happens here (and in scripts/check_manifest.py):

    resolve_image_path("/kaggle/input/.../train_images/000c1434d8d7")
        -> "/kaggle/input/.../train_images/000c1434d8d7.png"   (if that exists)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")


def resolve_image_path(path: str | Path) -> Path:
    """Return an existing file for `path`, or `path` itself when nothing matches.

    Tries the literal path first, then appends common image extensions (APTOS
    stores images without the extension in the CSV).
    """
    p = Path(path)
    if p.exists():
        return p
    for ext in IMAGE_EXTENSIONS:
        candidate = p.with_name(p.name + ext)
        if candidate.exists():
            return candidate
    return p


def load_bgr(path: str | Path) -> np.ndarray:
    """Read an image as a HxWx3 BGR uint8 array (opencv)."""
    import cv2  # type: ignore

    resolved = resolve_image_path(path)
    bgr = cv2.imread(str(resolved), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"cannot read image: {path} (resolved: {resolved})")
    return bgr
