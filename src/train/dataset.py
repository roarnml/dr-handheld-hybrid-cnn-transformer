"""Dataset for the hybrid DR model.

Reads the harmonised manifest (data/manifest.csv + `split` column from
src/train/splits.py) and produces 3-channel tensors for DRHybridNet:

    load BGR (extension-less APTOS path resolved by image_io)
      -> circular crop (drop the black border of the fundus)
      -> resize to 384x384
      -> green-channel CLAHE (8x8 tiles, clip 2.0) + gamma 1.2
      -> [augmentation during train]
      -> 3-channel normalised tensor (green replicated across RGB)

Per the paper the green channel carries the microvascular contrast and is the
channel the front-end enhances. Attenuating red = A[:, :, 2] * 1.0, blue * 0.6
keeps the RGB layout the pretrained MobileNetV3 stem expects while letting the
enhanced green channel dominate.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.bands import enhance_fundus  # noqa: E402
from src.data.image_io import load_bgr  # noqa: E402

# ImageNet statistics used by timm's MobileNetV3 pretrained weights.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def circular_crop(bgr: np.ndarray) -> np.ndarray:
    """Crop the fundus to its bounding circle (drop black border)."""
    gray = bgr.mean(axis=2)
    mask = gray > 10
    if not mask.any():
        return bgr
    ys, xs = np.where(mask)
    y0, y1 = ys.min(), ys.max() + 1
    x0, x1 = xs.min(), xs.max() + 1
    return bgr[y0:y1, x0:x1]


def preprocess(
    bgr: np.ndarray,
    image_size: int = 384,
    clahe_tile: int = 8,
    clahe_clip: float = 2.0,
    gamma: float = 1.2,
) -> np.ndarray:
    """Full deterministic front-end (no augmentation).

    Returns a float32 array (image_size, image_size, 3) in [0, 1].
    """
    import cv2  # type: ignore

    img = circular_crop(bgr)
    img = cv2.resize(img, (image_size, image_size), interpolation=cv2.INTER_AREA)
    green = enhance_fundus(
        img, clahe_tile=clahe_tile, clahe_clip=clahe_clip, gamma=gamma
    )
    # green carries the enhanced contrast; keep the colour layout expected by
    # pretrained stem weights but down-weight the unenhanced red/blue.
    r = img[:, :, 2].astype(np.float32) * 0.6
    g = green.astype(np.float32)
    b = img[:, :, 0].astype(np.float32) * 0.6
    rgb = np.stack([r, g, b], axis=-1)
    return rgb.astype(np.float32) / 255.0


def _augment():
    """Degradation-aware augmentation (train only). Albumemntations 2.x API."""
    try:
        import albumentations as A
    except ImportError:  # pragma: no cover
        return None
    try:
        noise = A.GaussNoise(p=0.15)
    except TypeError:
        noise = A.GaussNoise(p=0.15)
    try:
        comp = A.ImageCompression(quality_range=(50, 100), p=0.2)
    except TypeError:
        comp = A.ImageCompression(quality_lower=50, quality_upper=100, p=0.2)
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.2),
        A.Rotate(limit=20, p=0.3),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.3),
        A.Affine(scale=(0.9, 1.1), translate_percent=(-0.05, 0.05), p=0.3),
        A.GaussianBlur(blur_limit=(3, 5), p=0.15),
        noise,
        comp,
    ])


class DRDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        split: str | None = None,
        train: bool = False,
        image_size: int = 384,
        clahe_tile: int = 8,
        clahe_clip: float = 2.0,
        gamma: float = 1.2,
        augment: bool | None = None,
    ):
        if split is not None and "split" in df.columns:
            df = df[df["split"] == split].reset_index(drop=True)
        self.df = df.reset_index(drop=True)
        self.train = train if augment is None else augment
        self.image_size = image_size
        self.clahe_tile = clahe_tile
        self.clahe_clip = clahe_clip
        self.gamma = gamma
        self.aug = _augment() if self.train else None

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        bgr = load_bgr(row["image_path"])
        rgb = preprocess(
            bgr,
            image_size=self.image_size,
            clahe_tile=self.clahe_tile,
            clahe_clip=self.clahe_clip,
            gamma=self.gamma,
        )
        if self.aug is not None:
            rgb = self.aug(image=(rgb * 255).astype(np.uint8))["image"].astype(np.float32) / 255.0

        mean = np.array(IMAGENET_MEAN, dtype=np.float32)
        std = np.array(IMAGENET_STD, dtype=np.float32)
        rgb = (rgb - mean) / std
        x = torch.from_numpy(rgb.transpose(2, 0, 1).copy()).float()
        y = torch.tensor(int(row["grade"]), dtype=torch.long)
        return x, y
