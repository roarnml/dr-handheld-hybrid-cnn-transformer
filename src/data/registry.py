"""Dataset registry: the single place where datasets are declared.

Adding a dataset = adding one block to configs/datasets.yaml. Nothing in the
model or training code needs to know the dataset's name.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from ..utils.config import load_yaml

REGISTRY_PATH = Path(__file__).resolve().parents[2] / "configs" / "datasets.yaml"


@dataclass
class DatasetSpec:
    name: str
    root: str
    labels: str
    image_col: str
    grade_col: str
    image_dir: str = ""
    label_map: dict = field(default_factory=dict)
    has_quality: bool = False
    quality_col: Optional[str] = None

    @property
    def labels_path(self) -> Path:
        return Path(self.labels)


def load_registry(path: str | Path = REGISTRY_PATH) -> dict[str, DatasetSpec]:
    raw = load_yaml(path)
    out: dict[str, DatasetSpec] = {}
    for name, block in raw.items():
        if not isinstance(block, dict):
            continue
        out[name] = DatasetSpec(
            name=name,
            root=block["root"],
            labels=block["labels"],
            image_col=block["image_col"],
            grade_col=block["grade_col"],
            image_dir=block.get("image_dir", ""),
            label_map=block.get("label_map", {}),
            has_quality=bool(block.get("has_quality", False)),
            quality_col=block.get("quality_col"),
        )
    return out
