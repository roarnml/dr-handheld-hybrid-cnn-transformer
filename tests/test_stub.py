"""Smoke tests — grow as model/training packages land."""
from src.data.manifest import MANIFEST_COLUMNS


def test_package_imports():
    import src.data.bands  # noqa: F401
    import src.data.manifest  # noqa: F401
    import src.data.registry  # noqa: F401
    import src.utils.config  # noqa: F401


def test_manifest_columns():
    assert MANIFEST_COLUMNS[0] == "image_path"
    assert len(MANIFEST_COLUMNS) == 7
