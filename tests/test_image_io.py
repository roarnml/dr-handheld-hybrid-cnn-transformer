"""Path/unittest-friendly checks for image path resolution."""
from pathlib import Path

from src.data.image_io import IMAGE_EXTENSIONS, resolve_image_path


def test_resolve_appends_extension_when_missing(tmp_path: Path):
    png = tmp_path / "000c1434d8d7.png"
    png.write_bytes(b"")
    assert resolve_image_path(tmp_path / "000c1434d8d7") == png


def test_resolve_returns_literal_path_when_it_exists(tmp_path: Path):
    exact = tmp_path / "img.jpg"
    exact.write_bytes(b"")
    assert resolve_image_path(exact) == exact


def test_resolve_returns_path_when_nothing_exists(tmp_path: Path):
    missing = tmp_path / "nope"
    assert resolve_image_path(missing) == missing


def test_resolve_handles_each_known_extension(tmp_path: Path):
    for i, ext in enumerate(IMAGE_EXTENSIONS):
        f = tmp_path / f"x{i}{ext}"
        f.write_bytes(b"")
        assert resolve_image_path(tmp_path / f"x{i}") == f
