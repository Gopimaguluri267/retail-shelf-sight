"""Making a camera's zone file from a highlighted screenshot, on a synthetic image: a textured
"store" with two separate shelves painted over (a yellow highlighter roughly halves blue)."""

import cv2
import numpy as np
import pytest
import yaml

from retail_shelf_sight.offline import make_zones

SHELVES = ((100, 100, 400, 250), (600, 300, 900, 500))


def images(tmp_path, scale: float = 1.0, border: int = 0):
    rng = np.random.default_rng(1)
    clean = cv2.GaussianBlur(rng.integers(0, 255, (576, 1024, 3), dtype=np.uint8), (3, 3), 0)
    painted = clean.astype(np.float32)
    for x1, y1, x2, y2 in SHELVES:
        painted[y1:y2, x1:x2, 0] *= 0.5
    painted = painted.astype(np.uint8)
    if scale != 1.0:  # a screenshot: another size, with a border
        painted = cv2.resize(painted, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    painted = cv2.copyMakeBorder(painted, border, border, border, border, cv2.BORDER_CONSTANT, value=(30, 30, 30))
    cv2.imwrite(str(tmp_path / "clean.png"), clean)
    cv2.imwrite(str(tmp_path / "painted.png"), painted)
    return tmp_path / "clean.png", tmp_path / "painted.png"


@pytest.mark.parametrize("scale, border", [(1.0, 0), (1.5, 40)])
def test_painted_shelves_become_zones(tmp_path, scale, border):
    clean, painted = images(tmp_path, scale, border)
    out = make_zones.run(clean, painted, "cam1", out_dir=tmp_path / "zones")
    zones = yaml.safe_load(out.read_text())["zones"]
    found = sorted((np.array(p).min(axis=0).tolist() + np.array(p).max(axis=0).tolist()) for p in zones.values())
    assert len(found) == len(SHELVES)
    for got, want in zip(found, sorted(map(list, SHELVES)), strict=True):
        assert np.abs(np.array(got) - np.array(want)).max() <= 8, (got, want)
    assert (tmp_path / "zones" / "cam1_zones_check.png").exists()
    assert "zones_size: [1024, 576]" in out.read_text()


def test_unpainted_screenshot_is_an_error(tmp_path):
    clean, _ = images(tmp_path)
    with pytest.raises(ValueError, match="no shelves found"):
        make_zones.run(clean, clean, "cam1", out_dir=tmp_path / "zones")


def test_unreadable_image_is_named(tmp_path):
    clean, _ = images(tmp_path)
    with pytest.raises(FileNotFoundError, match="missing"):
        make_zones.run(clean, tmp_path / "missing.png", "cam1", out_dir=tmp_path / "zones")
