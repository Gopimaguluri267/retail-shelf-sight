"""Shelf zones: one YAML file per camera (configs/cameras/<name>.yaml, see example.yaml) with the
shelf outlines as polygons, in the pixels of the image they were drawn on. Zones are camera-specific
and don't transfer between cameras. A camera without a zone file uses the arm-reach trigger instead
(arm_reach.py). Zone files are made with `retail-shelf-sight make-zones`.
"""

from pathlib import Path

import yaml

Zones = dict[str, list[tuple[float, float]]]


def load_zone_file(path: Path) -> Zones:
    """{zone_name: [(x, y), ...]} from one zone file."""
    data = yaml.safe_load(path.read_text())
    zones = {name: [tuple(pt) for pt in verts] for name, verts in (data or {}).get("zones", {}).items()}
    bad = [name for name, verts in zones.items() if len(verts) < 3 or any(len(pt) != 2 for pt in verts)]
    if not zones or bad:
        raise ValueError(
            f"{path}: needs a 'zones' mapping of name -> at least 3 [x, y] points"
            + (f" (bad: {', '.join(bad)})" if bad else "")
        )
    return zones


def load_camera_zones(cameras_dir: Path, name: str) -> Zones | None:
    """A camera's zones from cameras_dir/<name>.yaml, or None if there is no such file."""
    path = cameras_dir / f"{name}.yaml"
    return load_zone_file(path) if path.exists() else None


def scale_zones(zones: Zones, drawn_size: tuple[int, int], frame_w: int, frame_h: int) -> Zones:
    """Zones drawn on a drawn_size (width, height) image, in the pixels of a frame_w x frame_h frame."""
    sx, sy = frame_w / drawn_size[0], frame_h / drawn_size[1]
    return {k: [(x * sx, y * sy) for x, y in v] for k, v in zones.items()}
