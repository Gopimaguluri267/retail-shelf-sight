"""Turn a shelf-highlighted screenshot into a camera's zone file.

1. Make an empty-store image of the camera: `retail-shelf-sight clean-plate <video> <camera>`.
2. In any image editor, paint over each shelf with a yellow highlighter (leave a small gap between
   neighbouring shelves), or draw a line around each one (style "outline"), and save a screenshot.
3. `retail-shelf-sight make-zones <clean.png> <highlighted.png> <camera>` writes
   configs/cameras/<camera>.yaml and <camera>_zones_check.png next to it; look at the check image
   before using the zones. Zone files and check images stay out of git (they show the store).
"""

from pathlib import Path

import cv2

from .zone_annotation import extract_zones, write_zones_yaml, zone_overlay


def run(
    clean: Path, highlighted: Path, camera: str, style: str = "highlight", out_dir: Path = Path("configs/cameras")
) -> Path:
    """Writes the zone file and its check image; returns the zone file."""
    result = extract_zones(clean, highlighted, style=style)
    polygons = result["polygons"]
    if not polygons:
        raise ValueError(
            "no shelves found: check that the highlighted image shows the same camera view as the clean image"
        )
    out = out_dir / f"{camera}.yaml"
    h, w = result["clean"].shape[:2]
    write_zones_yaml(polygons, out, f"Zones for camera {camera}, drawn on a {w}x{h} image (set zones_size: [{w}, {h}])")
    check = out_dir / f"{camera}_zones_check.png"
    if not cv2.imwrite(str(check), zone_overlay(result["clean"], polygons)):
        raise OSError(f"could not write {check}")
    al = result["alignment"]
    other = "outline" if style == "highlight" else "highlight"
    print(
        f"{len(polygons)} zones ({style} style) -> {out}\ncheck image -> {check}\n"
        f"alignment: {al.n_inliers} of {al.n_matches} matches, median error {al.median_error_px:.1f} px\n"
        f"If the zones in the check image don't follow the shelves you marked, re-run with --style {other}."
    )
    return out
