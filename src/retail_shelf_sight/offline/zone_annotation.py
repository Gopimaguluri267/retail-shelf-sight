"""Turn a highlighter-annotated screenshot of a camera frame into per-shelf zone polygons.

Workflow this supports (one camera at a time, scales to the full store rollout): export a clean
frame from the camera, the user paints over each shelf with a yellow highlighter in any image
tool and saves a screenshot, and this module recovers the painted regions as polygons in the
clean frame's own pixel coordinates.

Why each step exists (each found on real annotations):
- The annotated file is a screenshot — different size, extra border, alpha channel — so it is
  aligned to the clean frame with SIFT matches + a RANSAC similarity transform, not assumed to
  share its geometry.
- The highlight is found from the blue-channel ratio between annotated and clean frames. A yellow
  highlighter (multiply or alpha blend) scales blue by a roughly constant factor (~0.5 here)
  regardless of what's underneath, so this works on yellow/orange products too — unlike a
  "find yellow pixels" color threshold, which would fire on half the merchandise.
- Both images are blurred before taking the ratio. Without it, resampling the ~1.5x-scaled
  screenshot back to native resolution leaves speckle on every sharp edge and on textured floor
  (measured: open aisle floor went from heavy speckle to 0% coverage after blurring).
- Only small holes are filled. Filling every enclosed hole swallowed an entire unpainted wall
  that happened to be boxed in by painted shelves on three sides.
- Shelves painted as one continuous stroke (common along store walls) are split with a watershed
  seeded from the thick interior of each stroke, so they separate at narrow joins. The split
  threshold (`core_frac`) was tuned by eye on two frames — treat it as provisional. The reliable
  fix is upstream: leave a small visible gap between neighbouring shelves when painting, and
  connected components separate them with no heuristic at all.
"""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml


@dataclass
class Alignment:
    matrix: np.ndarray  # 2x3 similarity transform: annotated -> clean frame coords
    n_matches: int
    n_inliers: int
    median_error_px: float
    scale: float
    rotation_deg: float


def align_annotation(clean_bgr: np.ndarray, annotated_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, Alignment]:
    """Warp the annotated screenshot onto the clean frame. Returns (warped, valid_mask, Alignment)."""
    sift = cv2.SIFT_create(nfeatures=8000)  # type: ignore[attr-defined]
    k1, d1 = sift.detectAndCompute(cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2GRAY), None)
    k2, d2 = sift.detectAndCompute(cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2GRAY), None)
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(d2, d1, k=2)
    good = [m for m, n in pairs if m.distance < 0.7 * n.distance]
    src = np.array([k2[m.queryIdx].pt for m in good], dtype=np.float32)
    dst = np.array([k1[m.trainIdx].pt for m in good], dtype=np.float32)
    matrix, inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0)
    if matrix is None:
        raise ValueError("could not align annotated image to the clean frame — is it the same camera frame?")
    keep = inliers.ravel() == 1
    projected = cv2.transform(src[keep].reshape(-1, 1, 2), matrix).reshape(-1, 2)
    err = np.linalg.norm(projected - dst[keep], axis=1)

    h, w = clean_bgr.shape[:2]
    warped = cv2.warpAffine(annotated_bgr, matrix, (w, h), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    valid = cv2.warpAffine(
        np.full(annotated_bgr.shape[:2], 255, np.uint8), matrix, (w, h), flags=cv2.INTER_NEAREST, borderValue=0
    )
    info = Alignment(
        matrix=matrix,
        n_matches=len(good),
        n_inliers=int(keep.sum()),
        median_error_px=float(np.median(err)),
        scale=float(np.hypot(matrix[0, 0], matrix[1, 0])),
        rotation_deg=float(np.degrees(np.arctan2(matrix[1, 0], matrix[0, 0]))),
    )
    return warped, valid, info


def _fill_small_holes(mask: np.ndarray, max_hole_area: float) -> np.ndarray:
    n, lab, stats, _ = cv2.connectedComponentsWithStats(
        cv2.bitwise_not(mask), connectivity=8
    )  # 8, as the zones were validated with (a positional 4 here was silently ignored)
    small = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] <= max_hole_area]
    out = mask.copy()
    out[np.isin(lab, small)] = 255
    return out


def highlight_mask(
    clean_bgr: np.ndarray,
    warped_bgr: np.ndarray,
    valid: np.ndarray,
    blur_sigma_at_1024: float = 4.0,
    max_hole_frac: float = 0.01,
) -> tuple[np.ndarray, float]:
    """Binary mask (uint8 0/255) of highlighted pixels in clean-frame coords, plus the Otsu
    threshold chosen on the blue ratio. Kernel sizes scale with resolution (tuned at 1024px wide)."""
    s = max(clean_bgr.shape[:2]) / 1024.0
    sigma = blur_sigma_at_1024 * s
    clean_blur = cv2.GaussianBlur(clean_bgr.astype(np.float32), (0, 0), sigma)
    ann_blur = cv2.GaussianBlur(warped_bgr.astype(np.float32), (0, 0), sigma)
    blue_ratio = (ann_blur[..., 0] + 8) / (clean_blur[..., 0] + 8)

    # stay clear of the screenshot border, where blur bleeds the black warp padding inward
    inner = cv2.erode(valid, np.ones((int(6 * sigma) | 1,) * 2, np.uint8))
    vals = np.clip(blue_ratio[inner > 0], 0, 1.5)
    t, _ = cv2.threshold(
        (vals / 1.5 * 255).astype(np.uint8).reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    threshold = t / 255 * 1.5

    mask = ((blue_ratio < threshold) & (inner > 0)).astype(np.uint8) * 255
    mask = _fill_small_holes(mask, max_hole_frac * mask.size)
    return mask, float(threshold)


def split_regions(mask: np.ndarray, core_frac: float = 0.35, min_area_frac: float = 0.003) -> np.ndarray:
    """Label image (int32, 0 = background) with one label per shelf piece. Watershed seeded from
    each stroke's thick interior, so strokes joined only by a narrow neck come apart."""
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    core = (dist > core_frac * dist.max()).astype(np.uint8)
    n_cores, markers = cv2.connectedComponents(core)
    markers = markers.astype(np.int32)
    background_label = n_cores
    markers[cv2.dilate(mask, np.ones((3, 3), np.uint8)) == 0] = background_label
    ws = cv2.watershed(cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR), markers)

    labels = np.zeros(mask.shape, np.int32)
    min_area = min_area_frac * mask.size
    next_label = 1
    for core_label in range(1, n_cores):
        piece = (ws == core_label) & (mask > 0)
        if piece.sum() >= min_area:
            labels[piece] = next_label
            next_label += 1
    return labels


def regions_to_polygons(labels: np.ndarray, epsilon_frac: float = 0.002) -> list[list[tuple[int, int]]]:
    """One simplified outer polygon per label, ordered left to right by centroid. Uses the outer
    contour only, so unpainted gaps inside a shelf (a person standing in front of it, say) are
    still treated as shelf — the shelf continues behind them."""
    polygons = []
    for label in range(1, labels.max() + 1):
        piece = (labels == label).astype(np.uint8)
        contours, _ = cv2.findContours(piece, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        largest = max(contours, key=cv2.contourArea)
        approx = cv2.approxPolyDP(largest, epsilon_frac * cv2.arcLength(largest, True), True)
        polygons.append([(int(x), int(y)) for x, y in approx.reshape(-1, 2)])
    polygons.sort(key=lambda p: np.mean([x for x, _ in p]))
    return polygons


def outline_labels(
    clean_bgr: np.ndarray,
    annotated_bgr: np.ndarray,
    matrix: np.ndarray,
    min_area_frac: float = 0.002,
    min_thickness_at_1024: float = 14.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Label image (clean-frame coords) with one label per shape the user outlined, plus the stroke
    mask in annotation coords. Shapes are filled in the screenshot's own coordinates: an outline
    along the image edge often runs into the screenshot's margin, so it only closes there.
    The pen colour isn't assumed - it is the dominant colour of the strongly changed pixels."""
    ah, aw = annotated_bgr.shape[:2]
    inverse = cv2.invertAffineTransform(matrix)
    clean_in_ann = cv2.warpAffine(clean_bgr, inverse, (aw, ah), flags=cv2.INTER_LINEAR)
    inside = cv2.warpAffine(np.full(clean_bgr.shape[:2], 255, np.uint8), inverse, (aw, ah), flags=cv2.INTER_NEAREST) > 0

    lab_ann = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab_clean = cv2.cvtColor(clean_in_ann, cv2.COLOR_BGR2LAB).astype(np.float32)
    change = np.linalg.norm(cv2.GaussianBlur(lab_ann, (3, 3), 0) - cv2.GaussianBlur(lab_clean, (3, 3), 0), axis=2)
    pen = np.median(lab_ann[inside & (change > np.percentile(change[inside], 99))], axis=0)
    near_pen = np.linalg.norm(lab_ann - pen, axis=2) < 40
    stroke = (near_pen & ((change > 25) | ~inside)).astype(np.uint8) * 255
    k = max(3, int(round(aw / 400)) | 1)
    stroke = cv2.dilate(stroke, np.ones((k, k), np.uint8))
    gap = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(5, int(round(aw / 200)) | 1),) * 2)

    # Fill each drawn line on its own: a shelf is an area one outline encloses. Filling all lines
    # together also turned floor boxed in by neighbouring outlines into fake shelves.
    n_lines, lines, line_stats, _ = cv2.connectedComponentsWithStats(stroke, connectivity=8)
    ann_labels = np.zeros((ah, aw), np.int32)
    next_id = 1
    for line in range(1, n_lines):
        if line_stats[line, cv2.CC_STAT_AREA] < 0.002 * aw * ah / 10:
            continue  # stray specks, not a drawn outline
        own = cv2.morphologyEx(
            (lines == line).astype(np.uint8) * 255, cv2.MORPH_CLOSE, gap
        )  # bridges skips in this line only
        n, faces = cv2.connectedComponents(cv2.bitwise_not(own), connectivity=4)
        on_border = set(np.unique(np.concatenate([faces[0], faces[-1], faces[:, 0], faces[:, -1]])))
        for face in range(1, n):
            if face not in on_border:
                ann_labels[(faces == face) & (ann_labels == 0)] = next_id
                next_id += 1

    h, w = clean_bgr.shape[:2]
    warped = cv2.warpAffine(ann_labels.astype(np.float32), matrix, (w, h), flags=cv2.INTER_NEAREST).astype(np.int32)
    # the stroke itself belongs to the shape it outlines: grow each shape into the unlabeled line pixels
    grow = max(1, int(round(k * float(np.hypot(matrix[0, 0], matrix[1, 0])))))
    grown = cv2.dilate(warped.astype(np.float32), np.ones((2 * grow + 1,) * 2, np.uint8)).astype(np.int32)
    warped = np.where(warped == 0, grown, warped)

    labels = np.zeros((h, w), np.int32)
    min_thickness = min_thickness_at_1024 * max(h, w) / 1024
    next_label = 1
    for i in np.unique(warped[warped > 0]):
        piece = (warped == i).astype(np.uint8)
        thick = cv2.distanceTransform(piece, cv2.DIST_L2, 5).max()
        # Drops floor strips between two outlines that touch at both ends. On gt the strip was 11.6px
        # thick against 16.0px for the thinnest real shelf, so this cut is provisional.
        if piece.sum() >= min_area_frac * h * w and thick >= min_thickness:
            labels[piece > 0] = next_label
            next_label += 1
    return labels, stroke


def extract_zones(clean_path: Path, annotated_path: Path, core_frac: float = 0.35, style: str = "highlight") -> dict:
    """Full pass for one camera. `style` is how the shelves were marked: "highlight" (painted over)
    or "outline" (a line drawn around each shelf). Returns the polygons plus the intermediate images,
    so the result can be checked by eye (see zone_overlay)."""
    clean = cv2.imread(str(clean_path))
    annotated = cv2.imread(str(annotated_path), cv2.IMREAD_UNCHANGED)
    for img, path in ((clean, clean_path), (annotated, annotated_path)):
        if img is None:
            raise FileNotFoundError(f"cannot read image {path}")
    assert clean is not None and annotated is not None
    if annotated.ndim == 3 and annotated.shape[2] == 4:
        annotated = cv2.cvtColor(annotated, cv2.COLOR_BGRA2BGR)
    warped, valid, alignment = align_annotation(clean, annotated)
    if style == "outline":
        labels, _ = outline_labels(clean, annotated, alignment.matrix)
        mask, threshold = (labels > 0).astype(np.uint8) * 255, float("nan")
    else:
        mask, threshold = highlight_mask(clean, warped, valid)
        labels = split_regions(mask, core_frac=core_frac)
    polygons = regions_to_polygons(labels)
    return {
        "clean": clean,
        "warped": warped,
        "mask": mask,
        "labels": labels,
        "polygons": polygons,
        "threshold": threshold,
        "alignment": alignment,
    }


def zone_overlay(clean_bgr: np.ndarray, polygons: list[list[tuple[int, int]]]) -> np.ndarray:
    """The clean frame with each extracted zone outlined and numbered, to check the result by eye."""
    out = clean_bgr.copy()
    thick = max(2, out.shape[1] // 600)
    for i, poly in enumerate(polygons, start=1):
        pts = np.array(poly, dtype=np.int32)
        cv2.polylines(out, [pts], True, (0, 220, 255), thick)
        x, y = pts.mean(axis=0).astype(int)
        cv2.putText(out, str(i), (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, thick * 0.6, (0, 0, 255), thick)
    return out


def write_zones_yaml(
    polygons: list[list[tuple[int, int]]], out_path: Path, source_note: str, names: list[str] | None = None
) -> None:
    names = names or [f"shelf_{i + 1:02d}" for i in range(len(polygons))]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    body = {"zones": {name: [list(pt) for pt in poly] for name, poly in zip(names, polygons, strict=True)}}
    out_path.write_text(f"# {source_note}\n" + yaml.safe_dump(body, default_flow_style=None, sort_keys=False))
