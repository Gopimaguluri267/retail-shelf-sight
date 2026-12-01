"""Blur every head in a frame before it leaves this machine.

Two detectors, because each misses people the other finds:
- the pose model already used for tracking: each person's nose, eyes and ears (or shoulders, or
  the top of the box) mark a head region, including heads seen from behind or above;
- OpenCV's YuNet face detector: faces turned to the camera, including small ones far away or behind
  a counter, where the pose model finds no person.
YuNet also "finds" faces on shelves, bags and hands, most of all on enlarged low-resolution video;
the largest of those are dropped by size, so the blur doesn't hide the evidence. Regions are
pixelated. Sizes are generous on purpose: blurring a hand near the face is cheaper than sending a
face. Anyone both detectors miss is not blurred, so check the output on your cameras.
"""

from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from ..models import face_model_path

FACE_SCORE = 0.3  # low on purpose, as DETECT_CONF
FACE_WORK_WIDTH = 1920  # small frames are upscaled to this width so far-away faces are big enough to find
FACE_MARGIN = 0.4  # added on each side, as a share of the face size
MAX_FACE_VS_HEAD = (
    1.5  # faces bigger than this times the largest pose head region are false finds (common on upscaled low-res video)
)
MAX_FACE_SHARE = 0.22  # faces bigger than this share of the image width are false finds, also where the pose model finds no one; the largest real face seen in testing was 0.21

NOSE, LEFT_EAR, RIGHT_EAR, LEFT_SHOULDER, RIGHT_SHOULDER = 0, 3, 4, 5, 6
DETECT_CONF = 0.1  # low on purpose: a missed person keeps their face
KEYPOINT_CONF = 0.3
SURE_PERSON_CONF = 0.5  # a "face" on such a person's body but off their head is a false find; not lower: a less sure person's box can hold a second person's face
PIXEL_BLOCKS = 6  # the head region is reduced to this many blocks across


def head_regions(
    frame: np.ndarray, model: YOLO, device: str | None = None
) -> tuple[list[tuple[int, int, int, int]], np.ndarray]:
    """One (x1, y1, x2, y2) head region per detected person, and the boxes of people found with
    confidence of at least SURE_PERSON_CONF."""
    r = model.predict(frame, conf=DETECT_CONF, device=device, verbose=False)[0]
    if r.keypoints is None or len(r.boxes) == 0:
        return [], np.empty((0, 4))
    h, w = frame.shape[:2]
    regions = []
    boxes = r.boxes.xyxy.cpu().numpy()
    for box, kp, kc in zip(boxes, r.keypoints.xy.cpu().numpy(), r.keypoints.conf.cpu().numpy(), strict=True):
        x1, y1, x2, y2 = box
        head = kp[NOSE : RIGHT_EAR + 1][kc[NOSE : RIGHT_EAR + 1] > KEYPOINT_CONF]
        shoulders = kp[[LEFT_SHOULDER, RIGHT_SHOULDER]][kc[[LEFT_SHOULDER, RIGHT_SHOULDER]] > KEYPOINT_CONF]
        shoulder_w = float(np.linalg.norm(shoulders[0] - shoulders[1])) if len(shoulders) == 2 else 0.0
        # Head width from whichever cue is largest: face points, half the shoulder width, or a tenth
        # of the person's height. The region is a little wider than the head, and taller above it for hair.
        head_w = max(
            1.3 * float(np.ptp(head, axis=0).max()) if len(head) > 1 else 0.0, 0.5 * shoulder_w, 0.1 * (y2 - y1)
        )
        half = 0.75 * head_w
        if len(head):
            cx, cy = head.mean(axis=0)
        elif len(shoulders):
            cx, cy = shoulders.mean(axis=0)[0], shoulders[:, 1].min() - half
        else:
            cx, cy = (x1 + x2) / 2, y1 + half
        regions.append(
            (int(max(0, cx - half)), int(max(0, cy - 1.2 * half)), int(min(w, cx + half)), int(min(h, cy + half)))
        )
    return regions, boxes[r.boxes.conf.cpu().numpy() >= SURE_PERSON_CONF]


def load_face_detector(models_dir: Path | None = None) -> cv2.FaceDetectorYN:
    """The YuNet face detector, downloaded into the models folder on first use."""
    return cv2.FaceDetectorYN.create(str(face_model_path(models_dir)), "", (320, 320), FACE_SCORE, 0.3, 5000)


def face_regions(
    frame: np.ndarray,
    detector: cv2.FaceDetectorYN,
    max_size: float = np.inf,
    bodies: np.ndarray | None = None,
    heads: list[tuple[int, int, int, int]] | None = None,
) -> list[tuple[int, int, int, int]]:
    """Faces from YuNet, minus false finds: bigger than max_size, or centred on a found person's
    body but outside every head region."""
    bodies = np.empty((0, 4)) if bodies is None else bodies
    heads = heads or []

    def inside(x, y, rects):
        return any(x1 <= x <= x2 and y1 <= y <= y2 for x1, y1, x2, y2 in rects)

    h, w = frame.shape[:2]
    scale = max(1.0, FACE_WORK_WIDTH / w)
    work = (
        cv2.resize(frame, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_CUBIC) if scale > 1 else frame
    )
    detector.setInputSize((work.shape[1], work.shape[0]))
    _, faces = detector.detect(work)
    regions = []
    for x, y, fw, fh in faces[:, :4] / scale if faces is not None else []:
        cx, cy = x + fw / 2, y + fh / 2
        if max(fw, fh) > max_size or (inside(cx, cy, bodies) and not inside(cx, cy, heads)):
            continue
        m = FACE_MARGIN * max(fw, fh)
        regions.append((int(max(0, x - m)), int(max(0, y - m)), int(min(w, x + fw + m)), int(min(h, y + fh + m))))
    return regions


def pixelate(frame: np.ndarray, regions: list[tuple[int, int, int, int]]) -> np.ndarray:
    out = frame.copy()
    for x1, y1, x2, y2 in regions:
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        patch = out[y1:y2, x1:x2]
        small = cv2.resize(
            patch, (PIXEL_BLOCKS, max(1, round(PIXEL_BLOCKS * (y2 - y1) / (x2 - x1)))), interpolation=cv2.INTER_AREA
        )
        out[y1:y2, x1:x2] = cv2.resize(small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)
    return out


def blur_regions(
    frame: np.ndarray, model: YOLO, detector: cv2.FaceDetectorYN, device: str | None = None
) -> list[tuple[int, int, int, int]]:
    """Every region blur_heads pixelates: pose head regions plus the face finds that pass the filters."""
    heads, bodies = head_regions(frame, model, device)
    largest = max((x2 - x1 for x1, _, x2, _ in heads), default=0)
    max_size = min(MAX_FACE_VS_HEAD * largest if largest else np.inf, MAX_FACE_SHARE * frame.shape[1])
    return heads + face_regions(frame, detector, max_size, bodies, heads)


def blur_heads(frame: np.ndarray, model: YOLO, detector: cv2.FaceDetectorYN, device: str | None = None) -> np.ndarray:
    return pixelate(frame, blur_regions(frame, model, detector, device))


class CachedBlur:
    """blur_heads with the regions remembered per picture, so a frame shared by several clips is only
    analysed once (overlapping clips reuse many frames). Pictures are matched by their content, so a
    different picture never reuses another's regions."""

    def __init__(self, model: YOLO, detector: cv2.FaceDetectorYN, device: str | None = None, size: int = 2000):
        self.model, self.detector, self.device, self.size = model, detector, device, size
        self.cache: dict[tuple, list] = {}
        self.hits = self.misses = 0

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        key = (*frame.shape[:2], hash(frame[::8, ::8].tobytes()))
        regions = self.cache.get(key)
        if regions is None:
            self.misses += 1
            regions = blur_regions(frame, self.model, self.detector, self.device)
            if len(self.cache) >= self.size:
                self.cache.clear()
            self.cache[key] = regions
        else:
            self.hits += 1
        return pixelate(frame, regions)
