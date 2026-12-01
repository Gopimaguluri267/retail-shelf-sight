"""The images a clip is judged on: frames picked around the trigger (or the clip's last hand move),
each turned into a wide view of the whole scene or a close-up of the person, with the person's green
box (and any group members' boxes) drawn fresh on each image. Frames come from the original video
using the clip's `.boxes.json`, so close-ups keep full resolution. Images sent to a hosted model are
face-blurred here (the `blur` argument).
"""

import json
from collections.abc import Callable, Sequence
from pathlib import Path

import cv2
import numpy as np

WINDOW_BEFORE_SEC = 1.0  # close-ups start just before the reach
WINDOW_SEC = 8.0
SAMPLE_FPS = 2
CONTEXT_FRAMES = 3  # whole-scene views spread over the full clip: before, during, after
WHOLE_WIDTH = 1024
BLURRED_WHOLE_DETAIL = (
    384  # with blur on, wide views are first reduced to this width, so a face both detectors miss is a few pixels
)
CROP_SIZE = 768
CROP_MARGIN = 0.35

GREEN = (0, 255, 0)
GROUP_COLORS = {"A": (0, 165, 255), "B": (255, 0, 255), "C": (255, 255, 0)}  # BGR: orange, magenta, cyan
DENSE_FPS = 4  # close-ups this often within DENSE_SEC of a hand move
DENSE_SEC = 1.0
MAX_CLOSEUPS = 20
SECOND_BLUR_MIN_ZOOM = 2.0  # the close-up is blurred again only if it enlarges the frame at least this much: on low-res video faces become findable then; on sharp cameras the full-frame pass already sees them
MAX_GROUP_ZOOM_OUT = 2.0  # a group close-up is at most this many times wider than the person's own


SEQUENCE_LEAD_SEC = (
    4.0  # with WINDOW_BEFORE_SEC and WINDOW_SEC: close-ups run from 5 s before the last hand move to 3 s after it
)


def closeup_anchor(trigger_sec: float, move_secs: list[float]) -> float:
    """Time the close-ups are built around: the trigger, or later when the clip has hand moves, so the
    last hand move is in view. The last one, not the first: on labelled public theft video this put
    more of the theft in the close-ups. Used for sequence clips and for reach clips with a hand move
    inside them."""
    return max(trigger_sec, max(move_secs) - SEQUENCE_LEAD_SEC) if move_secs else trigger_sec


def closeup_kind(kind: str, trigger_sec: float, move_secs: list[float]) -> str:
    """The prompt.EVENT_DESCRIPTION key that fits where the close-ups ended up: a reach clip whose close-ups
    moved to a hand move is described like a sequence clip ("around the moment their hand moved")."""
    return "sequence" if kind == "reach" and closeup_anchor(trigger_sec, move_secs) > trigger_sec else kind


def pick_frames(
    frames: list[dict], trigger_sec: float, move_secs: Sequence[float] = ()
) -> tuple[tuple[float, float], list[dict], list[dict]]:
    """Close-ups at SAMPLE_FPS over WINDOW_SEC starting just before the trigger, kept inside the
    tracked span; whole views spread over the full clip. Each target snaps to the nearest tracked
    frame, and duplicates are dropped. Hand moves inside the window add close-ups at DENSE_FPS for
    DENSE_SEC either side, up to MAX_CLOSEUPS in all (the regular ones farthest from a move go first)."""
    times = np.array([f["t_sec"] for f in frames])
    start = float(np.clip(trigger_sec - WINDOW_BEFORE_SEC, times[0], max(times[0], times[-1] - WINDOW_SEC)))
    end = min(start + WINDOW_SEC, float(times[-1]))

    def snap(targets):
        return {int(np.abs(times - t).argmin()) for t in targets}

    def nearest(targets):
        return [frames[i] for i in sorted(snap(targets))]

    targets = start + np.arange(int(round((end - start) * SAMPLE_FPS)) or 1) / SAMPLE_FPS
    moves = [m for m in move_secs if start <= m <= end]
    if not moves:
        closeups = nearest(targets)
    else:

        def by_distance(idx):  # nearest a move first
            return sorted(idx, key=lambda i: min(abs(times[i] - m) for m in moves))

        dense = by_distance(
            snap(
                np.concatenate([m + np.arange(-DENSE_SEC, DENSE_SEC + 1e-6, 1 / DENSE_FPS) for m in moves]).clip(
                    start, end
                )
            )
        )
        regular = by_distance(snap(targets) - set(dense))
        closeups = [frames[i] for i in sorted((dense + regular)[:MAX_CLOSEUPS])]
    context = nearest(np.linspace(times[0], times[-1], CONTEXT_FRAMES))
    return (start, end), closeups, context


def _stamp(img: np.ndarray, text: str) -> np.ndarray:
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.rectangle(img, (0, 0), (w + 12, h + 14), (0, 0, 0), -1)
    cv2.putText(img, text, (6, h + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return img


def _label(t: float, number: int | None) -> str:
    return f"#{number} t={t:.1f}s" if number else f"t={t:.1f}s"


def _draw_boxes(
    img: np.ndarray, box: list[float], group: Sequence[dict], shift: tuple[float, float], scale: float, width: int
) -> None:
    """The target in green; group members (pipeline/clips.py) in their own colour with their letter."""
    for b, color, letter in [(box, GREEN, None)] + [
        (g["box_xyxy"], GROUP_COLORS[g["label"]], g["label"]) for g in group
    ]:
        x1, y1, x2, y2 = (int(round((v - shift[i % 2]) * scale)) for i, v in enumerate(b))
        cv2.rectangle(img, (x1, y1), (x2, y2), color, width)
        if letter:
            cv2.putText(img, letter, (x1 + 4, y1 + 28), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3)


def whole_view(
    frame: np.ndarray, box: list[float], t: float, number: int | None = None, group: Sequence[dict] = ()
) -> np.ndarray:
    scale = WHOLE_WIDTH / frame.shape[1]
    small = cv2.resize(frame, (WHOLE_WIDTH, round(frame.shape[0] * scale)), interpolation=cv2.INTER_AREA)
    _draw_boxes(small, box, group, (0, 0), scale, 3)
    return _stamp(small, _label(t, number))


def crop_rect(box: list[float], frame_w: int, frame_h: int) -> tuple[int, int, int]:
    x1, y1, x2, y2 = box
    side = min(max(x2 - x1, y2 - y1) * (1 + 2 * CROP_MARGIN), frame_w, frame_h)
    left = int(np.clip((x1 + x2) / 2 - side / 2, 0, frame_w - side))
    top = int(np.clip((y1 + y2) / 2 - side / 2, 0, frame_h - side))
    return left, top, int(side)


def crop_view(
    frame: np.ndarray,
    box: list[float],
    t: float,
    blur: Callable[[np.ndarray], np.ndarray] | None = None,
    number: int | None = None,
    group: Sequence[dict] = (),
) -> np.ndarray:
    """Square cut from the original frame around the person, resized to CROP_SIZE. The box is moved
    by the same shift and scale as the picture, so it stays on the person. `blur` runs again on the
    enlarged cut (SECOND_BLUR_MIN_ZOOM or more), before the box is drawn, where faces are bigger and easier to find. With a group,
    the cut spans everyone in it, unless that would shrink the person by more than MAX_GROUP_ZOOM_OUT;
    then it stays on the person and group members are boxed where they show."""
    boxes = [box] + [g["box_xyxy"] for g in group]
    span = [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]
    left, top, side = crop_rect(span, frame.shape[1], frame.shape[0])
    if side > MAX_GROUP_ZOOM_OUT * crop_rect(box, frame.shape[1], frame.shape[0])[2]:
        left, top, side = crop_rect(box, frame.shape[1], frame.shape[0])
    interp = cv2.INTER_AREA if side > CROP_SIZE else cv2.INTER_CUBIC
    crop = cv2.resize(frame[top : top + side, left : left + side], (CROP_SIZE, CROP_SIZE), interpolation=interp)
    crop = blur(crop) if blur and CROP_SIZE / side >= SECOND_BLUR_MIN_ZOOM else crop
    _draw_boxes(crop, box, group, (left, top), CROP_SIZE / side, 2)
    return _stamp(crop, _label(t, number))


def render_view(
    frame: np.ndarray,
    f: dict,
    view: str,
    blur: Callable[[np.ndarray], np.ndarray] | None = None,
    number: int | None = None,
) -> np.ndarray:
    """One image as sent: a wide view ("whole") or a close-up ("crop") of the tracked frame `f`.
    `blur` runs on the full frame first; wide views then also lose detail (BLURRED_WHOLE_DETAIL).
    `number` adds "#k" before the time stamp, so the model can cite images by number."""
    if blur:
        frame = blur(frame)
        if view == "whole" and frame.shape[1] > BLURRED_WHOLE_DETAIL:
            h, w = frame.shape[:2]
            small = cv2.resize(
                frame, (BLURRED_WHOLE_DETAIL, round(h * BLURRED_WHOLE_DETAIL / w)), interpolation=cv2.INTER_AREA
            )
            frame = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    group = f.get("group", [])
    if view == "whole":
        return whole_view(frame, f["box_xyxy"], f["t_sec"], number, group)
    return crop_view(frame, f["box_xyxy"], f["t_sec"], blur, number, group)


def read_frames(video: Path, wanted: set[int]) -> dict[int, np.ndarray]:
    """The wanted frames, read in one pass from the first to the last: seeking to each one separately
    decodes the same stretch of video again every time. Close-ups often sit seconds apart, so frames
    in long gaps are skipped with a seek instead."""
    cap = cv2.VideoCapture(str(video))
    out, pos = {}, None
    for n in sorted(wanted):
        if pos is None or n < pos or n - pos > 60:
            cap.set(cv2.CAP_PROP_POS_FRAMES, n)
            pos = n
        while pos < n:
            cap.grab()
            pos += 1
        ok, frame = cap.read()
        assert ok, f"could not read frame {n} of {video.name}"
        out[n], pos = frame, n + 1
    cap.release()
    return out


def write_images(
    clip_path: Path,
    source_dir: Path,
    trigger_sec: float,
    out_dir: Path,
    kind: str = "reach",
    blur: Callable[[np.ndarray], np.ndarray] | None = None,
    numbered: bool = False,
    move_secs: Sequence[float] = (),
) -> dict:
    """Build and save the images for one clip. Returns the image paths and times, the chosen window
    and how many are wide views and close-ups. `blur` is applied to each full frame before the views are cut and the box is drawn;
    wide views also lose detail then (BLURRED_WHOLE_DETAIL). `numbered` burns "#k" into each image.
    `move_secs` adds denser close-ups around hand moves; a frame's "group" boxes are drawn too (pipeline/clips.py)."""
    side = json.loads(clip_path.with_suffix(".boxes.json").read_text())
    window, closeups, context = pick_frames(side["frames"], trigger_sec, move_secs)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.jpg"):
        old.unlink()

    frames = read_frames(source_dir / side["source_video"], {f["source_frame"] for f in context + closeups})
    paths: list[str] = []
    times: list[float] = []
    for view, chosen in (("whole", context), ("crop", closeups)):
        for f in chosen:
            img = render_view(frames[f["source_frame"]], f, view, blur, len(paths) + 1 if numbered else None)
            path = out_dir / f"{len(paths) + 1:02d}_{view}_{f['source_frame']:05d}.jpg"
            cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            paths.append(str(path))
            times.append(f["t_sec"])
    return {"images": paths, "times": times, "window": window, "n_context": len(context), "n_closeups": len(closeups)}
