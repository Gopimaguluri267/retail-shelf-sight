"""The per-person keypoint table every trigger reads, and joining a person's track IDs.

Tracking runs the pose model with a persistent tracker (BoT-SORT), so each person keeps an ID while
in view. The table has one row per tracked person per frame: their box, wrists, shoulders and hip
midpoint (untrusted keypoints become NaN), and the elbow confidences used to tell a hidden hand
from one that left the image.
"""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .pose import (
    LEFT_ELBOW,
    LEFT_HIP,
    LEFT_SHOULDER,
    LEFT_WRIST,
    RIGHT_ELBOW,
    RIGHT_HIP,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
    default_device,
)

TRACK_FPS = 10  # the trigger thresholds were tuned at 8 fps; lower rates miss hand moves
TRACKER = "botsort.yaml"  # Ultralytics' built-in BoT-SORT settings
MIN_KP_CONF = 0.3  # keypoints below this confidence are not trusted

# Joining track IDs into one person: a short gap allows movement, a long gap only an almost
# stationary person (a tracker briefly losing someone, not someone else arriving).
CROSS_TRACK_TIME_GAP_SEC = 2.0
CROSS_TRACK_DIST_PX = 150.0
CROSS_TRACK_LONG_GAP_SEC = 8.0
CROSS_TRACK_LONG_GAP_DIST_PX = 40.0


def table_row(frame_idx: int, fps: float, track_id: int, box: list[float], xy: list, conf: list) -> dict:
    """One person in one frame: box as x1, y1, x2, y2; COCO-17 keypoints as (x, y) with confidences."""
    x1, y1, x2, y2 = box
    row = {
        "frame": frame_idx,
        "t": frame_idx / fps,
        "track_id": track_id,
        "foot_x": (x1 + x2) / 2,
        "foot_y": y2,
        "height": y2 - y1,
        "box_x1": x1,
        "box_y1": y1,
        "box_x2": x2,
        "box_y2": y2,
    }
    for name, idx in (("left", LEFT_WRIST), ("right", RIGHT_WRIST)):
        trusted = conf[idx] >= MIN_KP_CONF
        row[f"{name}_x"], row[f"{name}_y"] = xy[idx] if trusted else (np.nan, np.nan)
        row[f"{name}_c"] = conf[idx]
    row["left_elbow_c"], row["right_elbow_c"] = conf[LEFT_ELBOW], conf[RIGHT_ELBOW]
    for name, idx in (("left_shoulder", LEFT_SHOULDER), ("right_shoulder", RIGHT_SHOULDER)):
        row[f"{name}_x"], row[f"{name}_y"] = xy[idx] if conf[idx] >= MIN_KP_CONF else (np.nan, np.nan)
    hips_trusted = min(conf[LEFT_HIP], conf[RIGHT_HIP]) >= MIN_KP_CONF
    row["hip_x"], row["hip_y"] = (
        ((xy[LEFT_HIP][0] + xy[RIGHT_HIP][0]) / 2, (xy[LEFT_HIP][1] + xy[RIGHT_HIP][1]) / 2)
        if hips_trusted
        else (np.nan, np.nan)
    )
    return row


def track_table_streamed(
    video_path: Path, model, fps: float, device: str | None = None, stride: int = 1, tracker: str = "botsort.yaml"
) -> pd.DataFrame:
    """One row per tracked person per frame (see table_row), built while tracking frame by frame so
    long videos don't hold every frame's results in memory. `stride` tracks every n-th frame;
    `frame` stays the source video's frame number, so images can be cut from any frame of the original."""
    rows = []
    stream = model.track(
        source=str(video_path),
        tracker=tracker,
        persist=False,
        device=device or default_device(),
        verbose=False,
        stream=True,
        vid_stride=stride,
    )
    for n, r in enumerate(stream):
        if r.boxes.id is None:
            continue
        for i, tid in enumerate(r.boxes.id.int().tolist()):
            rows.append(
                table_row(
                    n * stride,
                    fps,
                    tid,
                    r.boxes.xyxy[i].tolist(),
                    r.keypoints.xy[i].tolist(),
                    r.keypoints.conf[i].tolist(),
                )
            )
    return pd.DataFrame(rows)


def track_video(video: Path, model, tracker: str = TRACKER) -> tuple[pd.DataFrame, float, float]:
    """Keypoint table of the whole video, tracked every `stride`-th frame. Returns table, fps, duration."""
    cap = cv2.VideoCapture(str(video))
    fps, n = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    stride = max(1, round(fps / TRACK_FPS))
    return track_table_streamed(video, model, fps, stride=stride, tracker=tracker), fps, n / fps


def person_ids(table: pd.DataFrame) -> dict[int, int]:
    """Map each track ID to one person ID, joining ID switches: a track that starts shortly after
    another ended, close to where it ended (see CROSS_TRACK_*). Tracks on screen together are never joined."""
    spans = {}
    for tid, g in table.sort_values("t").groupby("track_id"):
        first, last = g.iloc[0], g.iloc[-1]
        spans[int(tid)] = (
            first.t,
            last.t,
            (first.foot_x, first.foot_y - first.height / 2),
            (last.foot_x, last.foot_y - last.height / 2),
        )

    links = []
    for a, (_, a_end, _, a_pos) in spans.items():
        for b, (b_start, _, b_pos, _) in spans.items():
            gap = b_start - a_end
            if a != b and 0 <= gap <= CROSS_TRACK_LONG_GAP_SEC:
                dist = float(np.hypot(a_pos[0] - b_pos[0], a_pos[1] - b_pos[1]))
                if (
                    gap <= CROSS_TRACK_TIME_GAP_SEC and dist <= CROSS_TRACK_DIST_PX
                ) or dist <= CROSS_TRACK_LONG_GAP_DIST_PX:
                    links.append((dist, gap, a, b))

    groups = {tid: {tid} for tid in spans}
    owner = {tid: tid for tid in spans}
    for _, _, a, b in sorted(links):
        ra, rb = owner[a], owner[b]
        together = any(
            spans[x][0] <= spans[y][1] and spans[y][0] <= spans[x][1] for x in groups[ra] for y in groups[rb]
        )
        if ra != rb and not together:
            groups[rb] |= groups.pop(ra)
            owner.update({tid: rb for tid in groups[rb]})
    return owner
