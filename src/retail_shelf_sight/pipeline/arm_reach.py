"""Zone-free trigger, for cameras without shelf zones: a person stretches an arm out, and soon after
moves a hand to the waist or out of sight against the body. Only that sequence makes a clip.

Cameras with zones use the shelf-area reach in `incidents.py` instead. An arm stretched away from
the body needs no zones per camera, and isn't fooled by a hand hanging at someone's side that only
overlaps a shelf in the 2D image.

Every length is measured against the person's own body, so distance from the camera cancels out.
Camera angle doesn't fully cancel: an arm reaching toward the camera looks shorter.
"""

from collections import abc
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .incidents import (
    MAX_BODY_SPEED,
    MAX_CLIP_SEC,
    MIN_REACH_SEC,
    OVERLAP_SEC,
    PRE_ROLL_SEC,
    WATCH_POST_SEC,
    Incident,
    Move,
    Reach,
    _body_speed,
    _runs,
)

REACH_EXTENSION = 0.9  # wrist distance from the torso line, in body sizes: an arm stretched out, not hanging or holding
REACH_GAP_SEC = 0.5  # a wrist briefly lost or dipping is still the same reach
SMOOTH_FRAMES = 3
SEQUENCE_SEC = 60.0  # the hand move must follow the reach within this time to count as one sequence


@dataclass
class ArmReach(Reach):
    @property
    def kept(self) -> bool:
        """Long enough and feet still. No hand-travel filter: the arm being out is itself the
        movement, and a hand held still at a shelf is still a reach."""
        return self.end_sec - self.start_sec >= MIN_REACH_SEC and self.body_speed <= MAX_BODY_SPEED


@dataclass
class Sequence:
    reach: Reach
    move: Move


def body_size(table: pd.DataFrame) -> pd.Series:
    """Per track: the larger of median torso length and median shoulder width, in pixels. Torso length
    shrinks when someone bends, shoulder width when they turn side-on; the larger of the two over the
    whole track is steadier than either in one frame."""
    torso = np.hypot(
        (table.left_shoulder_x + table.right_shoulder_x) / 2 - table.hip_x,
        (table.left_shoulder_y + table.right_shoulder_y) / 2 - table.hip_y,
    )
    shoulders = np.hypot(table.left_shoulder_x - table.right_shoulder_x, table.left_shoulder_y - table.right_shoulder_y)
    per_track = (
        pd.DataFrame({"track_id": table.track_id, "torso": torso, "shoulders": shoulders}).groupby("track_id").median()
    )
    return per_track.max(axis=1)


def extension(table: pd.DataFrame) -> pd.DataFrame:
    """Per row, how far each wrist is from the torso line (shoulder midpoint to hip midpoint), in body
    sizes. A hanging arm or a hand holding something in front of the chest stays low; an arm stretched
    out to a shelf goes high. NaN when the wrist, shoulders or hips aren't visible."""
    size = table.track_id.map(body_size(table)).to_numpy()
    ax, ay = (table.left_shoulder_x + table.right_shoulder_x) / 2, (table.left_shoulder_y + table.right_shoulder_y) / 2
    vx, vy = table.hip_x - ax, table.hip_y - ay
    out = {}
    for wrist in ("left", "right"):
        px, py = table[f"{wrist}_x"], table[f"{wrist}_y"]
        t = (((px - ax) * vx + (py - ay) * vy) / np.maximum(vx * vx + vy * vy, 1e-6)).clip(0, 1)
        out[wrist] = np.hypot(px - (ax + t * vx), py - (ay + t * vy)) / size
    return pd.DataFrame(out, index=table.index)


def find_arm_reaches(table: pd.DataFrame) -> list[ArmReach]:
    """Every stretch where a wrist stays beyond REACH_EXTENSION, kept or not, so the filters can be
    inspected. hand_travel is recorded for comparison with the shelf-area reach but not filtered on."""
    if "left_ext" not in table:
        table = table.join(extension(table).add_suffix("_ext"))
    reaches = []
    for track_id, track in table.groupby("track_id"):
        track = track.sort_values("t").reset_index(drop=True)
        t = track.t.to_numpy()
        for wrist in ("left", "right"):
            ext = track[f"{wrist}_ext"].rolling(SMOOTH_FRAMES, center=True, min_periods=1).median().to_numpy()
            with np.errstate(invalid="ignore"):
                out = ext > REACH_EXTENSION
            for a, b in _runs(out, t, max_gap=REACH_GAP_SEC):
                x, y = track[f"{wrist}_x"].iloc[a : b + 1], track[f"{wrist}_y"].iloc[a : b + 1]
                height = max(float(track.height.iloc[a : b + 1].median()), 1.0)
                travel = float(np.hypot(np.ptp(x.dropna()), np.ptp(y.dropna())) / height) if x.notna().any() else 0.0
                reaches.append(
                    ArmReach(
                        int(track_id),
                        wrist,
                        float(t[a]),
                        float(t[b]),
                        travel,
                        _body_speed(track, float(t[a]), float(t[b])),
                    )
                )
    return sorted(reaches, key=lambda r: (r.start_sec, r.end_sec))


def pair_sequences(reaches: abc.Sequence[Reach], moves: list[Move], persons: dict[int, int]) -> list[Sequence]:
    """Each hand move paired with the same person's latest kept reach that started before it, if that
    reach ended at most SEQUENCE_SEC earlier. Moves with no such reach are dropped."""
    out = []
    for m in moves:
        person = persons[m.track_id]
        before = [
            r
            for r in reaches
            if r.kept and persons[r.track_id] == person and r.start_sec <= m.t_sec <= r.end_sec + SEQUENCE_SEC
        ]
        if before:
            out.append(Sequence(max(before, key=lambda r: r.start_sec), m))
    return out


def build_sequence_clips(
    sequences: list[Sequence], reaches: abc.Sequence[Reach], persons: dict[int, int], video_end_sec: float
) -> list[Incident]:
    """One clip per sequence, from just before the person's first reach in the run-up to just after
    the hand move, at most MAX_CLIP_SEC long; if they are further apart, the start is cut so the hand
    move stays in. A new clip starts at most OVERLAP_SEC before the person's previous clip ends.
    A sequence whose hand move falls inside an earlier clip of the same person extends that clip
    (up to the limit) instead of making a new one."""
    clips: list[Incident] = []
    for s in sorted(sequences, key=lambda s: s.move.t_sec):
        person = persons[s.move.track_id]
        current = next((c for c in clips if c.person == person and c.start_sec <= s.move.t_sec <= c.end_sec), None)
        if current is not None:
            current.end_sec = min(
                max(current.end_sec, s.move.t_sec + WATCH_POST_SEC), current.start_sec + MAX_CLIP_SEC, video_end_sec
            )
            current.track_ids |= {s.reach.track_id, s.move.track_id}
            current.reaches.append(s.reach)
            current.move_secs.append(s.move.t_sec)
            continue
        end = min(s.move.t_sec + WATCH_POST_SEC, video_end_sec)
        # The earliest reach of the run-up; an arm held out for longer than SEQUENCE_SEC (e.g. while
        # restocking) has no reach starting inside the window, so fall back to the paired one.
        first = min(
            (
                r.start_sec
                for r in reaches
                if r.kept
                and persons[r.track_id] == person
                and s.move.t_sec - SEQUENCE_SEC <= r.start_sec <= s.move.t_sec
            ),
            default=s.reach.start_sec,
        )
        previous_end = max((c.end_sec for c in clips if c.person == person), default=0.0)
        start = max(0.0, first - PRE_ROLL_SEC, end - MAX_CLIP_SEC, previous_end - OVERLAP_SEC)
        move = "moved to the waist" if s.move.kind == "hand_to_waist" else "went out of sight against the body"
        reason = f"{s.reach.wrist} arm reached out at {s.reach.start_sec:.1f}s, then the {s.move.wrist} hand {move} at {s.move.t_sec:.1f}s"
        clips.append(
            Incident(
                person,
                {s.reach.track_id, s.move.track_id},
                start,
                end,
                max(s.reach.start_sec, start),
                [s.reach],
                kind="sequence",
                reason=reason,
                move_secs=[s.move.t_sec],
            )
        )
    return clips
