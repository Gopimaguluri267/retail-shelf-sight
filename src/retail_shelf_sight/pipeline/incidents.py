"""What counts as a reach into a shelf, a hand moving to the body, and an incident clip. The
shelf-zone trigger lives here; arm_reach.py reuses its hand moves and clip rules.

A person can be tracked for hours (a shopkeeper, all day), so clip length must not follow track
length. Tracking stays continuous, but only a reach creates a clip, and every clip has a hard
maximum length.

Two kinds of clip:
- "reach": a hand reaching into the shelf area. Limited to one per person per COOLDOWN_SEC, because
  repeated browsing would otherwise flood the queue.
- "watch": after any kept reach, the person is watched for WATCH_SEC wherever they go. A hand moving
  to the waist, or disappearing against the body, makes a clip even during the reach cooldown,
  because concealment usually happens after the pick-up, often away from the shelf.

All thresholds are starting values chosen on two short videos, with no labeled theft to tune against.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from matplotlib.path import Path as MplPath

from .tracking import MIN_KP_CONF

PRE_ROLL_SEC = 3.0  # what led up to the reach
POST_ROLL_SEC = 8.0  # concealment happens after the pick-up, so keep watching after the hand leaves
MAX_CLIP_SEC = 20.0  # hard limit, however long the activity continues
OVERLAP_SEC = 2.0  # shared time when one person's activity continues into a new clip
COOLDOWN_SEC = 60.0  # one clip per person in this time, whichever shelf they reach into

MIN_REACH_SEC = 0.5  # shorter overlaps are keypoint jitter or an arm swinging past
REACH_GAP_SEC = 1.0  # a wrist briefly lost or leaving the shelf is still the same reach
MIN_HAND_TRAVEL = 0.10  # body heights; a hand resting over a shelf in the image isn't reaching
MAX_BODY_SPEED = 0.25  # body heights per second; faster means walking past the shelf

WATCH_SEC = 180.0  # how long after a reach the person is watched for concealment-type movement
WATCH_COOLDOWN_SEC = 20.0  # one watch clip per person in this time
WATCH_PRE_SEC = 3.0
WATCH_POST_SEC = 5.0
AT_WAIST = 0.20  # body heights from the hip midpoint: the hand is at the waist, pocket or bag
AWAY_FROM_WAIST = 0.35  # the hand must arrive from at least this far away, not just hang at the side
ARRIVE_WITHIN_SEC = 1.5
MIN_AT_WAIST_SEC = 0.5
HIDDEN_SEC = (0.5, 5.0)  # a hand out of sight for this long while its elbow stays visible


@dataclass
class Reach:
    track_id: int
    wrist: str
    start_sec: float
    end_sec: float
    hand_travel: float
    body_speed: float

    @property
    def kept(self) -> bool:
        return (
            self.end_sec - self.start_sec >= MIN_REACH_SEC
            and self.hand_travel >= MIN_HAND_TRAVEL
            and self.body_speed <= MAX_BODY_SPEED
        )


@dataclass
class Incident:
    person: int
    track_ids: set[int]
    start_sec: float
    end_sec: float
    trigger_sec: float
    reaches: list[Reach] = field(default_factory=list)
    kind: str = "reach"
    reason: str = "hand reached into the shelf area"
    move_secs: list[float] = field(
        default_factory=list
    )  # when each hand move inside the clip happened (sequence and reach clips)


@dataclass
class Move:
    """A concealment-type hand movement seen while a person is being watched."""

    track_id: int
    wrist: str
    kind: str  # "hand_to_waist" or "hand_hidden"
    t_sec: float


def _over_shelf(x: np.ndarray, y: np.ndarray, zones: dict) -> np.ndarray:
    """All of a camera's shelf polygons count as one shelf area: which shelf it is doesn't matter."""
    out = np.zeros(len(x), dtype=bool)
    points = np.column_stack([x, y])
    seen = ~np.isnan(x)
    for vertices in zones.values():
        out[seen] |= MplPath(vertices).contains_points(points[seen])
    return out


def _body_speed(track: pd.DataFrame, start: float, end: float) -> float:
    """Net movement of the feet from the second before the reach to the second after it. Comparing
    those two moments ignores the box widening while an arm is stretched out."""
    before = track[(track.t >= start - 1) & (track.t <= start)]
    after = track[(track.t >= end) & (track.t <= end + 1)]
    if before.empty or after.empty:
        return 0.0
    moved = np.hypot(after.foot_x.median() - before.foot_x.median(), after.foot_y.median() - before.foot_y.median())
    return float(moved / max(track.height.median(), 1) / max(end - start + 1, 1))


def find_reaches(table: pd.DataFrame, zones: dict) -> list[Reach]:
    """Every stretch where a wrist stays over the shelf area, kept or not, so the filters can be inspected."""
    reaches = []
    for track_id, track in table.groupby("track_id"):
        track = track.sort_values("t").reset_index(drop=True)
        for wrist in ("left", "right"):
            x = track[f"{wrist}_x"].rolling(5, center=True, min_periods=1).median().to_numpy()
            y = track[f"{wrist}_y"].rolling(5, center=True, min_periods=1).median().to_numpy()
            idx = np.flatnonzero(_over_shelf(x, y, zones))
            if len(idx):
                times = track.t.to_numpy()[idx]
                for run in np.split(idx, np.flatnonzero(np.diff(times) > REACH_GAP_SEC) + 1):
                    # A hand held over a shelf for hours still has to reach the cooldown check again.
                    chunks = int((track.t[run[-1]] - track.t[run[0]]) // MAX_CLIP_SEC) + 1
                    for chunk in np.array_split(run, chunks):
                        start, end = float(track.t[chunk[0]]), float(track.t[chunk[-1]])
                        height = max(float(track.height.iloc[chunk].median()), 1.0)
                        travel = np.hypot(np.ptp(x[chunk]), np.ptp(y[chunk])) / height
                        reaches.append(
                            Reach(int(track_id), wrist, start, end, float(travel), _body_speed(track, start, end))
                        )
    return sorted(reaches, key=lambda r: (r.start_sec, r.end_sec))


def build_incidents(
    reaches: list[Reach], persons: dict[int, int], video_end_sec: float
) -> tuple[list[Incident], list[Reach]]:
    """Group kept reaches into bounded clips. Returns the incidents and the reaches the cooldown skipped."""
    incidents: list[Incident] = []
    skipped: list[Reach] = []
    for reach in (r for r in sorted(reaches, key=lambda r: (r.start_sec, r.end_sec)) if r.kept):
        person = persons[reach.track_id]
        mine = [i for i in incidents if i.person == person]
        current = next((i for i in reversed(mine) if reach.start_sec <= i.end_sec), None)
        if current is not None:
            current.track_ids.add(reach.track_id)
            current.reaches.append(reach)
            current.end_sec = min(
                max(current.end_sec, reach.end_sec + POST_ROLL_SEC), current.start_sec + MAX_CLIP_SEC, video_end_sec
            )
            continue
        if any(reach.start_sec - i.trigger_sec < COOLDOWN_SEC for i in mine):
            skipped.append(reach)
            continue
        start = max(0.0, reach.start_sec - PRE_ROLL_SEC)
        if mine:
            start = max(start, mine[-1].end_sec - OVERLAP_SEC)
        end = min(reach.end_sec + POST_ROLL_SEC, start + MAX_CLIP_SEC, video_end_sec)
        incidents.append(Incident(person, {reach.track_id}, start, end, reach.start_sec, [reach]))
    return incidents, skipped


def _runs(mask: np.ndarray, times: np.ndarray, max_gap: float = 0.25) -> list[tuple[int, int]]:
    """(first, last) index of each stretch where mask is true, joining gaps up to max_gap seconds."""
    idx = np.flatnonzero(mask)
    if not len(idx):
        return []
    return [(int(r[0]), int(r[-1])) for r in np.split(idx, np.flatnonzero(np.diff(times[idx]) > max_gap) + 1)]


def concealment_moves(table: pd.DataFrame, reaches: Sequence[Reach], persons: dict[int, int]) -> list[Move]:
    """Concealment-type movements by people within WATCH_SEC after one of their kept reaches.
    Two signals, both relative to the person's own body so they work anywhere in the store:
    - hand_to_waist: a wrist arrives near the hip midpoint from at least AWAY_FROM_WAIST away and
      stays there MIN_AT_WAIST_SEC. A hand hanging at the side is already near the hips, so the
      arrival is what counts.
    - hand_hidden: a wrist goes out of sight for HIDDEN_SEC while its elbow stays visible, after
      having been visible: the hand went behind or into the body, a bag or clothing."""
    watch: dict[int, list[tuple[float, float]]] = {}
    for r in reaches:
        if r.kept:
            watch.setdefault(persons[r.track_id], []).append((r.start_sec, r.end_sec + WATCH_SEC))

    moves = []
    for track_id, track in table.groupby("track_id"):
        windows = watch.get(persons[int(track_id)])
        if not windows:
            continue
        track = track.sort_values("t").reset_index(drop=True)
        t = track.t.to_numpy()
        height = track.height.rolling(9, center=True, min_periods=1).median().to_numpy()
        for wrist in ("left", "right"):
            x = track[f"{wrist}_x"].rolling(3, center=True, min_periods=1).median().to_numpy()
            y = track[f"{wrist}_y"].rolling(3, center=True, min_periods=1).median().to_numpy()
            dist = np.hypot(x - track.hip_x.to_numpy(), y - track.hip_y.to_numpy()) / np.maximum(height, 1)
            with np.errstate(invalid="ignore"):
                at, away = dist <= AT_WAIST, dist >= AWAY_FROM_WAIST
            for a, b in _runs(at, t):
                came_from_away = away[(t >= t[a] - ARRIVE_WITHIN_SEC) & (t < t[a])].any()
                if t[b] - t[a] >= MIN_AT_WAIST_SEC and came_from_away:
                    moves.append(Move(int(track_id), wrist, "hand_to_waist", float(t[a])))

            visible = track[f"{wrist}_c"].to_numpy() >= MIN_KP_CONF
            hidden = ~visible & (track[f"{wrist}_elbow_c"].to_numpy() >= MIN_KP_CONF)
            for a, b in _runs(hidden, t):
                before = visible[(t >= t[a] - 1.5) & (t < t[a])]
                if HIDDEN_SEC[0] <= t[b] - t[a] <= HIDDEN_SEC[1] and len(before) and before.mean() >= 0.75:
                    moves.append(Move(int(track_id), wrist, "hand_hidden", float(t[a])))

        moves = [m for m in moves if m.track_id != int(track_id) or any(s <= m.t_sec <= e for s, e in windows)]
    return sorted(moves, key=lambda m: m.t_sec)


def build_watch_clips(
    moves: list[Move], incidents: list[Incident], persons: dict[int, int], video_end_sec: float
) -> tuple[list[Incident], list[Move]]:
    """One short clip per concealment-type move, unless an existing clip of that person already shows
    it or the person had a watch clip in the last WATCH_COOLDOWN_SEC. Returns the clips and the moves skipped.
    A move inside a reach clip is added to that clip's move_secs, so its close-ups can include it."""
    clips: list[Incident] = []
    skipped: list[Move] = []
    for m in moves:
        person = persons[m.track_id]
        reason = f"{m.wrist} hand {'moved to the waist' if m.kind == 'hand_to_waist' else 'went out of sight against the body'}"
        covered = [i for i in incidents + clips if i.person == person and i.start_sec <= m.t_sec <= i.end_sec]
        open_watch = next((i for i in covered if i.kind == "watch"), None)
        if open_watch is not None:
            open_watch.end_sec = min(
                max(open_watch.end_sec, m.t_sec + WATCH_POST_SEC), open_watch.start_sec + MAX_CLIP_SEC, video_end_sec
            )
            open_watch.track_ids.add(m.track_id)
            continue
        for i in covered:
            if i.kind == "reach":
                i.move_secs.append(m.t_sec)
        if covered or any(i.person == person and m.t_sec - i.trigger_sec < WATCH_COOLDOWN_SEC for i in clips):
            skipped.append(m)
            continue
        clips.append(
            Incident(
                person,
                {m.track_id},
                max(0.0, m.t_sec - WATCH_PRE_SEC),
                min(m.t_sec + WATCH_POST_SEC, video_end_sec),
                m.t_sec,
                kind="watch",
                reason=reason,
            )
        )
    return clips, skipped
