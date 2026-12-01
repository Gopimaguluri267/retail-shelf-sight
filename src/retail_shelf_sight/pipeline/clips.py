"""From a keypoint table to clips ready to judge: trigger, clip boundaries, groups and images. Used
by live mode, segments mode and `retail-shelf-sight replay`.

- images are cut from the original video at full resolution (tracking keeps source frame numbers);
- the trigger: the shelf-area reach plus watch (incidents.py) when the camera has shelf zones, the
  arm-reach sequence (arm_reach.py) when it doesn't;
- clips that run until a few seconds after the person's last hand move (CLIP_CAP_SEC at most), and
  watch clips that fall inside such a clip merged into it;
- groups: people who stay close to the clip's person are boxed too (labelled A, B, C);
- a log of every reach and hand move the cooldowns or pairing dropped, so trigger misses can be counted;
- a minimum person size, below which a clip is marked too small to judge and not sent.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from ..judge import images
from . import arm_reach, incidents
from .tracking import person_ids

CLIP_CAP_SEC = 30.0  # longer than incidents.MAX_CLIP_SEC (20 s): real thefts in public test video outlasted 20 s
END_AFTER_MOVE_SEC = incidents.WATCH_POST_SEC
GROUP_DISTANCE = 1.0  # box centres within this many of the clip person's heights
GROUP_MIN_SEC = 2.0  # for at least this long in the clip
MAX_GROUP = 3
MIN_PERSON_PX = 100  # median box height of the clip's person in the close-ups; smaller isn't judged


@dataclass
class Clip:
    kind: str
    person: int
    track_ids: list[int]
    start_sec: float
    end_sec: float
    trigger_sec: float
    reason: str
    move_secs: list[float] = field(default_factory=list)
    group: dict[str, list[int]] = field(default_factory=dict)  # label -> that person's track IDs

    @property
    def id(self) -> str:
        return f"{self.kind}_p{self.person}_{self.start_sec:.1f}-{self.end_sec:.1f}s"


def find_clips(
    table: pd.DataFrame, duration: float, zones: dict | None
) -> tuple[list[Clip], dict[int, int], list[dict]]:
    """Clips from the trigger that fits the camera, extended and grouped. Returns the clips, the
    person of each track, and the log of what was dropped."""
    persons = person_ids(table)
    last_seen = table.assign(person=table.track_id.map(persons)).groupby("person").t.max()
    dropped = []
    if zones:
        reaches = incidents.find_reaches(table, zones)
        reach_clips, skipped = incidents.build_incidents(reaches, persons, duration)
        moves = incidents.concealment_moves(table, reaches, persons)
        _extend(reach_clips, moves, persons, last_seen)
        # Watch clips are built against the extended reach clips, so a move inside one is added to
        # it rather than starting a watch clip, and the watch cooldown only counts real watch clips.
        watch_clips, skipped_moves = incidents.build_watch_clips(moves, reach_clips, persons, duration)
        found = reach_clips + watch_clips
        dropped += [
            {"what": "reach", "track_id": r.track_id, "t_sec": round(r.start_sec, 2), "why": "reach cooldown"}
            for r in skipped
        ]
        dropped += [
            {"what": "hand move", "track_id": m.track_id, "t_sec": round(m.t_sec, 2), "why": "watch cooldown"}
            for m in skipped_moves
            if not any(i.person == persons[m.track_id] and i.start_sec <= m.t_sec <= i.end_sec for i in found)
        ]
    else:
        arm_reaches = arm_reach.find_arm_reaches(table)
        moves = incidents.concealment_moves(table, arm_reaches, persons)
        sequences = arm_reach.pair_sequences(arm_reaches, moves, persons)
        found = arm_reach.build_sequence_clips(sequences, arm_reaches, persons, duration)
        _extend(found, moves, persons, last_seen)
        paired = {id(s.move) for s in sequences}
        dropped += [
            {
                "what": "hand move",
                "track_id": m.track_id,
                "t_sec": round(m.t_sec, 2),
                "why": "no arm reach in the 60 s before",
            }
            for m in moves
            if id(m) not in paired
        ]

    def moves_in(i):  # every hand move of the person inside the clip, watch clips included
        return sorted(
            {
                *i.move_secs,
                *(m.t_sec for m in moves if persons[m.track_id] == i.person and i.start_sec <= m.t_sec <= i.end_sec),
            }
        )

    clips = [
        Clip(i.kind, i.person, sorted(i.track_ids), i.start_sec, i.end_sec, i.trigger_sec, i.reason, moves_in(i))
        for i in found
    ]
    for c in clips:
        c.group = _group(c, table, persons)
    return clips, persons, dropped


def _extend(clips: list[incidents.Incident], moves, persons: dict[int, int], last_seen: pd.Series) -> None:
    """Run each clip until END_AFTER_MOVE_SEC after the person's last hand move, while they are in
    view, CLIP_CAP_SEC at most, and record those moves on it."""
    for c in clips:
        mine = [
            m for m in moves if persons[m.track_id] == c.person and c.start_sec <= m.t_sec <= c.start_sec + CLIP_CAP_SEC
        ]
        end = max([c.end_sec] + [m.t_sec + END_AFTER_MOVE_SEC for m in mine])
        c.end_sec = float(min(end, c.start_sec + CLIP_CAP_SEC, last_seen[c.person] + 0.5))
        inside = [m for m in mine if m.t_sec <= c.end_sec]
        c.move_secs = sorted({*c.move_secs, *(m.t_sec for m in inside)})
        c.track_ids |= {m.track_id for m in inside}


def _group(c: Clip, table: pd.DataFrame, persons: dict[int, int]) -> dict[str, list[int]]:
    """People whose box centre stays within GROUP_DISTANCE of the clip person's height from them for
    GROUP_MIN_SEC or more during the clip, closest-for-longest first, labelled A, B, C."""
    t = table[(table.t >= c.start_sec) & (table.t <= c.end_sec)].assign(
        cx=lambda d: (d.box_x1 + d.box_x2) / 2, cy=lambda d: (d.box_y1 + d.box_y2) / 2
    )
    me = t[t.track_id.isin(c.track_ids)].drop_duplicates("frame").set_index("frame")
    own = t.track_id.isin(c.track_ids) | (t.track_id.map(persons) == c.person)  # incl. the person's other track IDs
    others = t[~own].join(me[["cx", "cy", "height"]], on="frame", suffixes=("", "_me"), how="inner")
    if others.empty:
        return {}
    step = float(np.median(np.diff(np.sort(t.t.unique())))) if t.t.nunique() > 1 else 0.1
    near = others[np.hypot(others.cx - others.cx_me, others.cy - others.cy_me) <= GROUP_DISTANCE * others.height_me]
    secs = near.assign(person=near.track_id.map(persons)).groupby("person").frame.nunique() * step
    chosen = secs[secs >= GROUP_MIN_SEC].sort_values(ascending=False).index[:MAX_GROUP]
    return {
        label: sorted(near[near.track_id.map(persons) == p].track_id.unique().tolist())
        for label, p in zip("ABC", chosen, strict=False)  # MAX_GROUP <= 3
    }


def write_boxes(c: Clip, table: pd.DataFrame, video: Path, path: Path) -> None:
    """The .boxes.json judge/images.py reads: the clip person's box per tracked frame, plus the group's boxes."""
    t = table[(table.t >= c.start_sec) & (table.t <= c.end_sec)]
    me = t[t.track_id.isin(c.track_ids)].sort_values("frame").drop_duplicates("frame")
    members = {tid: label for label, tids in c.group.items() for tid in tids}
    others = t[t.track_id.isin(members)].groupby("frame")
    frames = []
    for r in me.itertuples():
        group: list[dict] = []
        if r.frame in others.groups:
            for g in others.get_group(r.frame).drop_duplicates("track_id").itertuples():
                if members[g.track_id] not in {x["label"] for x in group}:
                    group.append(
                        {
                            "label": members[g.track_id],
                            "track_id": int(g.track_id),
                            "box_xyxy": [g.box_x1, g.box_y1, g.box_x2, g.box_y2],
                        }
                    )
        frames.append(
            {
                "source_frame": int(r.frame),
                "t_sec": float(r.t),
                "track_id": int(r.track_id),
                "box_xyxy": [r.box_x1, r.box_y1, r.box_x2, r.box_y2],
                "group": group,
            }
        )
    path.write_text(json.dumps({"source_video": video.name, "frames": frames}))


def build_images(c: Clip, table: pd.DataFrame, video: Path, out_dir: Path, blur=None) -> dict:
    """Boxes file and images for one clip, or `too_small` when the person is too small to judge."""
    out_dir.mkdir(parents=True, exist_ok=True)
    boxes = out_dir / f"{c.id}.boxes.json"
    write_boxes(c, table, video, boxes)
    anchor = images.closeup_anchor(c.trigger_sec, c.move_secs)
    kind = images.closeup_kind(c.kind, c.trigger_sec, c.move_secs)
    frames = json.loads(boxes.read_text())["frames"]
    _, closeups, _ = images.pick_frames(frames, anchor, c.move_secs)
    height = float(np.median([f["box_xyxy"][3] - f["box_xyxy"][1] for f in closeups]))
    if height < MIN_PERSON_PX:
        return {"status": "too_small", "person_height_px": round(height), "kind": kind}
    inputs = images.write_images(
        boxes.with_suffix("").with_suffix(".mp4"),
        video.parent,
        anchor,
        out_dir / "images",
        kind,
        blur=blur,
        numbered=True,
        move_secs=c.move_secs,
    )
    return {"status": "ready", "person_height_px": round(height), "kind": kind, **inputs}


def contact_sheet(paths: list[str], out: Path, cols: int = 6, tile: int = 384) -> None:
    tiles = []
    for p in paths:
        img = cv2.imread(p)
        if img is None:
            raise FileNotFoundError(f"cannot read image {p}")
        img = cv2.resize(img, (tile, round(img.shape[0] * tile / img.shape[1])))
        tiles.append(cv2.copyMakeBorder(img, 0, tile - img.shape[0], 0, 0, cv2.BORDER_CONSTANT))
    tiles += [np.zeros((tile, tile, 3), np.uint8)] * (-len(tiles) % cols)
    cv2.imwrite(
        str(out),
        np.vstack([np.hstack(tiles[k : k + cols]) for k in range(0, len(tiles), cols)]),
        [cv2.IMWRITE_JPEG_QUALITY, 85],
    )
