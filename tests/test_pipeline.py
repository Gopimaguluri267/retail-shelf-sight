"""Frames to clips: image building (and that blurring covers every image), zones, tracking tables,
track joining, the arm-reach trigger and groups. All on synthetic data."""

import json

import cv2
import numpy as np
import pandas as pd
import pytest

from conftest import write_video
from retail_shelf_sight.judge import images
from retail_shelf_sight.pipeline import arm_reach, clips, tracking, zones
from retail_shelf_sight.pipeline.incidents import Move

# --- images ---


def boxes_file(tmp_path, video, n_frames=40, fps=10):
    frames = [
        {"source_frame": k, "t_sec": k / fps, "track_id": 1, "box_xyxy": [250, 60, 390, 340], "group": []}
        for k in range(n_frames)
    ]
    clip = tmp_path / "clip.mp4"
    clip.with_suffix(".boxes.json").write_text(json.dumps({"source_video": video.name, "frames": frames}))
    return clip, frames


def test_close_ups_follow_the_last_hand_move():
    assert images.closeup_anchor(2.0, []) == 2.0
    assert images.closeup_anchor(2.0, [3.0, 12.0]) == 12.0 - images.SEQUENCE_LEAD_SEC
    assert images.closeup_kind("reach", 2.0, [12.0]) == "sequence"
    assert images.closeup_kind("reach", 2.0, []) == "reach"


def test_frame_picking_stays_inside_the_clip_and_densifies_at_moves():
    frames = [{"t_sec": k / 10} for k in range(200)]
    (start, end), close, context = images.pick_frames(frames, 5.0)
    assert start == pytest.approx(5.0 - images.WINDOW_BEFORE_SEC) and end - start == pytest.approx(images.WINDOW_SEC)
    assert len(context) == images.CONTEXT_FRAMES
    assert all(start - 0.05 <= f["t_sec"] <= end + 0.05 for f in close)
    _, dense, _ = images.pick_frames(frames, 5.0, move_secs=[8.0])
    near = [f for f in dense if abs(f["t_sec"] - 8.0) <= images.DENSE_SEC]
    assert len(near) > images.SAMPLE_FPS * 2 * images.DENSE_SEC and len(dense) <= images.MAX_CLOSEUPS


def test_every_image_is_blurred_before_it_is_written(tmp_path):
    """Privacy: with blur on, nothing of the original frame may reach any image. The stand-in blur
    turns frames flat grey, so only the drawn boxes and labels may differ from grey."""
    video = write_video(tmp_path / "src.mp4")
    clip, _ = boxes_file(tmp_path, video)
    calls = []

    def blur(frame):
        calls.append(frame.shape)
        return np.full_like(frame, 128)

    out = images.write_images(clip, tmp_path, 1.0, tmp_path / "imgs", blur=blur, numbered=True)
    assert len(out["images"]) == out["n_context"] + out["n_closeups"] > 0
    assert len(calls) >= len(out["images"])
    for path in out["images"]:
        img = cv2.imread(path).astype(int)
        off_grey = (np.abs(img - 128).max(axis=2) > 40).mean()
        assert off_grey < 0.12, f"{path}: {off_grey:.0%} of pixels are not grey"


def test_without_blur_the_frame_shows(tmp_path):
    """The same check fails when nothing is blurred, so the test above can catch a regression."""
    video = write_video(tmp_path / "src.mp4")
    clip, _ = boxes_file(tmp_path, video)
    out = images.write_images(clip, tmp_path, 1.0, tmp_path / "imgs")
    img = cv2.imread(out["images"][0]).astype(int)
    assert (np.abs(img - 128).max(axis=2) > 40).mean() > 0.5


def test_contact_sheet_names_an_unreadable_image(tmp_path):
    with pytest.raises(FileNotFoundError, match=r"missing\.jpg"):
        clips.contact_sheet([str(tmp_path / "missing.jpg")], tmp_path / "sheet.jpg")


# --- zones ---


def test_zone_files(tmp_path):
    (tmp_path / "cam.yaml").write_text("zones:\n  shelf_01: [[0, 0], [10, 0], [10, 10]]\n")
    assert zones.load_camera_zones(tmp_path, "cam") == {"shelf_01": [(0, 0), (10, 0), (10, 10)]}
    assert zones.load_camera_zones(tmp_path, "other") is None
    (tmp_path / "bad.yaml").write_text("zones:\n  shelf_01: [[0, 0], [10, 0]]\n")
    with pytest.raises(ValueError, match="shelf_01"):
        zones.load_zone_file(tmp_path / "bad.yaml")


def test_example_zone_file_loads():
    assert zones.load_camera_zones(__import__("pathlib").Path("configs/cameras"), "example")


def test_zones_scale_to_the_stream():
    z = zones.scale_zones({"a": [(100, 50), (200, 50), (200, 100)]}, (1000, 500), 2000, 1000)
    assert z == {"a": [(200, 100), (400, 100), (400, 200)]}


# --- tracking table and track joining ---


def keypoints(conf=0.9):
    xy = [[100 + k, 50 + 10 * k] for k in range(17)]
    return xy, [conf] * 17


def test_table_row_keeps_only_trusted_keypoints():
    xy, conf = keypoints()
    conf[tracking.LEFT_WRIST] = 0.1
    row = tracking.table_row(20, 10.0, 7, [10, 20, 110, 220], xy, conf)
    assert row["t"] == 2.0 and row["height"] == 200 and row["foot_y"] == 220
    assert np.isnan(row["left_x"]) and row["right_x"] == xy[tracking.RIGHT_WRIST][0]
    assert not np.isnan(row["hip_x"])


def track_rows(track_id, t0, t1, x, y, fps=10):
    return [
        {"track_id": track_id, "t": t / fps, "foot_x": x, "foot_y": y, "height": 100.0}
        for t in range(int(t0 * fps), int(t1 * fps))
    ]


def test_id_switch_close_by_is_joined():
    table = pd.DataFrame(track_rows(1, 0, 5, 300, 400) + track_rows(2, 6, 9, 320, 400))
    p = tracking.person_ids(table)
    assert p[1] == p[2]


@pytest.mark.parametrize(
    "rows",
    [
        track_rows(1, 0, 5, 300, 400) + track_rows(2, 4, 9, 320, 400),  # on screen together
        track_rows(1, 0, 5, 300, 400) + track_rows(2, 6, 9, 900, 400),  # far away
        track_rows(1, 0, 5, 300, 400) + track_rows(2, 20, 25, 300, 400),  # much later
    ],
)
def test_different_people_are_not_joined(rows):
    p = tracking.person_ids(pd.DataFrame(rows))
    assert p[1] != p[2]


# --- arm-reach trigger ---


def test_sequence_pairs_the_latest_kept_reach():
    persons = {1: 1}
    early = arm_reach.ArmReach(1, "left", 0.0, 2.0, 0.0, 0.0)
    late = arm_reach.ArmReach(1, "left", 10.0, 12.0, 0.0, 0.0)
    move = Move(1, "left", "hand_to_waist", 14.0)
    (seq,) = arm_reach.pair_sequences([early, late], [move], persons)
    assert seq.reach is late


def test_arm_held_out_for_long_does_not_crash():
    """An arm held out for longer than SEQUENCE_SEC (restocking) used to crash clip building."""
    persons = {1: 1}
    reach = arm_reach.ArmReach(1, "right", 0.0, 100.0, 0.0, 0.0)
    move = Move(1, "right", "hand_to_waist", 100.0 + arm_reach.SEQUENCE_SEC / 2)
    seqs = arm_reach.pair_sequences([reach], [move], persons)
    (clip,) = arm_reach.build_sequence_clips(seqs, [reach], persons, video_end_sec=300.0)
    assert clip.start_sec <= move.t_sec <= clip.end_sec


# --- groups ---


def group_table():
    rows = []
    for f in range(60):
        t = f / 10
        for tid, x in (
            (1, 300),
            (2, 340),
            (3, 360),
        ):  # 1 = the clip's person, 2 = their other track ID, 3 = someone else
            rows.append(
                {
                    "frame": f,
                    "t": t,
                    "track_id": tid,
                    "box_x1": x,
                    "box_y1": 100,
                    "box_x2": x + 60,
                    "box_y2": 300,
                    "height": 200,
                }
            )
    return pd.DataFrame(rows)


def test_group_is_other_people_never_the_person_themselves():
    c = clips.Clip("reach", 1, [1], 0.0, 6.0, 1.0, "test")
    assert clips._group(c, group_table(), {1: 1, 2: 1, 3: 3}) == {"A": [3]}
