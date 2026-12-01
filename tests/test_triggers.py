"""The two triggers and clip boundaries on a synthetic shopper (conftest.shopper_rows): reach out to a
shelf, then bring the hand to the waist."""

import pandas as pd
import pytest

from conftest import MOVE_AT, REACH, SHELF, shopper_rows
from retail_shelf_sight.pipeline import arm_reach, clips, incidents


def table(**kw) -> pd.DataFrame:
    return pd.DataFrame(shopper_rows(**kw))


def test_reach_into_the_shelf_is_found_and_kept():
    (r,) = incidents.find_reaches(table(), SHELF)
    assert r.wrist == "right" and r.start_sec == pytest.approx(REACH[0]) and r.kept


def test_hand_brought_to_the_waist_is_a_move():
    t = table()
    reaches = incidents.find_reaches(t, SHELF)
    (m,) = incidents.concealment_moves(t, reaches, {1: 1})
    assert m.kind == "hand_to_waist" and m.t_sec == pytest.approx(MOVE_AT, abs=0.3)


def test_shelf_zones_give_a_reach_clip_holding_the_move():
    (c,), _, dropped = clips.find_clips(table(), 20.0, SHELF)
    assert c.kind == "reach" and c.trigger_sec == pytest.approx(REACH[0])
    assert c.start_sec <= REACH[0] and c.end_sec >= MOVE_AT + clips.END_AFTER_MOVE_SEC - 0.5
    assert c.move_secs == [pytest.approx(MOVE_AT, abs=0.3)] and not dropped


def test_without_zones_the_arm_reach_gives_a_sequence_clip():
    (r,) = arm_reach.find_arm_reaches(table())
    assert r.kept
    (c,), _, _ = clips.find_clips(table(), 20.0, None)
    assert c.kind == "sequence" and c.end_sec == pytest.approx(MOVE_AT + clips.END_AFTER_MOVE_SEC, abs=0.3)


@pytest.mark.parametrize("zones", [SHELF, None])
def test_standing_still_makes_no_clip(zones):
    assert clips.find_clips(table(reach=False), 20.0, zones)[0] == []


def test_walking_past_the_shelf_is_not_a_reach():
    """Feet moving 100 px/s = 0.33 body heights per second, above MAX_BODY_SPEED (0.25)."""
    (r,) = incidents.find_reaches(table(walk_px_per_s=100), SHELF)
    assert not r.kept and r.body_speed > incidents.MAX_BODY_SPEED
    assert clips.find_clips(table(walk_px_per_s=100), 20.0, SHELF)[0] == []


def test_second_reach_within_the_cooldown_is_logged_as_dropped():
    first = shopper_rows(seconds=20.0)
    again = shopper_rows(seconds=20.0)
    for row in again:  # the same person reaching again 20 s later, inside the 60 s cooldown
        row["t"] += 20.0
        row["frame"] += 200
    found, _, dropped = clips.find_clips(pd.DataFrame(first + again), 40.0, SHELF)
    assert [c.kind for c in found].count("reach") == 1
    assert any(d["what"] == "reach" and d["why"] == "reach cooldown" for d in dropped)


def test_clips_never_outlast_the_cap():
    for c in clips.find_clips(table(seconds=60.0), 60.0, SHELF)[0]:
        assert c.end_sec - c.start_sec <= clips.CLIP_CAP_SEC
