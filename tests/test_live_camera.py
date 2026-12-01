"""Live mode end to end, without models or cameras: a synthetic shopper's keypoint rows and frames go
through clip finding, the clip video, images, blur, a fake judge, routing, storage and alerts."""

import json
from collections import deque

import pytest

from conftest import MOVE_AT, FakeChat, answer, frames_for, grey, shopper_rows
from retail_shelf_sight.service import config
from retail_shelf_sight.service.live_camera import LiveCamera


@pytest.fixture
def camera(make_config):
    """A LiveCamera with stand-in models, primed with 20 s of a shopper reaching out and then
    bringing a hand to the waist (no shelf zones: the arm-reach trigger)."""

    def make(chat=None, **judge):
        make_config(
            judge={"enabled": True, "dry_run": False, "daily_budget_usd": 1.0, "concurrency": 1} | judge,
            audit={"windows_per_camera_per_day": 0},
        )
        cfg = config.load(expand_secrets=False)
        cam = LiveCamera(cfg, cfg.camera("cam1"), model=object(), blur_model=object(), faces=object(), chat=chat)
        rows = shopper_rows(seconds=20.0)
        cam.rows, cam.frames = deque(rows), frames_for(rows)
        grey.calls = 0
        return cam

    return make


def handle_next(cam):
    c, table, found_at, frames = cam.clip_q.get_nowait()
    cam.handle(c, table, grey, found_at, frames)
    cam.judge_pool.shutdown(wait=True)
    (row,) = cam.db.queue(
        ("alert", "review_queue", "drop", "over_budget", "dry_run", "judge_failed", "not_judged"), unlabelled_only=False
    )
    return c, row


def test_a_complete_clip_is_judged_routed_stored_and_alerted(camera):
    chat = FakeChat([answer("concealment")])
    cam = camera(chat=chat)
    cam.check(20.0, zones=None)
    assert cam.clip_q.qsize() == 1
    c, row = handle_next(cam)
    assert c.kind == "sequence"
    assert row["route"] == "alert" and row["score"] == 1.0
    assert len(chat.calls) == 3 and grey.calls > 0  # every image sent was built from blurred frames
    clip_dir = cam.cfg.data_dir / row["dir"]
    assert {p.name for p in clip_dir.iterdir()} >= {"clip.mp4", "sheet.jpg", "sent_sheet.jpg"}
    assert not (clip_dir / "work.mp4").exists() and not (clip_dir / "sent" / "images").exists()
    assert json.loads(row["move_secs"]) == [pytest.approx(MOVE_AT - c.start_sec, abs=0.3)]  # seconds into the clip
    with cam.db.conn() as db:
        assert [r["status"] for r in db.execute("SELECT status FROM alerts")] == ["sent"]
        assert db.execute("SELECT COUNT(*) FROM answers").fetchone()[0] == 1


def test_a_clip_is_handled_once(camera):
    cam = camera(chat=FakeChat([answer()]))
    cam.check(20.0, zones=None)
    cam.check(23.0, zones=None)
    assert cam.clip_q.qsize() == 1


def test_over_budget_clips_are_not_sent(camera):
    chat = FakeChat([answer("concealment")])
    cam = camera(chat=chat, daily_budget_usd=0.0)
    cam.check(20.0, zones=None)
    _, row = handle_next(cam)
    assert row["route"] == "over_budget" and chat.calls == [] and grey.calls == 0


def test_dry_run_prepares_everything_but_sends_nothing(camera):
    cam = camera(dry_run=True)
    assert cam.chat is None
    cam.check(20.0, zones=None)
    _, row = handle_next(cam)
    assert row["route"] == "dry_run" and grey.calls > 0
    assert (cam.cfg.data_dir / row["dir"] / "sent_sheet.jpg").exists()


def test_clip_still_in_progress_waits(camera):
    cam = camera(chat=FakeChat([answer()]))
    cam.check(MOVE_AT + 2.0, zones=None)  # the clip runs to 5 s after the hand move
    assert cam.clip_q.qsize() == 0
