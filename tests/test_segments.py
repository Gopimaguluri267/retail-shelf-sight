"""Segments mode (the fallback) end to end, without models: a recorded video is fed in as a finished
segment, processed, judged by a fake model, routed, alerted, and the segment is cleaned up."""

import cv2
import numpy as np
import pandas as pd

from conftest import FRAME_SIZE, FakeChat, answer, shopper_rows
from retail_shelf_sight import cli
from retail_shelf_sight.service import config, segment_recorder, segment_worker


def recording(path, rows):
    w, h = FRAME_SIZE
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (w, h))
    for r in rows:
        img = np.full((h, w, 3), 90, np.uint8)
        cv2.rectangle(
            img, (int(r["box_x1"]), int(r["box_y1"])), (int(r["box_x2"]), int(r["box_y2"])), (40, 160, 220), -1
        )
        out.write(img)
    out.release()
    return path


def test_a_fed_segment_is_processed_judged_and_cleaned_up(make_config, tmp_path, monkeypatch):
    make_config(
        mode="segments",
        judge={"enabled": True, "dry_run": False, "daily_budget_usd": 1.0, "concurrency": 1},
        audit={"windows_per_camera_per_day": 0},
    )
    rows = shopper_rows(seconds=20.0)
    cli.main(["feed", str(recording(tmp_path / "rec.mp4", rows)), "cam1", "--at", "2026-01-31T10:00:00Z"])
    cfg = config.load(expand_secrets=False)
    ((cam, path),) = segment_worker.closed_segments(cfg)
    assert path.name == "cam1__20260131T100000Z.mkv"

    monkeypatch.setattr(segment_worker, "track_video", lambda video, model: (pd.DataFrame(rows), 10.0, 20.0))
    monkeypatch.setattr(segment_worker.face_blur, "CachedBlur", lambda *a, **k: lambda f: np.full_like(f, 128))
    chat = FakeChat([answer("concealment")])
    worker = segment_worker.Worker(cfg, model=object(), faces=object(), chat=chat)
    assert worker.process(cam, path) is True
    assert worker.process(cam, path) is False  # claimed once only

    (clip,) = worker.db.queue(("alert",), unlabelled_only=False)
    assert clip["kind"] == "sequence" and clip["start_utc"].startswith("2026-01-31T10:00:")
    assert len(chat.calls) == 3 and not path.exists()  # segment deleted once processed
    clip_dir = cfg.data_dir / clip["dir"]
    assert (clip_dir / "clip.mp4").exists() and (clip_dir / "sent_sheet.jpg").exists()
    with worker.db.conn() as db:
        assert db.execute("SELECT status FROM segments").fetchone()[0] == "done"
        assert db.execute("SELECT status FROM alerts").fetchone()[0] == "sent"


def test_recorder_copies_the_stream_into_utc_named_segments(tmp_path):
    rtsp = segment_recorder.ffmpeg_cmd("rtsp://cam/stream", tmp_path, "cam1", 300, "tcp")
    assert rtsp[rtsp.index("-rtsp_transport") + 1] == "tcp" and "-c" in rtsp and rtsp[rtsp.index("-c") + 1] == "copy"
    assert rtsp[-1].endswith("cam1__%Y%m%dT%H%M%SZ.mkv") and rtsp[rtsp.index("-segment_time") + 1] == "300"
    assert "-re" in segment_recorder.ffmpeg_cmd(
        "/videos/test.mp4", tmp_path, "cam1", 300, "tcp"
    )  # files replay in real time
