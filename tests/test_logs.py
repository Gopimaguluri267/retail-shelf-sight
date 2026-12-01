"""Tracing failures: log files, uncaught errors, hidden logins, and why a judged clip failed."""

import logging
import re
import sqlite3
import sys
import threading
from collections import deque

import pytest
from fastapi.testclient import TestClient

from conftest import PASSWORD, frames_for, grey, shopper_rows
from retail_shelf_sight import logs
from retail_shelf_sight.service import config
from retail_shelf_sight.service.db import Database
from retail_shelf_sight.service.live_camera import LiveCamera
from retail_shelf_sight.service.review import create_app


@pytest.fixture
def fresh_logging():
    """logs.setup changes process-wide logging; put it back afterwards."""
    root = logging.getLogger()
    saved = (list(root.handlers), root.level, sys.excepthook, threading.excepthook)
    yield
    for h in list(root.handlers):
        h.close()
        root.removeHandler(h)
    for h in saved[0]:
        root.addHandler(h)
    root.setLevel(saved[1])
    sys.excepthook, threading.excepthook = saved[2], saved[3]


def test_each_process_logs_to_its_own_file_in_utc(tmp_path, fresh_logging):
    path = logs.setup("camera-aisle_1", tmp_path / "logs")
    logging.getLogger("retail_shelf_sight.test").warning("stream ended")
    line = path.read_text().strip().splitlines()[-1]
    assert path == tmp_path / "logs" / "camera-aisle_1.log"
    assert re.match(
        r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z WARNING \[camera-aisle_1\] retail_shelf_sight\.test: stream ended$",
        line,
    )


def test_an_error_nobody_caught_in_a_thread_is_logged_with_its_traceback(tmp_path, fresh_logging):
    path = logs.setup("camera-x", tmp_path / "logs")

    def reader():
        raise OSError("camera disconnected badly")

    t = threading.Thread(target=reader, name="reader")
    t.start()
    t.join()
    text = path.read_text()
    assert "uncaught error in thread reader" in text and "Traceback" in text and "camera disconnected badly" in text


def test_logins_are_hidden():
    assert logs.redact("cannot open rtsp://admin:s3cret@10.0.0.5:554/cam") == "cannot open rtsp://***@10.0.0.5:554/cam"
    assert logs.redact("/videos/test.mp4") == "/videos/test.mp4"
    assert "s3cret" not in logs.redact("[rtsp @ 0x1] rtsp://u:s3cret@h/1: 401 Unauthorized; retry rtsp://u:s3cret@h/2")


class BrokenChat:
    def __call__(self, messages, schema, seed=42):
        raise RuntimeError("OpenRouter HTTP 502: provider unavailable")


def test_a_failed_judge_is_logged_with_its_traceback_and_its_reason_stored(make_config, caplog, monkeypatch):
    make_config(judge={"enabled": True, "dry_run": False, "daily_budget_usd": 1.0, "concurrency": 1}, audit={})
    monkeypatch.setenv("REVIEW_PASSWORD", PASSWORD)
    cfg = config.load(expand_secrets=False)
    cam = LiveCamera(cfg, cfg.camera("cam1"), model=object(), blur_model=object(), faces=object(), chat=BrokenChat())
    rows = shopper_rows()
    cam.rows, cam.frames = deque(rows), frames_for(rows)
    with caplog.at_level(logging.INFO):
        cam.check(20.0, zones=None)
        c, table, found_at, frames = cam.clip_q.get_nowait()
        cam.handle(c, table, grey, found_at, frames)
        cam.judge_pool.shutdown(wait=True)
    failure = [r for r in caplog.records if "judge failed on clip" in r.getMessage()]
    assert failure and failure[0].exc_info is not None  # the traceback is in the log
    assert any("stored in" in r.getMessage() for r in caplog.records)  # the clip's folder is named in the log
    (row,) = cam.db.queue(("judge_failed",), unlabelled_only=False)
    assert row["error"] == "RuntimeError: OpenRouter HTTP 502: provider unavailable"
    page = TestClient(create_app(cfg)).get(f"/clip/{row['id']}", auth=("staff", PASSWORD)).text
    assert "The judge failed on this clip" in page and "provider unavailable" in page


def test_an_older_database_gains_the_error_column(tmp_path):
    path = tmp_path / "old.sqlite"
    with sqlite3.connect(path) as c:
        c.execute(
            "CREATE TABLE clips (id INTEGER PRIMARY KEY, camera TEXT NOT NULL, kind TEXT NOT NULL, start_utc TEXT NOT NULL, "
            "end_utc TEXT NOT NULL, dir TEXT NOT NULL, route TEXT NOT NULL, score REAL, created_utc TEXT NOT NULL)"
        )
    Database(path)
    with sqlite3.connect(path) as c:
        assert "error" in {r[1] for r in c.execute("PRAGMA table_info(clips)")}
