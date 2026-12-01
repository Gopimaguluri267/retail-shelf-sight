"""The app around the pipeline: config, database, review app, alerts, retention."""

import os
import time
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from fastapi.testclient import TestClient

from conftest import PASSWORD
from retail_shelf_sight.service import alerts, config, retention
from retail_shelf_sight.service.db import Database
from retail_shelf_sight.service.review import create_app

# --- config ---


def test_example_config_loads(monkeypatch):
    for var in ("NVR_USER", "NVR_PASSWORD", "NVR_HOST"):
        monkeypatch.setenv(var, "x")
    cfg = config.load("configs/config.example.yaml")
    assert cfg.mode == "live" and cfg.cameras[0].rtsp.startswith("rtsp://x:x@x")
    assert cfg.review["host"] == "127.0.0.1"


def test_secrets_come_from_the_environment(make_config, monkeypatch):
    make_config()
    monkeypatch.delenv("CAM_USER", raising=False)
    with pytest.raises(KeyError, match="CAM_USER"):
        config.load()
    assert config.load(expand_secrets=False).cameras[0].rtsp.startswith("rtsp://${CAM_USER}")
    monkeypatch.setenv("CAM_USER", "staff")
    assert config.load().cameras[0].rtsp == "rtsp://staff@example.invalid/stream"


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"unknown": {}}, "unknown config sections"),
        ({"mode": "batch"}, "mode must be"),
        ({"cameras": [{"name": "a b"}]}, "letters, digits"),
        ({"cameras": [{"name": "a"}, {"name": "a"}]}, "unique"),
        ({"cameras": [{"name": "a", "zones": "a"}]}, "zones_size"),
        ({"judge": {"daily_budget_usd": -1}}, "negative"),
    ],
)
def test_config_mistakes_stop_start_up(make_config, overrides, message):
    make_config(**overrides)
    with pytest.raises(ValueError, match=message):
        config.load(expand_secrets=False)


def test_environment_overrides(make_config, monkeypatch, tmp_path):
    make_config()
    monkeypatch.setenv("RSS_DATA_DIR", str(tmp_path / "elsewhere"))
    monkeypatch.setenv("RSS_REVIEW_HOST", "0.0.0.0")
    cfg = config.load(expand_secrets=False)
    assert cfg.data_dir == tmp_path / "elsewhere" and cfg.review["host"] == "0.0.0.0"


def test_unknown_camera_names_the_cameras(make_config):
    make_config()
    with pytest.raises(KeyError, match="cam1"):
        config.load(expand_secrets=False).camera("nope")


def test_camera_zones_are_scaled_and_a_missing_file_is_an_error(make_config, tmp_path):
    make_config(
        cameras=[
            {"name": "c", "zones": "c", "zones_size": [100, 50]},
            {"name": "d", "zones": "d", "zones_size": [10, 10]},
        ]
    )
    (tmp_path / "zones").mkdir()
    (tmp_path / "zones" / "c.yaml").write_text("zones:\n  s: [[10, 10], [20, 10], [20, 20]]\n")
    cfg = config.load(expand_secrets=False)
    assert cfg.camera_zones(cfg.camera("c"), 200, 100) == {"s": [(20, 20), (40, 20), (40, 40)]}
    with pytest.raises(FileNotFoundError):
        cfg.camera_zones(cfg.camera("d"), 200, 100)


def test_missing_config_says_how_to_make_one(monkeypatch, tmp_path):
    monkeypatch.setenv("RSS_CONFIG", str(tmp_path / "none.yaml"))
    with pytest.raises(FileNotFoundError, match=r"config\.example\.yaml"):
        config.load()


# --- database ---


def add(db, route="review_queue", score=0.5, camera="cam1", reason="hand reached into the shelf area", **kw):
    return db.add_clip(
        camera=camera,
        kind="reach",
        start_utc="2026-01-31T10:00:00+00:00",
        end_utc="2026-01-31T10:00:20+00:00",
        reason=reason,
        track_ids=[1],
        group_json={},
        move_secs=[2.5],
        dir=kw.pop("dir", "clips/x"),
        route=route,
        score=score,
        **kw,
    )


def set_created(db, clip_id, when):
    with db.conn() as c:
        c.execute("UPDATE clips SET created_utc = ? WHERE id = ?", (when, clip_id))


def test_queue_shows_alerts_first_and_hides_labelled(tmp_path):
    s = Database(tmp_path / "app.sqlite")
    low, alert, high, done = add(s, score=0.4), add(s, route="alert", score=0.7), add(s, score=0.6), add(s, score=0.9)
    s.add_label(done, "normal", reviewer="staff")
    assert [r["id"] for r in s.queue(("alert", "review_queue"))] == [alert, high, low]


def test_summary_counts_one_day_only(tmp_path):
    s = Database(tmp_path / "app.sqlite")
    a, b = add(s), add(s)
    set_created(s, a, "2026-01-30T12:00:00+00:00")
    set_created(s, b, "2026-01-31T12:00:00+00:00")
    assert s.summary("2026-01-30")["routes"] == {"review_queue": 1}
    assert s.summary("2026-01-31")["routes"] == {"review_queue": 1}


def test_spend_and_alert_counts(tmp_path):
    s = Database(tmp_path / "app.sqlite")
    c = add(s)
    s.add_answers(
        c, {"answers": [], "consistent": [], "cost": 0.011, "usage": [{"provider": "together"}], "seconds": 30}
    )
    s.add_alert(c, "log", "sent")
    s.add_alert(c, "log", "suppressed_cap")
    assert s.spent_today() == pytest.approx(0.011) and s.alerts_today() == 1


# --- review app ---


@pytest.fixture
def app(make_config, monkeypatch):
    make_config()
    monkeypatch.setenv("REVIEW_PASSWORD", PASSWORD)
    cfg = config.load(expand_secrets=False)
    return cfg, TestClient(create_app(cfg)), Database(cfg.db_path)


@pytest.mark.parametrize("password", [None, "short"])
def test_review_app_will_not_start_without_a_real_password(make_config, monkeypatch, password):
    make_config()
    if password:
        monkeypatch.setenv("REVIEW_PASSWORD", password)
    else:
        monkeypatch.delenv("REVIEW_PASSWORD", raising=False)
    with pytest.raises(RuntimeError, match="REVIEW_PASSWORD"):
        create_app(config.load(expand_secrets=False))


def test_every_page_needs_the_password(app):
    _, client, _ = app
    for path in ("/", "/labelled", "/summary", "/clip/1", "/files/clips/x/clip.mp4"):
        assert client.get(path).status_code == 401
        assert client.get(path, auth=("staff", "wrong-password-1")).status_code == 401
    assert client.get("/", auth=("staff", PASSWORD)).status_code == 200


def test_label_a_clip_and_move_to_the_next(app):
    _, client, db = app
    first, second = add(db, route="alert", score=0.9), add(db, score=0.5)
    r = client.post(
        f"/clip/{first}/label",
        data={"verdict": "normal", "note": "picked up a tester"},
        auth=("staff", PASSWORD),
        follow_redirects=False,
    )
    assert r.status_code == 303 and r.headers["location"] == f"/clip/{second}"
    labels = db.clip(first)[2]
    assert [(lab["verdict"], lab["reviewer"], lab["note"]) for lab in labels] == [
        ("normal", "staff", "picked up a tester")
    ]
    bad = client.post(f"/clip/{first}/label", data={"verdict": "guilty"}, auth=("staff", PASSWORD))
    assert bad.status_code == 400


def test_pages_escape_what_they_show(app):
    _, client, db = app
    c = add(db, reason="<script>alert(1)</script>")
    db.add_label(c, "possible", note="<b>bold</b>", reviewer="<i>me</i>")
    page = client.get(f"/clip/{c}", auth=("staff", PASSWORD)).text
    assert "<script>alert(1)" not in page and "&lt;script&gt;" in page
    assert "<b>bold</b>" not in page and "<i>me</i>" not in page


def test_only_clip_files_are_served(app):
    cfg, client, _ = app
    clip_dir = cfg.clips_dir / "cam1"
    clip_dir.mkdir(parents=True)
    (clip_dir / "clip.mp4").write_bytes(b"video")
    (cfg.data_dir / "clips_old").mkdir()
    (cfg.data_dir / "clips_old" / "x.mp4").write_bytes(b"other")
    auth = ("staff", PASSWORD)
    assert client.get("/files/clips/cam1/clip.mp4", auth=auth).content == b"video"
    for path in (
        "/files/app.sqlite",
        "/files/clips/../app.sqlite",
        "/files/clips_old/x.mp4",
        "/files/clips/cam1/none.mp4",
    ):
        assert client.get(path, auth=auth).status_code == 404, path


def test_summary_checks_the_day(app):
    _, client, _ = app
    auth = ("staff", PASSWORD)
    assert client.get("/summary", auth=auth).status_code == 200
    assert client.get("/summary?day=2026-01-31", auth=auth).status_code == 200
    assert client.get("/summary?day=<script>", auth=auth).status_code == 400


def test_unknown_clip_is_404(app):
    assert app[1].get("/clip/999", auth=("staff", PASSWORD)).status_code == 404


# --- alerts ---


def test_alerts_are_capped_per_day(tmp_path):
    s = Database(tmp_path / "app.sqlite")
    cfg = {"channel": "log", "max_per_day": 2}
    got = [alerts.send(s, cfg, add(s), "cam1", "2026-01-31T10:00:00+00:00") for _ in range(3)]
    assert got == ["sent", "sent", "suppressed_cap"]
    assert alerts.send(s, {"enabled": False}, add(s), "cam1", "2026-01-31T10:00:00+00:00") == "disabled"


def test_alert_text_only_asks_to_offer_help():
    text = alerts.message("cam1", "2026-01-31T10:05:00+00:00", 7, "https://review.example/")
    assert "offer help" in text and text.endswith("https://review.example/clip/7")
    assert not any(word in text.lower() for word in ("theft", "steal", "shoplift", "suspect"))


def test_ntfy_sends_text_only_and_failures_do_not_raise(tmp_path, monkeypatch):
    s = Database(tmp_path / "app.sqlite")
    monkeypatch.setenv("NTFY_TOPIC", "random-topic-abc")
    sent = []

    def post(url, content, headers, timeout):
        sent.append((url, content))
        return httpx.Response(200, request=httpx.Request("POST", url))

    monkeypatch.setattr(alerts.httpx, "post", post)
    cfg = {"channel": "ntfy", "ntfy_server": "https://ntfy.example/"}
    assert alerts.send(s, cfg, add(s), "cam1", "2026-01-31T10:00:00+00:00") == "sent"
    assert sent[0][0] == "https://ntfy.example/random-topic-abc" and isinstance(sent[0][1], bytes)

    def fail(*a, **k):
        raise httpx.ConnectError("offline")

    monkeypatch.setattr(alerts.httpx, "post", fail)
    assert alerts.send(s, cfg, add(s), "cam1", "2026-01-31T10:00:00+00:00") == "failed"


# --- retention ---


def test_old_uninteresting_clips_lose_their_files_but_keep_their_rows(make_config):
    make_config(retention={"uninteresting_hours": 12})
    cfg = config.load(expand_secrets=False)
    s = Database(cfg.db_path)
    old = (datetime.now(UTC) - timedelta(hours=13)).isoformat(timespec="seconds")
    clips = {}
    for name, route in (("dropped", "drop"), ("queued", "review_queue"), ("labelled", "drop"), ("recent", "drop")):
        d = cfg.clips_dir / name
        d.mkdir(parents=True)
        (d / "clip.mp4").write_bytes(b"x")
        clips[name] = add(s, route=route, dir=f"clips/{name}")
        if name != "recent":
            set_created(s, clips[name], old)
    s.add_label(clips["labelled"], "normal")
    assert retention.clean(cfg, s) == 1
    assert not (cfg.clips_dir / "dropped").exists()
    assert all((cfg.clips_dir / n).exists() for n in ("queued", "labelled", "recent"))
    assert s.clip(clips["dropped"])[0] is not None


def test_keep_days_removes_everything_older(make_config):
    make_config(retention={"keep_days": 30})
    cfg = config.load(expand_secrets=False)
    s = Database(cfg.db_path)
    d = cfg.clips_dir / "old"
    d.mkdir(parents=True)
    c = add(s, route="alert", dir="clips/old")
    s.add_label(c, "concealment")
    set_created(s, c, (datetime.now(UTC) - timedelta(days=31)).isoformat(timespec="seconds"))
    assert retention.clean(cfg, s) == 1 and not d.exists()


def test_store_opens_alongside_other_processes(tmp_path):
    """Several camera processes open the same new database at start-up."""
    import threading

    errors = []

    def open_store():
        try:
            Database(tmp_path / "shared.sqlite")
        except Exception as e:
            errors.append(e)

    threads = [threading.Thread(target=open_store) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert os.path.exists(tmp_path / "shared.sqlite") and time.time()


def test_only_the_stylesheet_is_public_and_api_docs_are_off(app):
    _, client, _ = app
    css = client.get("/static/style.css")
    assert css.status_code == 200 and "--bg" in css.text
    for path in ("/docs", "/redoc", "/openapi.json"):
        assert client.get(path, auth=("staff", PASSWORD)).status_code == 404


def test_summary_shows_live_cameras_and_spend(app):
    _, client, db = app
    db.heartbeat("cam1", 20.0, 0.4, 3, 0, 8.5)
    c = add(db, route="alert")
    db.add_answers(
        c, {"answers": [], "consistent": [], "cost": 0.011, "usage": [{"provider": "together"}], "seconds": 30}
    )
    page = client.get("/summary", auth=("staff", PASSWORD)).text
    assert "cam1" in page and "8.5" in page and "$0.01" in page and "alert" in page
