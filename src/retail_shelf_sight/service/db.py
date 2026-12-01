"""The SQLite database: one file in the data folder, shared by the camera processes (or workers) and the
review app (WAL mode, so the app can read while others write). Times are UTC ISO strings."""

import json
import sqlite3
import time
from contextlib import contextmanager
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS segments (
    id INTEGER PRIMARY KEY,
    camera TEXT NOT NULL,
    path TEXT NOT NULL UNIQUE,
    start_utc TEXT NOT NULL,
    status TEXT NOT NULL,              -- processing | done | failed
    seconds REAL, clips INTEGER, error TEXT,
    processed_utc TEXT
);
CREATE TABLE IF NOT EXISTS clips (
    id INTEGER PRIMARY KEY,
    camera TEXT NOT NULL,
    segment_id INTEGER REFERENCES segments(id),
    kind TEXT NOT NULL,                -- reach | watch | sequence | audit
    start_utc TEXT NOT NULL, end_utc TEXT NOT NULL,
    reason TEXT, track_ids TEXT, group_json TEXT,
    move_secs TEXT,                    -- hand moves, seconds from the clip's start
    person_height_px INTEGER,
    dir TEXT NOT NULL,                 -- folder with images/, sheet.jpg, clip.mp4
    route TEXT NOT NULL,               -- alert | review_queue | drop | not_judged | over_budget | too_small | audit | dry_run | judge_failed
    score REAL,
    error TEXT,                        -- why it failed (judge_failed), for tracing
    created_utc TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS answers (
    id INTEGER PRIMARY KEY,
    clip_id INTEGER NOT NULL REFERENCES clips(id),
    answers_json TEXT NOT NULL, consistent_json TEXT,
    cost_usd REAL NOT NULL, provider TEXT, seconds REAL,
    created_utc TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY,
    clip_id INTEGER NOT NULL REFERENCES clips(id),
    channel TEXT NOT NULL, status TEXT NOT NULL,   -- sent | suppressed_cap | failed
    detail TEXT, created_utc TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS labels (
    id INTEGER PRIMARY KEY,
    clip_id INTEGER NOT NULL REFERENCES clips(id),
    verdict TEXT NOT NULL,             -- concealment | possible | normal | cant_tell
    note TEXT, reviewer TEXT,
    created_utc TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS heartbeats (    -- live mode: one row per camera, updated every 30 s
    camera TEXT PRIMARY KEY, utc TEXT NOT NULL, stream_fps REAL, lag_sec REAL,
    frames_dropped INTEGER, clips_waiting INTEGER, median_delay_sec REAL
);
CREATE INDEX IF NOT EXISTS clips_route ON clips(route, created_utc);
CREATE INDEX IF NOT EXISTS labels_clip ON labels(clip_id);
"""

VERDICTS = ("concealment", "possible", "normal", "cant_tell")


def now_utc() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def today_utc() -> str:
    return datetime.now(UTC).date().isoformat()


class Database:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        for attempt in range(20):  # several processes may open a new database at once
            try:
                with self.conn() as c:
                    c.execute("PRAGMA journal_mode=WAL")  # once per file; the app reads while workers write
                    c.executescript(SCHEMA)
                    self._upgrade(c)
                break
            except sqlite3.OperationalError:
                if attempt == 19:
                    raise
                time.sleep(0.5)

    @staticmethod
    def _upgrade(c: sqlite3.Connection) -> None:
        """Columns added after a database was first created."""
        if "error" not in {r[1] for r in c.execute("PRAGMA table_info(clips)")}:
            c.execute("ALTER TABLE clips ADD COLUMN error TEXT")

    @contextmanager
    def conn(self):
        c = sqlite3.connect(self.path, timeout=30)
        c.row_factory = sqlite3.Row
        try:
            yield c
            c.commit()
        finally:
            c.close()

    # segments
    def start_segment(self, camera: str, path: str, start_utc: str) -> int:
        with self.conn() as c:
            return c.execute(
                "INSERT INTO segments (camera, path, start_utc, status) VALUES (?, ?, ?, 'processing')",
                (camera, path, start_utc),
            ).lastrowid

    def finish_segment(
        self, seg_id: int, status: str, seconds: float | None = None, clips: int | None = None, error: str | None = None
    ):
        with self.conn() as c:
            c.execute(
                "UPDATE segments SET status = ?, seconds = ?, clips = ?, error = ?, processed_utc = ? WHERE id = ?",
                (status, seconds, clips, error, now_utc(), seg_id),
            )

    # live cameras
    def heartbeat(self, camera: str, stream_fps, lag_sec, frames_dropped, clips_waiting, median_delay_sec):
        with self.conn() as c:
            c.execute(
                "INSERT OR REPLACE INTO heartbeats VALUES (?, ?, ?, ?, ?, ?, ?)",
                (camera, now_utc(), stream_fps, lag_sec, frames_dropped, clips_waiting, median_delay_sec),
            )

    # clips
    def add_clip(self, **f) -> int:
        f = {**f, "created_utc": now_utc()}
        for k in ("track_ids", "group_json", "move_secs"):
            if k in f and not isinstance(f[k], str):
                f[k] = json.dumps(f[k])
        cols = ", ".join(f)
        with self.conn() as c:
            return c.execute(
                f"INSERT INTO clips ({cols}) VALUES ({', '.join('?' * len(f))})", tuple(f.values())
            ).lastrowid

    def set_route(self, clip_id: int, route: str, score: float | None = None, error: str | None = None):
        with self.conn() as c:
            c.execute("UPDATE clips SET route = ?, score = ?, error = ? WHERE id = ?", (route, score, error, clip_id))

    def add_answers(self, clip_id: int, r: dict):
        with self.conn() as c:
            c.execute(
                "INSERT INTO answers (clip_id, answers_json, consistent_json, cost_usd, provider, seconds, created_utc) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    clip_id,
                    json.dumps(r["answers"]),
                    json.dumps(r["consistent"]),
                    r["cost"],
                    ",".join(sorted({str(u.get("provider")) for u in r["usage"]})),
                    r["seconds"],
                    now_utc(),
                ),
            )

    def spent_today(self) -> float:
        with self.conn() as c:
            return c.execute(
                "SELECT COALESCE(SUM(cost_usd), 0) FROM answers WHERE created_utc >= ?", (today_utc(),)
            ).fetchone()[0]

    # alerts
    def alerts_today(self) -> int:
        with self.conn() as c:
            return c.execute(
                "SELECT COUNT(*) FROM alerts WHERE status = 'sent' AND created_utc >= ?", (today_utc(),)
            ).fetchone()[0]

    def add_alert(self, clip_id: int, channel: str, status: str, detail: str = ""):
        with self.conn() as c:
            c.execute(
                "INSERT INTO alerts (clip_id, channel, status, detail, created_utc) VALUES (?, ?, ?, ?, ?)",
                (clip_id, channel, status, detail, now_utc()),
            )

    # labels
    def add_label(self, clip_id: int, verdict: str, note: str = "", reviewer: str = ""):
        assert verdict in VERDICTS, verdict
        with self.conn() as c:
            c.execute(
                "INSERT INTO labels (clip_id, verdict, note, reviewer, created_utc) VALUES (?, ?, ?, ?, ?)",
                (clip_id, verdict, note, reviewer, now_utc()),
            )

    # reads for the review app
    def queue(self, routes: tuple[str, ...], unlabelled_only: bool = True, limit: int = 200) -> list[sqlite3.Row]:
        q = (
            f"SELECT clips.*, (SELECT verdict FROM labels WHERE clip_id = clips.id ORDER BY id DESC LIMIT 1) AS verdict "
            f"FROM clips WHERE route IN ({', '.join('?' * len(routes))})"
        )
        if unlabelled_only:
            q += " AND NOT EXISTS (SELECT 1 FROM labels WHERE clip_id = clips.id)"
        q += " ORDER BY CASE route WHEN 'alert' THEN 0 WHEN 'review_queue' THEN 1 ELSE 2 END, score DESC, start_utc DESC LIMIT ?"
        with self.conn() as c:
            return c.execute(q, (*routes, limit)).fetchall()

    def clip(self, clip_id: int) -> tuple[sqlite3.Row | None, sqlite3.Row | None, list[sqlite3.Row]]:
        with self.conn() as c:
            clip = c.execute("SELECT * FROM clips WHERE id = ?", (clip_id,)).fetchone()
            ans = c.execute("SELECT * FROM answers WHERE clip_id = ? ORDER BY id DESC LIMIT 1", (clip_id,)).fetchone()
            labels = c.execute("SELECT * FROM labels WHERE clip_id = ? ORDER BY id DESC", (clip_id,)).fetchall()
        return clip, ans, labels

    def summary(self, day: str) -> dict:
        """Counts for one UTC day (YYYY-MM-DD)."""
        d = (day, (date.fromisoformat(day) + timedelta(days=1)).isoformat())
        with self.conn() as c:
            routes = dict(
                c.execute(
                    "SELECT route, COUNT(*) FROM clips WHERE created_utc >= ? AND created_utc < ? GROUP BY route", d
                ).fetchall()
            )
            cams = c.execute(
                "SELECT camera, COUNT(*) AS segments, SUM(status = 'failed') AS failed, MAX(start_utc) AS last_segment, "
                "SUM(clips) AS clips FROM segments WHERE start_utc >= ? AND start_utc < ? GROUP BY camera",
                d,
            ).fetchall()
            labels = dict(
                c.execute(
                    "SELECT verdict, COUNT(*) FROM labels WHERE created_utc >= ? AND created_utc < ? GROUP BY verdict",
                    d,
                ).fetchall()
            )
            alerts = dict(
                c.execute(
                    "SELECT status, COUNT(*) FROM alerts WHERE created_utc >= ? AND created_utc < ? GROUP BY status", d
                ).fetchall()
            )
            spend = c.execute(
                "SELECT COALESCE(SUM(cost_usd), 0) FROM answers WHERE created_utc >= ? AND created_utc < ?", d
            ).fetchone()[0]
            live = c.execute("SELECT * FROM heartbeats ORDER BY camera").fetchall()
        return {
            "routes": routes,
            "cameras": [dict(r) for r in cams],
            "labels": labels,
            "alerts": alerts,
            "spend": spend,
            "live": [dict(r) for r in live],
        }
