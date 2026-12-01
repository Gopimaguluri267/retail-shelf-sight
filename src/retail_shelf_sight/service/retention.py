"""Disk housekeeping, run by the review app every hour: the files of clips nobody needs to look at
(dropped by the judge, judged over budget, too small, failed, or never judged) are deleted after
`retention.uninteresting_hours`; their database rows stay, so counts and the record of what was judged
survive. Clips in the review queue, alerts, audit windows and anything labelled are kept, until
`retention.keep_days` if set."""

import logging
import shutil
import threading
import time
from datetime import UTC, datetime, timedelta

from .config import Config
from .db import Database

log = logging.getLogger(__name__)
UNINTERESTING = ("drop", "over_budget", "too_small", "judge_failed", "not_judged", "dry_run")


def clean(cfg: Config, db: Database) -> int:
    r = cfg.retention
    hours = r.get("uninteresting_hours", 12)
    cutoff = (datetime.now(UTC) - timedelta(hours=hours)).isoformat(timespec="seconds")
    q = (
        f"SELECT id, dir FROM clips WHERE route IN ({', '.join('?' * len(UNINTERESTING))}) AND created_utc < ? "
        f"AND NOT EXISTS (SELECT 1 FROM labels WHERE clip_id = clips.id)"
    )
    args = [*UNINTERESTING, cutoff]
    if r.get("keep_days"):  # everything, labelled or not, after this long
        q += " UNION SELECT id, dir FROM clips WHERE created_utc < ?"
        args.append((datetime.now(UTC) - timedelta(days=r["keep_days"])).isoformat(timespec="seconds"))
    removed = 0
    with db.conn() as c:
        rows = c.execute(q, args).fetchall()
    for row in rows:
        d = cfg.data_dir / row["dir"]
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)
            removed += 1
    if removed:
        log.info("removed the files of %d clips", removed)
    return removed


def start(cfg: Config, db: Database, every_sec: float = 3600) -> None:
    def run():
        while True:
            try:
                clean(cfg, db)
            except Exception:
                log.exception("cleanup failed")
            time.sleep(every_sec)

    threading.Thread(target=run, daemon=True).start()
