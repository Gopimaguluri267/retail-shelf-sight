"""Logging for every process: to the terminal and to the process's own file in <data_dir>/logs/
(rotated: 10 MB x 5), one line per event in UTC, so the log, the database and the clip folders line up.
Each line names the process (e.g. camera-aisle_1) and, where there is one, the camera and clip. Errors
nobody caught, including in background threads, are logged with their traceback before the process
dies, so a camera that stops always leaves a reason behind.

Camera addresses carry logins; anything logged from them goes through redact().
"""

import logging
import re
import sys
import threading
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path

FORMAT = "%(asctime)s %(levelname)-7s [{process}] %(name)s: %(message)s"
MAX_BYTES, BACKUPS = 10_000_000, 5
log = logging.getLogger(__name__)


class UTCFormatter(logging.Formatter):
    def formatTime(self, record: logging.LogRecord, datefmt: str | None = None) -> str:
        return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created)) + f".{int(record.msecs):03d}Z"


def setup(process: str, log_dir: Path | None = None, level: int = logging.INFO) -> Path | None:
    """Log to the terminal, and to log_dir/<process>.log when log_dir is given. Returns the file."""
    formatter = UTCFormatter(FORMAT.replace("{process}", process))
    root = logging.getLogger()
    for h in list(root.handlers):
        root.removeHandler(h)
    console = logging.StreamHandler()
    console.setFormatter(formatter)
    root.addHandler(console)
    path = None
    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
        path = log_dir / f"{process}.log"
        file = RotatingFileHandler(path, maxBytes=MAX_BYTES, backupCount=BACKUPS, encoding="utf-8")
        file.setFormatter(formatter)
        root.addHandler(file)
    root.setLevel(level)
    sys.excepthook = _log_uncaught
    threading.excepthook = _log_uncaught_in_thread
    return path


def _log_uncaught(exc_type, exc, tb) -> None:
    if issubclass(exc_type, KeyboardInterrupt):
        sys.__excepthook__(exc_type, exc, tb)
        return
    log.critical("uncaught error; the process stops", exc_info=(exc_type, exc, tb))


def _log_uncaught_in_thread(args: threading.ExceptHookArgs) -> None:
    if args.exc_type is SystemExit:
        return
    name = args.thread.name if args.thread else "?"
    log.critical(
        "uncaught error in thread %s; the thread stops",
        name,
        exc_info=args.exc_value or True,
    )


_LOGIN = re.compile(r"(?<=://)[^/@\s]+@")


def redact(text: str) -> str:
    """Hide the login in any URL in text: rtsp://user:pass@host/... -> rtsp://***@host/..."""
    return _LOGIN.sub("***@", text)
