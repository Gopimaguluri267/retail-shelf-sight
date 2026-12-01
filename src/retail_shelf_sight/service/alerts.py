"""Staff alerts. Capped per day; the message only ever says "go offer help". Channels:
- log: write to the worker's log (default, for testing)
- ntfy: push notification to a private topic on ntfy.sh, or your own ntfy server (`ntfy_server`);
  staff install the ntfy app. The topic name works like a password: make it long and random. The
  message holds no image, only camera, time and a link to the clip in the review app.
"""

import logging
import os

import httpx

from .db import Database

log = logging.getLogger(__name__)


def message(camera: str, start_utc: str, clip_id: int, review_url: str) -> str:
    return (
        f"Please check in with the customer near camera {camera} (around {start_utc[11:16]} UTC) "
        f"and offer help. Review: {review_url.rstrip('/')}/clip/{clip_id}"
    )


def send(db: Database, cfg: dict, clip_id: int, camera: str, start_utc: str) -> str:
    """Send (or suppress) one alert and record it. Returns the status."""
    channel = cfg.get("channel", "log")
    if not cfg.get("enabled", True):
        db.add_alert(clip_id, channel, "disabled")
        return "disabled"
    if db.alerts_today() >= cfg.get("max_per_day", 10):
        db.add_alert(clip_id, channel, "suppressed_cap")
        log.warning(
            "alert for clip %d (%s) not sent: daily cap of %d reached", clip_id, camera, cfg.get("max_per_day", 10)
        )
        return "suppressed_cap"
    text = message(camera, start_utc, clip_id, cfg.get("review_url", "http://localhost:8765"))
    try:
        if channel == "log":
            log.warning("ALERT %s", text)
        elif channel == "ntfy":
            topic = os.environ[cfg.get("ntfy_topic_env", "NTFY_TOPIC")]
            httpx.post(
                f"{cfg.get('ntfy_server', 'https://ntfy.sh').rstrip('/')}/{topic}",
                content=text.encode(),
                headers={"Title": "Offer help", "Priority": "high"},
                timeout=15,
            ).raise_for_status()
        else:
            raise ValueError(f"unknown alert channel {channel}")
        db.add_alert(clip_id, channel, "sent", text)
        log.info("alert for clip %d (%s) sent via %s", clip_id, camera, channel)
        return "sent"
    except Exception as e:  # an alert failure must not stop the worker
        db.add_alert(clip_id, channel, "failed", str(e)[:500])
        log.exception("alert for clip %d (%s) failed on channel %s", clip_id, camera, channel)
        return "failed"
