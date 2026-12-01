"""Segments mode, part 1: one ffmpeg process per camera pulls the RTSP stream into fixed-length
segment files, copying the video (no re-encoding, so almost no CPU). If a stream drops, ffmpeg exits
and is restarted after a pause. File names carry the UTC start time:
segments/<camera>/<camera>__<YYYYmmddTHHMMSSZ>.mkv. Matroska survives a crash mid-file. ffmpeg's
errors go to logs/recorder_<camera>.log in the data folder.
"""

import logging
import os
import subprocess
import time
from pathlib import Path

from ..logs import redact
from .config import Config

log = logging.getLogger(__name__)


def ffmpeg_cmd(url: str, out_dir: Path, camera: str, segment_sec: int, transport: str) -> list[str]:
    """A camera's source is an RTSP URL, or a local video file replayed in real time (for testing)."""
    source = (["-rtsp_transport", transport, "-timeout", "10000000"] if url.startswith("rtsp") else ["-re"]) + [
        "-i",
        url,
    ]
    return [
        "ffmpeg",
        "-v",
        "error",
        "-nostdin",
        *source,
        "-map",
        "0:v:0",
        "-c",
        "copy",
        "-f",
        "segment",
        "-segment_time",
        str(segment_sec),
        "-segment_atclocktime",
        "1",
        "-reset_timestamps",
        "1",
        "-strftime",
        "1",
        str(out_dir / f"{camera}__%Y%m%dT%H%M%SZ.mkv"),
    ]


def run_forever(cfg: Config, restart_sec: float = 10.0):
    seg_sec = cfg.recorder.get("segment_sec", 300)
    transport = cfg.recorder.get("rtsp_transport", "tcp")
    env = {**os.environ, "TZ": "UTC"}  # segment names are UTC
    procs: dict[str, subprocess.Popen] = {}
    next_start: dict[str, float] = {}
    cams = [c for c in cfg.cameras if c.enabled]
    (cfg.data_dir / "logs").mkdir(parents=True, exist_ok=True)
    # A file, not a pipe: a pipe nobody reads while ffmpeg runs fills up and freezes it.
    logs = {c.name: cfg.data_dir / "logs" / f"recorder_{c.name}.log" for c in cams}
    log.info("recorder started: %s", ", ".join(c.name for c in cams))
    while True:
        for cam in cams:
            p = procs.get(cam.name)
            if p is not None and p.poll() is None:
                continue
            if p is not None:  # just exited: log once, wait before restarting
                err = logs[cam.name].read_bytes()[-500:].decode(errors="replace") if logs[cam.name].exists() else ""
                log.warning("%s: ffmpeg exited (%s) %s", cam.name, p.returncode, redact(err.strip()))
                procs.pop(cam.name)
                next_start[cam.name] = time.time() + restart_sec
            if time.time() < next_start.get(cam.name, 0):
                continue
            out = cfg.segments_dir / cam.name
            out.mkdir(parents=True, exist_ok=True)
            with logs[cam.name].open("ab") as log_file:
                procs[cam.name] = subprocess.Popen(
                    ffmpeg_cmd(cam.rtsp, out, cam.name, seg_sec, transport),
                    env=env,
                    stdout=subprocess.DEVNULL,
                    stderr=log_file,
                )
            log.info("%s: recording", cam.name)
        time.sleep(2)
