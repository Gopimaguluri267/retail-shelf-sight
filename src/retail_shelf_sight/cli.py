"""The one command, `retail-shelf-sight` (or `python -m retail_shelf_sight`). Run from the project
folder: configs/, models/ and data/ are found relative to it.

Running the app (settings in configs/config.yaml, or the file in RSS_CONFIG):
    run                       everything the config's mode needs, as child processes (what Docker runs)
    camera <name>             live mode, one camera
    review                    the review app
    record / process / feed   segments mode (the fallback): record 5-minute files, process them,
                              or put a recorded video in place as a segment

Offline (on recordings and images, not live cameras):
    replay <video>            the whole pipeline on a recorded video, as if from a camera; writes a report
    clean-plate <video> <camera>, make-zones <clean> <highlighted> <camera>   shelf zones for a camera
    fetch-models              download and check the two models
"""

import argparse
import logging
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from . import logs
from .service import config

log = logging.getLogger(__name__)


def _load(expand_secrets: bool = True, process: str | None = None) -> config.Config:
    """The config; with `process`, also start logging to <data_dir>/logs/<process>.log."""
    try:
        cfg = config.load(expand_secrets=expand_secrets)
    except (FileNotFoundError, ValueError, KeyError) as e:
        sys.exit(f"config: {e}")
    if process:
        path = logs.setup(process, cfg.data_dir / "logs")
        log.info("started (log file %s)", path)
    return cfg


def cmd_run(a) -> None:
    """Start the review app and the processes for the config's mode; restart any that exits, waiting
    longer each time it keeps failing; stop them all on Ctrl-C or SIGTERM."""
    from .service.review import review_password

    cfg = _load(expand_secrets=False, process="supervisor")
    try:  # fail once, here, rather than restart a review app that refuses to start
        review_password(cfg)
    except RuntimeError as e:
        sys.exit(str(e))
    if cfg.mode == "live":
        cmds = [["review"]] + [["camera", c.name] for c in cfg.cameras if c.enabled]
    else:
        cmds = [["record"], ["review"]] + [["process"]] * cfg.worker.get("processes", 1)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))  # docker stop: lets supervise() stop the children
    supervise(cmds)


def _spawn(cmd: list[str]) -> subprocess.Popen:
    p = subprocess.Popen([sys.executable, "-m", "retail_shelf_sight", *cmd])
    log.info("started %s (pid %d)", " ".join(cmd), p.pid)
    return p


def supervise(
    cmds: list[list[str]],
    poll_sec: float = 2.0,
    stable_sec: float = 600.0,
    start: Callable[[list[str]], subprocess.Popen] = _spawn,
    stop: Callable[[], bool] = lambda: False,
) -> None:
    """Run each command as a child process until `stop()` (or an exception, e.g. Ctrl-C), restarting
    any that exits. A child that ran for stable_sec before exiting counts as a fresh failure."""
    procs: list[subprocess.Popen | None] = [start(c) for c in cmds]
    started = [time.time()] * len(cmds)
    restart_at = [0.0] * len(cmds)
    fails = [0] * len(cmds)
    try:
        while not stop():
            time.sleep(poll_sec)
            for i, p in enumerate(procs):
                if p is None:  # waiting to restart
                    if time.time() >= restart_at[i]:
                        procs[i], started[i] = start(cmds[i]), time.time()
                    continue
                if p.poll() is None:
                    continue
                fails[i] = 0 if time.time() - started[i] > stable_sec else fails[i] + 1  # ran a while: a fresh failure
                wait = restart_delay(fails[i])
                log.error("%s exited with %s; restarting in %d s", " ".join(cmds[i]), p.returncode, wait)
                procs[i], restart_at[i] = None, time.time() + wait
    finally:
        log.info("stopping: %s", ", ".join(" ".join(c) for c in cmds))
        running = [p for p in procs if p is not None]
        for p in running:
            p.terminate()
        for p in running:
            try:
                p.wait(timeout=20)
            except subprocess.TimeoutExpired:
                p.kill()


def restart_delay(fails: int) -> int:
    """Seconds before restarting a process that has exited `fails` times in a row (1, 2, ...): 10, 20, 40, ... 300."""
    return min(300, 10 * 2 ** min(max(fails - 1, 0), 5))


def cmd_camera(a) -> None:
    from .service.live_camera import LiveCamera

    cfg = _load(process=f"camera-{a.name}")
    try:
        cam = cfg.camera(a.name)
    except KeyError as e:
        sys.exit(str(e))
    LiveCamera(cfg, cam).run()


def cmd_review(a) -> None:
    import uvicorn

    from .service.review import create_app

    cfg = _load(expand_secrets=False, process="review")
    try:
        app = create_app(cfg)
    except RuntimeError as e:
        sys.exit(str(e))
    host, port = cfg.review.get("host", "127.0.0.1"), cfg.review.get("port", 8765)
    log.info("review app on http://%s:%d", host, port)
    # log_config=None: the web server's errors go to this process's log file too
    uvicorn.run(app, host=host, port=port, log_level="warning", log_config=None)


def cmd_record(a) -> None:
    from .service import segment_recorder

    segment_recorder.run_forever(_load(process="recorder"))


def cmd_process(a) -> None:
    from .service import segment_worker

    cfg = _load(expand_secrets=False, process=f"worker-{os.getpid()}")  # one file per worker process
    w = segment_worker.Worker(cfg)
    if a.once:
        for cam, path in segment_worker.closed_segments(cfg):
            w.process(cam, path)
    else:
        w.run_forever()


def cmd_feed(a) -> None:
    cfg = _load(expand_secrets=False)
    try:
        cfg.camera(a.camera)
    except KeyError as e:
        sys.exit(str(e))
    at = datetime.fromisoformat(a.at.replace("Z", "+00:00")) if a.at else datetime.now(UTC)
    out = cfg.segments_dir / a.camera / f"{a.camera}__{at.strftime('%Y%m%dT%H%M%SZ')}.mkv"
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(a.video), "-map", "0:v:0", "-c", "copy", str(out)], check=True
    )
    old = time.time() - 3600
    os.utime(out, (old, old))  # looks finished to the worker
    print(out)


def cmd_replay(a) -> None:
    from .offline import replay
    from .pipeline.zones import Zones, load_camera_zones, load_zone_file

    zones: Zones | None
    if a.zones:
        zones = load_zone_file(a.zones)
    elif a.camera:
        zones = load_camera_zones(Path("configs/cameras"), a.camera)
        if zones is None:
            sys.exit(f"no zone file configs/cameras/{a.camera}.yaml")
    else:
        zones = None
    replay.run(
        a.video,
        zones,
        out=a.out,
        send=a.send,
        provider=a.provider,
        max_spend=a.max_spend,
        store=a.store,
        tracker=a.tracker,
    )


def cmd_clean_plate(a) -> None:
    from .offline import clean_plate

    clean_plate.run(a.video, a.camera, a.out_dir)


def cmd_make_zones(a) -> None:
    from .offline import make_zones

    make_zones.run(a.clean, a.highlighted, a.camera, a.style, a.out_dir)


def cmd_fetch_models(a) -> None:
    from .models import fetch_all

    for p in fetch_all():
        print(f"ok {p}")


def parser() -> argparse.ArgumentParser:
    from .judge.client import OPENROUTER_PROVIDERS, PROVIDER_SEED
    from .judge.prompt import STORE
    from .pipeline.tracking import TRACKER

    ap = argparse.ArgumentParser(
        prog="retail-shelf-sight", description="Watch store cameras for moments worth offering help."
    )
    sub = ap.add_subparsers(dest="command", required=True, metavar="command")

    def add(name: str, func, help: str) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=help, description=help)
        p.set_defaults(func=func)
        return p

    add("run", cmd_run, "run everything the config's mode needs (review app + cameras), restarting what fails")
    add("camera", cmd_camera, "live mode: track one camera and judge each clip as it completes").add_argument("name")
    add("review", cmd_review, "the review app")
    add("record", cmd_record, "segments mode: record each camera into 5-minute files")
    add("process", cmd_process, "segments mode: turn finished files into clips, judge, alert").add_argument(
        "--once", action="store_true", help="process what is there, then exit"
    )
    p = add("feed", cmd_feed, "segments mode: put a recorded video in place as a finished segment (testing)")
    p.add_argument("video", type=Path)
    p.add_argument("camera")
    p.add_argument("--at", help="segment start time (UTC, e.g. 2026-01-31T10:00:00Z), default now")

    p = add(
        "replay",
        cmd_replay,
        "play a recorded video through the whole pipeline and write a report (nothing is sent without --send)",
    )
    p.add_argument("video", type=Path)
    zones = p.add_mutually_exclusive_group()
    zones.add_argument(
        "--camera", help="use configs/cameras/<camera>.yaml as shelf zones (default: no zones, arm-reach trigger)"
    )
    zones.add_argument("--zones", type=Path, help="a shelf-zone file anywhere")
    p.add_argument("--out", type=Path, help="output folder (default data/replay/<video name>)")
    p.add_argument(
        "--send", action="store_true", help="judge the clips with the hosted model (paid; images are face-blurred)"
    )
    p.add_argument("--provider", default=OPENROUTER_PROVIDERS[0], choices=PROVIDER_SEED)
    p.add_argument(
        "--max-spend", type=float, default=0.30, help="USD for this video, earlier interrupted runs included"
    )
    p.add_argument("--store", default=STORE, help="how the store is described to the model, e.g. 'a pharmacy'")
    p.add_argument("--tracker", default=TRACKER)

    p = add("clean-plate", cmd_clean_plate, "an empty-store image of a camera, to mark shelves on")
    p.add_argument("video", type=Path)
    p.add_argument("camera")
    p.add_argument("--out-dir", type=Path, default=Path("data/zones"))
    p = add("make-zones", cmd_make_zones, "a camera's zone file from a shelf-highlighted screenshot")
    p.add_argument("clean", type=Path, help="the empty-store image")
    p.add_argument("highlighted", type=Path, help="the same image with the shelves marked")
    p.add_argument("camera")
    p.add_argument(
        "--style",
        choices=["highlight", "outline"],
        default="highlight",
        help="painted over each shelf, or a line drawn around each",
    )
    p.add_argument("--out-dir", type=Path, default=Path("configs/cameras"))
    add("fetch-models", cmd_fetch_models, "download (or check) the two models")
    return ap


def main(argv: list[str] | None = None) -> None:
    logs.setup("cli")  # terminal only, until a command that runs the app sets up its log file
    a = parser().parse_args(argv)
    a.func(a)
