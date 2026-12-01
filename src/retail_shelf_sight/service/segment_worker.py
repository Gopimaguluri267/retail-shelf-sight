"""Segments mode (the fallback to live mode): turns each closed segment file written by recorder.py
into clips, judges them within the daily budget, routes them, sends capped alerts, and records
everything in the store. Alerts come minutes after the moment, not seconds. Several workers can run
at once: each claims a segment by inserting its row (the path is unique), so no segment is done twice.

Segment files are written by recorder.py as segments/<camera>/<camera>__<YYYYmmddTHHMMSSZ>.mkv.
"""

import json
import logging
import random
import shutil
import sqlite3
import subprocess
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

from ..judge import verdict
from ..judge.client import OPENROUTER_PROVIDERS, Chat
from ..judge.prompt import STORE
from ..pipeline import clips as cl
from ..pipeline import face_blur, pose
from ..pipeline.tracking import track_video
from . import alerts
from .config import Camera, Config
from .db import Database

log = logging.getLogger(__name__)


def segment_start(path: Path) -> datetime:
    stamp = path.stem.split("__")[-1]
    return datetime.strptime(stamp, "%Y%m%dT%H%M%SZ").replace(tzinfo=UTC)


def closed_segments(cfg: Config) -> list[tuple[Camera, Path]]:
    """Every segment the recorder has finished: all but each camera's newest file, plus the newest if
    it hasn't grown for a segment length (the stream stopped)."""
    out = []
    seg_sec = cfg.recorder.get("segment_sec", 300)
    for cam in cfg.cameras:
        files = sorted((cfg.segments_dir / cam.name).glob(f"{cam.name}__*.mkv"))
        for i, f in enumerate(files):
            if i < len(files) - 1 or time.time() - f.stat().st_mtime > seg_sec + 60:
                out.append((cam, f))
    return sorted(out, key=lambda x: segment_start(x[1]))


def convert(src: Path, dst: Path, fps: int, encoder: str) -> None:
    """Constant frame rate copy for tracking and frame-exact seeking. Recorder streams can have
    irregular timestamps."""
    quality = ["-b:v", "12M"] if "videotoolbox" in encoder else ["-crf", "20", "-preset", "veryfast"]
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            str(src),
            "-an",
            "-vf",
            f"fps={fps}",
            "-c:v",
            encoder,
            *quality,
            "-pix_fmt",
            "yuv420p",
            str(dst),
        ],
        check=True,
    )


def review_video(src: Path, start: float, end: float, dst: Path, encoder: str) -> None:
    """A short, smaller copy of the clip for the review app (stays on this machine)."""
    quality = ["-b:v", "2M"] if "videotoolbox" in encoder else ["-crf", "26", "-preset", "veryfast"]
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-ss",
            f"{start:.2f}",
            "-to",
            f"{end:.2f}",
            "-i",
            str(src),
            "-an",
            "-vf",
            "scale=1280:-2",
            "-c:v",
            encoder,
            *quality,
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(dst),
        ],
        check=True,
    )


def audit_windows(table, duration: float, clips: list, n: int, window: float, rng: random.Random) -> list[cl.Clip]:
    """n random windows with no clip in them, each following the person seen longest in it."""
    busy = [(c.start_sec, c.end_sec) for c in clips]
    out: list[cl.Clip] = []
    for _ in range(n * 10):
        if len(out) == n or duration <= window:
            break
        s = rng.uniform(0, duration - window)
        if any(s < e and s + window > b for b, e in busy):
            continue
        seen = table[(table.t >= s) & (table.t <= s + window)].track_id.value_counts()
        if seen.empty:
            continue
        tid = int(seen.index[0])
        out.append(cl.Clip("audit", tid, [tid], s, s + window, s + window / 2, "random audit window (no trigger)"))
        busy.append((s, s + window))
    return out


class Worker:
    def __init__(self, cfg: Config, model=None, faces=None, chat: Chat | None = None):
        """The models and the judge's chat default to the real ones; tests pass stand-ins."""
        self.cfg = cfg
        self.db = Database(cfg.db_path)
        self.model = model or pose.load_pose_model()
        self.faces = faces or face_blur.load_face_detector()
        self.device = pose.default_device()
        self.judging = bool(cfg.judge.get("enabled"))
        self.dry_run = bool(cfg.judge.get("dry_run"))  # blur and prepare as if sending, but send nothing (speed tests)
        self.chat = (
            (chat or verdict.judge_chat(providers=[cfg.judge.get("provider", OPENROUTER_PROVIDERS[0])]))
            if self.judging and not self.dry_run
            else None
        )
        self.store_description = cfg.judge.get("store_description", STORE)
        self.rng = random.Random()

    def run_forever(self, poll_sec: float = 15.0):
        log.info("worker started: %d cameras, data in %s", len(self.cfg.cameras), self.cfg.data_dir)
        while True:
            did = False
            for cam, path in closed_segments(self.cfg):
                if self.process(cam, path):
                    did = True
            if not did:
                time.sleep(poll_sec)

    def process(self, cam: Camera, path: Path) -> bool:
        """Claim and process one segment. Returns False if another worker already has it."""
        start = segment_start(path)
        try:
            seg_id = self.db.start_segment(cam.name, str(path), start.isoformat(timespec="seconds"))
        except sqlite3.IntegrityError:
            return False
        t0 = time.time()
        work = self.cfg.data_dir / "work" / path.stem
        try:
            n = self._process(cam, path, start, seg_id, work)
            self.db.finish_segment(seg_id, "done", time.time() - t0, n)
            log.info("%s: %d clips in %.0f s", path.name, n, time.time() - t0)
            if not self.cfg.worker.get("keep_segments", False):
                path.unlink(missing_ok=True)
        except Exception:
            self.db.finish_segment(seg_id, "failed", time.time() - t0, error=traceback.format_exc()[-2000:])
            log.exception("%s failed", path.name)
            failed = self.cfg.data_dir / "failed"
            failed.mkdir(parents=True, exist_ok=True)
            if path.exists():
                shutil.move(str(path), failed / path.name)
        finally:
            shutil.rmtree(work, ignore_errors=True)
        return True

    def _process(self, cam: Camera, path: Path, start: datetime, seg_id: int, work: Path) -> int:
        w = self.cfg.worker
        work.mkdir(parents=True, exist_ok=True)
        video = work / f"{path.stem}.mp4"
        convert(path, video, w.get("process_fps", 10), w.get("encoder", "libx264"))
        cap = cv2.VideoCapture(str(video))
        fw, fh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        table, _fps, duration = track_video(video, self.model)
        if table.empty:
            return 0
        clips, _persons, dropped = cl.find_clips(table, duration, self.cfg.camera_zones(cam, fw, fh))
        a = self.cfg.audit
        per_day = a.get("windows_per_camera_per_day", 0)
        n_audit = np.random.poisson(per_day * duration / 86400 * 2)  # x2: stores are open about half the day
        audits = audit_windows(table, duration, clips, n_audit, a.get("window_sec", 20), self.rng)

        stored = []
        for c in clips + audits:
            cdir = self.cfg.clips_dir / cam.name / start.strftime("%Y%m%d") / f"{start.strftime('%H%M%S')}_{c.id}"
            info = cl.build_images(
                c, table, video, cdir, None
            )  # local review copy: not blurred, never leaves the machine
            if info["status"] == "ready":
                cl.contact_sheet(info["images"], cdir / "sheet.jpg")
            review_video(video, c.start_sec, c.end_sec, cdir / "clip.mp4", w.get("encoder", "libx264"))
            route = "audit" if c.kind == "audit" else ("too_small" if info["status"] == "too_small" else "not_judged")
            clip_id = self.db.add_clip(
                camera=cam.name,
                segment_id=seg_id,
                kind=c.kind,
                start_utc=(start + timedelta(seconds=c.start_sec)).isoformat(timespec="seconds"),
                end_utc=(start + timedelta(seconds=c.end_sec)).isoformat(timespec="seconds"),
                reason=c.reason,
                track_ids=c.track_ids,
                group_json=c.group,
                move_secs=[round(t - c.start_sec, 2) for t in c.move_secs],
                person_height_px=info.get("person_height_px"),
                dir=str(cdir.relative_to(self.cfg.data_dir)),
                route=route,
            )
            if route == "not_judged":
                stored.append((clip_id, c, info))
        if dropped:  # same log as live mode: data/dropped/<camera>.jsonl
            out = self.cfg.data_dir / "dropped"
            out.mkdir(parents=True, exist_ok=True)
            with (out / f"{cam.name}.jsonl").open("a") as f:
                for d in dropped:
                    f.write(
                        json.dumps({**d, "utc": (start + timedelta(seconds=d["t_sec"])).isoformat(timespec="seconds")})
                        + "\n"
                    )

        if self.judging:
            blur = face_blur.CachedBlur(
                self.model, self.faces, self.device
            )  # per segment: overlapping clips share frames
            # Clips with a hand move first, then the rest in time order; the budget is reserved
            # before each request, so parallel requests can't overshoot it. Only these clips get
            # face-blurred images (the slowest step), written to sent/ next to the review copy.
            budget = self.cfg.judge.get("daily_budget_usd", 5.0)
            todo, reserved = [], self.db.spent_today()
            for clip_id, c, _info in sorted(stored, key=lambda x: (not x[1].move_secs, x[1].start_sec)):
                if reserved + verdict.EST_COST_PER_CLIP > budget:
                    self.db.set_route(clip_id, "over_budget")
                    log.warning("%s: clip %d -> over_budget (daily judge budget reached)", cam.name, clip_id)
                else:
                    reserved += verdict.EST_COST_PER_CLIP
                    row = self.db.clip(clip_id)[0]
                    assert row is not None
                    cdir = self.cfg.data_dir / row["dir"]
                    sent = cl.build_images(
                        c, table, video, cdir / "sent", blur
                    )  # blur here, not in the threads: one pose model
                    cl.contact_sheet(sent["images"], cdir / "sent_sheet.jpg")
                    todo.append((clip_id, c, sent))
            if self.dry_run:
                for clip_id, _, _ in todo:
                    self.db.set_route(clip_id, "dry_run")
                todo = []

            def judge_one(item):
                clip_id, c, info = item
                assert self.chat is not None  # todo is empty in a dry run
                try:
                    r = verdict.judge(info, info["kind"], self.chat, store=self.store_description)
                except Exception as e:  # one failed clip shouldn't lose the segment
                    log.exception("%s: judge failed on clip %d", cam.name, clip_id)
                    self.db.set_route(clip_id, "judge_failed", error=f"{type(e).__name__}: {e}"[:1000])
                    return
                self.db.add_answers(clip_id, r)
                self.db.set_route(clip_id, r["route"], r["score"])
                log.info(
                    "%s: clip %d (%s) -> %s, score %.2f, $%.4f",
                    cam.name,
                    clip_id,
                    c.id,
                    r["route"],
                    r["score"],
                    r["cost"],
                )
                if r["route"] == "alert":
                    alerts.send(
                        self.db,
                        self.cfg.alerts,
                        clip_id,
                        cam.name,
                        (start + timedelta(seconds=c.start_sec)).isoformat(timespec="seconds"),
                    )

            with ThreadPoolExecutor(self.cfg.judge.get("concurrency", 4)) as pool:
                list(pool.map(judge_one, todo))
        return len(clips) + len(audits)
