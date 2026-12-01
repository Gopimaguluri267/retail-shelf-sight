"""Live mode: one process per camera tracks the stream continuously and handles each clip as soon as
it is complete, so an alert follows the moment by roughly the clip's closing delay plus the judge's
answer time, instead of waiting for a 5-minute segment (segments mode: recorder.py, worker.py).

Threads, so tracking never waits on slow work:
- reader: decodes the stream; every k-th frame (about TRACK_FPS) goes to a short queue. If tracking
  falls behind, the oldest waiting frame is dropped and counted (shown on the summary page).
- main: tracks each frame with a persistent tracker (people keep their IDs), keeps the last
  TABLE_SEC of keypoint rows and the last BUFFER_SEC of frames (JPEG in memory), and every
  CHECK_SEC re-runs the clip finding (clips.find_clips) on the recent rows. A clip is complete when
  END_AFTER_MOVE_SEC have passed since its end, or it reached its length cap.
- clip worker: for each complete clip writes the clip video from the frame buffer, builds the
  review images, stores the clip, blurs the images sent to the judge (with its own copy of the
  pose model: a second caller on the tracking model would reset the tracker) and hands it to the
  judge pool. Alerts are sent from there.
"""

import json
import logging
import queue
import random
import shutil
import subprocess
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from ..judge import verdict
from ..judge.client import OPENROUTER_PROVIDERS, Chat
from ..judge.prompt import STORE
from ..logs import redact
from ..pipeline import clips as cl
from ..pipeline import face_blur, pose
from ..pipeline.tracking import TRACK_FPS, TRACKER, table_row
from . import alerts
from .config import Camera, Config
from .db import Database

log = logging.getLogger(__name__)
TABLE_SEC = 300.0  # keypoint rows kept: watch (180 s) and cooldown (60 s) look this far back
BUFFER_SEC = 60.0  # frames kept: a clip is at most 30 s and completes at most ~6 s after it ends
CHECK_SEC = 3.0  # how often complete clips are looked for
JPEG_QUALITY = 90
HEARTBEAT_SEC = 30.0
STATUS_EVERY_BEATS = 10  # a status line in the log every 5 minutes


class Reader(threading.Thread):
    """Decodes the source; keeps about TRACK_FPS frames per second in a short queue, each stamped with
    the wall-clock time it arrived. A file source is paced to real time (for tests)."""

    def __init__(self, source: str, maxsize: int = 20):
        super().__init__(daemon=True, name="reader")
        self.source = source
        self.q: queue.Queue[tuple[float, np.ndarray]] = queue.Queue(maxsize)
        self.live = source.startswith(("rtsp://", "rtmp://", "http://", "https://"))
        self.dropped = 0
        self.stopped = threading.Event()
        self.fps: float | None = None

    def run(self):
        while not self.stopped.is_set():
            cap = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG)
            if not cap.isOpened():
                log.warning("cannot open %s; retrying in 10 s", redact(self.source))
                time.sleep(10)
                continue
            fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
            self.fps = fps
            stride = max(1, round(fps / TRACK_FPS))
            t0, n = time.time(), 0
            while not self.stopped.is_set():
                if not cap.grab():
                    break
                n += 1
                if not self.live:  # replay a file in real time
                    time.sleep(max(0.0, t0 + n / fps - time.time()))
                if n % stride:
                    continue
                ok, frame = cap.retrieve()
                if not ok:
                    break
                item = (time.time(), frame)
                try:
                    self.q.put_nowait(item)
                except queue.Full:
                    self.q.get_nowait()
                    self.dropped += 1
                    self.q.put_nowait(item)
            cap.release()
            if not self.live:
                continue  # loop a test file
            log.warning("stream %s ended; reconnecting in 5 s", redact(self.source))
            time.sleep(5)


class LiveCamera:
    def __init__(self, cfg: Config, cam: Camera, model=None, blur_model=None, faces=None, chat: Chat | None = None):
        """The models and the judge's chat default to the real ones; tests pass stand-ins."""
        self.cfg, self.cam = cfg, cam
        self.db = Database(cfg.db_path)
        self.model = model or pose.load_pose_model()
        self.blur_model = blur_model or pose.load_pose_model()  # separate instance, see module docstring
        self.faces = faces or face_blur.load_face_detector()
        self.device = pose.default_device()
        j = cfg.judge
        self.judging, self.dry_run = bool(j.get("enabled")), bool(j.get("dry_run"))
        self.chat = (
            (chat or verdict.judge_chat(providers=[j.get("provider", OPENROUTER_PROVIDERS[0])]))
            if self.judging and not self.dry_run
            else None
        )
        self.store_description = j.get("store_description", STORE)
        self.judge_pool = ThreadPoolExecutor(j.get("concurrency", 4))
        self.clip_q: queue.Queue = queue.Queue()
        self.rows: deque = deque()
        self.frames: deque = deque()  # (frame_no, t, jpeg bytes)
        self.done: list[tuple[str, float, set]] = []  # (kind, trigger_sec, track_ids) of clips already handled
        self.logged_drops: set = set()
        self.t0_utc = datetime.now(UTC)
        self.t0 = time.time()
        self.rng = random.Random()
        self.latencies: deque = deque(maxlen=50)

    def utc(self, t: float) -> str:
        return (self.t0_utc + timedelta(seconds=t)).isoformat(timespec="seconds")

    def run(self):
        reader = Reader(self.cam.rtsp)
        reader.start()
        threading.Thread(target=self.clip_worker, daemon=True, name="clip-worker").start()
        zones, n, last_check, last_beat = None, 0, 0.0, 0.0
        log.info(
            "%s: live from %s (judge %s)",
            self.cam.name,
            redact(self.cam.rtsp),
            "dry run" if self.dry_run else ("on" if self.judging else "off"),
        )
        beats, last_dropped = 0, 0
        while True:
            try:
                ts, frame = reader.q.get(timeout=30)
            except queue.Empty:
                log.warning("%s: no frames for 30 s", self.cam.name)
                continue
            t = ts - self.t0
            if zones is None and self.cam.zones:
                zones = self.cfg.camera_zones(self.cam, frame.shape[1], frame.shape[0])
            r = self.model.track(frame, persist=True, tracker=TRACKER, device=self.device, verbose=False)[0]
            if r.boxes.id is not None:
                for i, tid in enumerate(r.boxes.id.int().tolist()):
                    row = table_row(
                        n, 1.0, tid, r.boxes.xyxy[i].tolist(), r.keypoints.xy[i].tolist(), r.keypoints.conf[i].tolist()
                    )
                    row["t"] = t
                    self.rows.append(row)
            self.frames.append(
                (n, t, cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])[1].tobytes())
            )
            n += 1
            while self.frames and self.frames[0][1] < t - BUFFER_SEC:
                self.frames.popleft()
            while self.rows and self.rows[0]["t"] < t - TABLE_SEC:
                self.rows.popleft()
            if t - last_check >= CHECK_SEC:
                last_check = t
                try:
                    self.check(t, zones)
                except Exception:  # one bad check must not stop the camera; the next one runs in CHECK_SEC
                    log.exception("%s: clip check failed", self.cam.name)
            if t - last_beat >= HEARTBEAT_SEC:
                last_beat = t
                lag = time.time() - ts
                self.db.heartbeat(
                    self.cam.name,
                    reader.fps,
                    round(lag, 1),
                    reader.dropped,
                    self.clip_q.qsize(),
                    round(float(np.median(self.latencies)), 1) if self.latencies else None,
                )
                beats += 1
                if beats % STATUS_EVERY_BEATS == 0:
                    log.info(
                        "%s: status: stream %.1f fps, lag %.1f s, %d frames dropped since the last status, %d clips waiting, %d clips handled",
                        self.cam.name,
                        reader.fps or 0,
                        lag,
                        reader.dropped - last_dropped,
                        self.clip_q.qsize(),
                        len(self.latencies),
                    )
                    last_dropped = reader.dropped

    def check(self, now: float, zones):
        if not self.rows:
            return
        table = pd.DataFrame(list(self.rows))
        clips, _persons, dropped = cl.find_clips(table, now, zones)
        self.log_drops(dropped)
        for c in clips:
            if self.handled(c):
                continue
            complete = now >= min(c.start_sec + cl.CLIP_CAP_SEC, c.end_sec + cl.END_AFTER_MOVE_SEC) + 1.0
            if not complete:
                continue
            self.done.append((c.kind, c.trigger_sec, set(c.track_ids)))
            if c.start_sec < now - BUFFER_SEC + 1:
                log.warning("%s: clip %s older than the frame buffer; skipped", self.cam.name, c.id)
                continue
            self.clip_q.put((c, table.copy(), now, self.clip_frames(c)))
        self.maybe_audit(now, table, clips)
        self.done = [d for d in self.done if d[1] > now - TABLE_SEC]

    def handled(self, c) -> bool:
        return any(k == c.kind and abs(t - c.trigger_sec) <= 1.0 and ids & set(c.track_ids) for k, t, ids in self.done)

    def log_drops(self, dropped: list[dict]):
        new = [d for d in dropped if (d["what"], d["track_id"], round(d["t_sec"])) not in self.logged_drops]
        if new:
            out = self.cfg.data_dir / "dropped"
            out.mkdir(parents=True, exist_ok=True)
            with (out / f"{self.cam.name}.jsonl").open("a") as f:
                for d in new:
                    self.logged_drops.add((d["what"], d["track_id"], round(d["t_sec"])))
                    f.write(json.dumps({**d, "utc": self.utc(d["t_sec"])}) + "\n")

    def maybe_audit(self, now: float, table: pd.DataFrame, clips: list):
        """Random un-triggered windows, at the configured rate per camera per (open) day."""
        a = self.cfg.audit
        per_day, window = a.get("windows_per_camera_per_day", 0), a.get("window_sec", 20)
        if self.rng.random() >= per_day * CHECK_SEC / 43200:
            return
        s = now - BUFFER_SEC / 2 - window
        if s < 0 or any(c.start_sec < s + window and c.end_sec > s for c in clips):
            return
        seen = table[(table.t >= s) & (table.t <= s + window)].track_id.value_counts()
        if seen.empty:
            return
        tid = int(seen.index[0])
        c = cl.Clip("audit", tid, [tid], s, s + window, s + window / 2, "random audit window (no trigger)")
        self.done.append(("audit", c.trigger_sec, {tid}))
        self.clip_q.put((c, table.copy(), now, self.clip_frames(c)))

    def clip_frames(self, c) -> list:
        """The clip's frames, taken when it is queued: the clip worker may get to it after they have left
        the buffer. The JPEG bytes are shared, not copied."""
        return [f for f in list(self.frames) if c.start_sec - 0.01 <= f[1] <= c.end_sec + 0.01]

    # clip worker thread
    def clip_worker(self):
        blur = face_blur.CachedBlur(self.blur_model, self.faces, self.device, size=500)
        while True:
            c, table, found_at, frames = self.clip_q.get()
            try:
                self.handle(c, table, blur, found_at, frames)
            except Exception:
                log.exception("%s: clip %s failed", self.cam.name, c.id)

    def handle(self, c, table: pd.DataFrame, blur, found_at: float, frames: list):
        start = self.t0_utc + timedelta(seconds=c.start_sec)
        cdir = self.cfg.clips_dir / self.cam.name / start.strftime("%Y%m%d") / f"{start.strftime('%H%M%S')}_{c.id}"
        cdir.mkdir(parents=True, exist_ok=True)
        if len(frames) < 5:
            log.warning("%s: clip %s has %d frames; skipped", self.cam.name, c.id, len(frames))
            return
        min_free = self.cfg.worker.get("min_free_gb", 5)
        if shutil.disk_usage(self.cfg.data_dir).free / 1e9 < min_free:
            log.error("%s: less than %s GB free; clip %s not saved", self.cam.name, min_free, c.id)
            return
        video = cdir / "work.mp4"  # full quality, for the images only; deleted below
        write_videos(frames, video, cdir / "clip.mp4", self.cfg.worker.get("encoder", "libx264"))
        try:
            self._handle(c, table, blur, frames, cdir, video)
        finally:
            video.unlink(missing_ok=True)

    def _handle(self, c, table, blur, frames, cdir: Path, video: Path):
        # Clip-local copy: frame numbers become positions in the clip video, times start at 0.
        local = {n: i for i, (n, _, _) in enumerate(frames)}
        sub = table[table.frame.isin(local)].copy()
        sub["frame"] = sub.frame.map(local)
        sub["t"] = sub.t - c.start_sec
        lc = cl.Clip(
            c.kind,
            c.person,
            c.track_ids,
            0.0,
            c.end_sec - c.start_sec,
            c.trigger_sec - c.start_sec,
            c.reason,
            [m - c.start_sec for m in c.move_secs],
            c.group,
        )
        info = cl.build_images(lc, sub, video, cdir, None)
        if info["status"] == "ready":
            cl.contact_sheet(info["images"], cdir / "sheet.jpg")
        shutil.rmtree(cdir / "images", ignore_errors=True)  # the sheet keeps them, at a fraction of the size
        route = "audit" if c.kind == "audit" else ("too_small" if info["status"] == "too_small" else "not_judged")
        clip_id = self.db.add_clip(
            camera=self.cam.name,
            kind=c.kind,
            start_utc=self.utc(c.start_sec),
            end_utc=self.utc(c.end_sec),
            reason=c.reason,
            track_ids=c.track_ids,
            group_json=c.group,
            move_secs=[round(m, 2) for m in lc.move_secs],
            person_height_px=info.get("person_height_px"),
            dir=str(cdir.relative_to(self.cfg.data_dir)),
            route=route,
        )
        self.latencies.append(time.time() - self.t0 - c.end_sec)
        log.info("%s: clip %d (%s, %s) stored in %s", self.cam.name, clip_id, c.id, c.reason, cdir)
        if route != "not_judged" or not self.judging:
            log.info(
                "%s: clip %d -> %s",
                self.cam.name,
                clip_id,
                route if route != "not_judged" else "not judged (judge off)",
            )
            return
        if self.db.spent_today() + verdict.EST_COST_PER_CLIP > self.cfg.judge.get("daily_budget_usd", 5.0):
            self.db.set_route(clip_id, "over_budget")
            log.warning("%s: clip %d -> over_budget (daily judge budget reached)", self.cam.name, clip_id)
            return
        sent = cl.build_images(lc, sub, video, cdir / "sent", blur)
        cl.contact_sheet(sent["images"], cdir / "sent_sheet.jpg")
        if self.dry_run:
            shutil.rmtree(cdir / "sent" / "images", ignore_errors=True)
            self.db.set_route(clip_id, "dry_run")
            log.info("%s: clip %d -> dry_run (blurred images prepared, nothing sent)", self.cam.name, clip_id)
            return
        self.judge_pool.submit(self.judge, clip_id, sent, c, cdir)

    def judge(self, clip_id: int, sent: dict, c, cdir: Path):
        assert self.chat is not None  # only called when judging, not in a dry run
        try:
            r = verdict.judge(sent, sent["kind"], self.chat, store=self.store_description)
        except Exception as e:
            log.exception("%s: judge failed on clip %d", self.cam.name, clip_id)
            self.db.set_route(clip_id, "judge_failed", error=f"{type(e).__name__}: {e}"[:1000])
            return
        finally:
            shutil.rmtree(cdir / "sent" / "images", ignore_errors=True)  # sent_sheet.jpg keeps what was sent
        self.db.add_answers(clip_id, r)
        self.db.set_route(clip_id, r["route"], r["score"])
        log.info(
            "%s: clip %d -> %s, score %.2f, votes %s, $%.4f (%.0f s after the clip ended)",
            self.cam.name,
            clip_id,
            r["route"],
            r["score"],
            [a.get("verdict", "invalid") for a in r["answers"]],
            r["cost"],
            time.time() - self.t0 - c.end_sec,
        )
        if r["route"] == "alert":
            alerts.send(self.db, self.cfg.alerts, clip_id, self.cam.name, self.utc(c.start_sec))


REVIEW_WIDTH = 1280  # the kept review video; the full-quality copy only lives while images are built


def write_videos(frames: list[tuple[int, float, bytes]], work: Path, review: Path, encoder: str) -> None:
    """The buffered JPEG frames as two H.264 videos at TRACK_FPS, one output frame per buffered frame
    (so frame positions match the clip-local table): full quality for building images, and a small
    review copy (REVIEW_WIDTH wide) that is kept. One encode pass, two outputs."""
    vt = "videotoolbox" in encoder
    full = ["-b:v", "6M"] if vt else ["-crf", "22", "-preset", "veryfast"]
    small = ["-b:v", "1M"] if vt else ["-crf", "30", "-preset", "veryfast"]
    common = ["-c:v", encoder, "-pix_fmt", "yuv420p"]
    p = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "image2pipe",
            "-framerate",
            str(TRACK_FPS),
            "-c:v",
            "mjpeg",
            "-i",
            "-",
            "-map",
            "0:v",
            *common,
            *full,
            str(work),
            "-map",
            "0:v",
            "-vf",
            f"scale='min({REVIEW_WIDTH},iw)':-2",
            *common,
            *small,
            "-movflags",
            "+faststart",
            str(review),
        ],
        input=b"".join(f[2] for f in frames),
        capture_output=True,
    )
    if p.returncode:
        raise RuntimeError(p.stderr.decode()[-500:])
