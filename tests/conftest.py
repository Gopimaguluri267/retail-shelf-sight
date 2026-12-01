"""Shared test helpers. The fast suite needs no models, no network and no footage: videos are
synthetic, the judge model is a fake chat function, and HTTP calls are replaced."""

import json
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

PASSWORD = "test-password-123"


def answer(verdict: str = "no_concealment", **changes) -> dict:
    """A valid, self-consistent judge answer; `changes` overrides fields."""
    base = {
        "carrying": ["own_bag"],
        "hand_visibility": "clear",
        "item_picked_up": True,
        "item_track": [{"image": 4, "item_location": "in_hand"}, {"image": 9, "item_location": "on_shelf"}],
        "item_description": "small box",
        "item_destination": "returned_to_shelf",
        "innocent_explanation": "looked at it and put it back",
        "evidence": "image 9 shows the box back on the shelf",
        "verdict": verdict,
        "concealment_probability": 0.05,
    }
    if verdict == "concealment":
        base |= {
            "item_destination": "own_bag",
            "item_track": [{"image": 4, "item_location": "own_bag"}],
            "concealment_probability": 0.9,
        }
    if verdict == "possible_concealment":
        base |= {
            "item_destination": "disappeared_at_body_unclear",
            "hand_visibility": "partly_blocked",
            "concealment_probability": 0.5,
        }
    return base | changes


class FakeChat:
    """Stands in for the hosted model: replies with the given answers in turn and records each call."""

    def __init__(self, replies: list, cost: float = 0.004):
        self.replies, self.cost, self.calls = list(replies), cost, []

    def __call__(self, messages, schema, seed=42):
        self.calls.append({"messages": messages, "schema": schema, "seed": seed})
        reply = self.replies[(len(self.calls) - 1) % len(self.replies)]
        text = reply if isinstance(reply, str) else json.dumps(reply)
        return text, {"input_tokens": 1000, "output_tokens": 200, "cost": self.cost, "provider": "fake"}


@pytest.fixture
def make_config(tmp_path, monkeypatch):
    """Write a config file under tmp_path (data in tmp_path/data) and point RSS_CONFIG at it."""

    def make(**overrides) -> Path:
        raw = {
            "data_dir": str(tmp_path / "data"),
            "zones_dir": str(tmp_path / "zones"),
            "mode": "live",
            "cameras": [{"name": "cam1", "rtsp": "rtsp://${CAM_USER}@example.invalid/stream"}],
            "judge": {"enabled": True, "dry_run": True, "daily_budget_usd": 1.0},
            "alerts": {"enabled": True, "channel": "log", "max_per_day": 2},
            "review": {"host": "127.0.0.1", "port": 8765},
        } | overrides
        path = tmp_path / "config.yaml"
        path.write_text(yaml.safe_dump(raw))
        monkeypatch.setenv("RSS_CONFIG", str(path))
        return path

    return make


def write_video(
    path: Path, n_frames: int = 40, fps: int = 10, size: tuple[int, int] = (640, 360), seed: int = 0
) -> Path:
    """A video of random noise, so every frame is different and recognisable."""
    rng = np.random.default_rng(seed)
    w, h = size
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for _ in range(n_frames):
        out.write(rng.integers(0, 255, (h, w, 3), dtype=np.uint8))
    out.release()
    return path


# A synthetic shopper: one tracked person, 10 rows per second, built with the app's own table_row.
# Phases: hands at the sides; the right arm stretched out to a shelf (REACH); the hand brought back
# and held at the waist (MOVE_AT); hands at the sides again.
SHELF = {"shelf": [(600.0, 140.0), (720.0, 140.0), (720.0, 260.0), (600.0, 260.0)]}
REACH = (3.0, 5.0)
MOVE_AT = 6.0
FRAME_SIZE = (800, 500)


def shopper_rows(
    seconds: float = 20.0, fps: int = 10, track_id: int = 1, reach: bool = True, walk_px_per_s: float = 0.0
) -> list[dict]:
    from retail_shelf_sight.pipeline import tracking

    rows = []
    for n in range(int(seconds * fps)):
        t = n / fps
        dx = walk_px_per_s * t
        xy = [[450.0 + dx, 120.0]] * 17
        xy[5], xy[6] = [420.0 + dx, 160.0], [480.0 + dx, 160.0]  # shoulders
        xy[7], xy[8] = [415.0 + dx, 210.0], [485.0 + dx, 210.0]  # elbows
        xy[11], xy[12] = [435.0 + dx, 260.0], [465.0 + dx, 260.0]  # hips
        left, right = [415.0 + dx, 275.0], [485.0 + dx, 275.0]  # hands hanging at the sides
        if reach and REACH[0] <= t < REACH[1]:
            right = [620.0 + 30 * (t - REACH[0]), 200.0]  # arm out, moving along the shelf (which stays put)
        elif reach and REACH[1] <= t < MOVE_AT:
            right = [600.0 + dx, 220.0]  # on the way back, still far from the body
        elif reach and MOVE_AT <= t < MOVE_AT + 3:
            right = [455.0 + dx, 255.0]  # held at the waist
        xy[9], xy[10] = left, right
        box = [400.0 + dx, 100.0, 500.0 + dx, 400.0]
        rows.append(tracking.table_row(n, fps, track_id, box, xy, [0.9] * 17))
    return rows


def frames_for(rows: list[dict]) -> deque:
    """A JPEG per row: a plain background with the person's box filled in, so images have content."""
    w, h = FRAME_SIZE
    out = deque()
    for r in rows:
        img = np.full((h, w, 3), 90, np.uint8)
        cv2.rectangle(
            img, (int(r["box_x1"]), int(r["box_y1"])), (int(r["box_x2"]), int(r["box_y2"])), (40, 160, 220), -1
        )
        out.append((r["frame"], r["t"], cv2.imencode(".jpg", img)[1].tobytes()))
    return out


def grey(frame):
    """A stand-in face blur that turns frames flat grey, and counts how often it ran."""
    grey.calls += 1
    return np.full_like(frame, 128)


grey.calls = 0  # type: ignore[attr-defined]
