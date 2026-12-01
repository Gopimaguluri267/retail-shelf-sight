"""App settings: one YAML file (configs/config.yaml, or the file in RSS_CONFIG), with secrets from
environment variables written as ${NAME} in it. See configs/config.example.yaml. Relative paths are
relative to the folder the app runs from. RSS_DATA_DIR and RSS_REVIEW_HOST override data_dir and
review.host (the Docker image sets both)."""

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from ..pipeline.zones import Zones, load_camera_zones, scale_zones

DEFAULT_CONFIG = Path("configs/config.yaml")


def _expand(value):
    """Replace ${NAME} with the environment variable NAME. A missing one is an error, not an empty string."""
    if isinstance(value, str):

        def sub(m):
            if m.group(1) not in os.environ:
                raise KeyError(f"environment variable {m.group(1)} is not set (used in the config)")
            return os.environ[m.group(1)]

        return re.sub(r"\$\{(\w+)\}", sub, value)
    if isinstance(value, list):
        return [_expand(v) for v in value]
    if isinstance(value, dict):
        return {k: _expand(v) for k, v in value.items()}
    return value


@dataclass
class Camera:
    name: str
    rtsp: str = ""
    zones: str | None = None
    zones_size: tuple[int, int] | None = None
    enabled: bool = True


@dataclass
class Config:
    data_dir: Path
    cameras: list[Camera]
    mode: str = "live"  # live: track streams continuously (live.py); segments: record 5-min files, then process (recorder.py, worker.py)
    recorder: dict = field(default_factory=dict)
    worker: dict = field(default_factory=dict)
    judge: dict = field(default_factory=dict)
    alerts: dict = field(default_factory=dict)
    audit: dict = field(default_factory=dict)
    review: dict = field(default_factory=dict)
    retention: dict = field(default_factory=dict)
    zones_dir: Path = Path("configs/cameras")

    def camera_zones(self, cam: Camera, frame_w: int, frame_h: int) -> Zones | None:
        """The camera's shelf zones in the pixels of its frames, or None (arm-reach trigger)."""
        if not cam.zones:
            return None
        zones = load_camera_zones(self.zones_dir, cam.zones)
        if zones is None:
            raise FileNotFoundError(f"camera {cam.name}: no zone file {self.zones_dir / (cam.zones + '.yaml')}")
        return scale_zones(zones, cam.zones_size, frame_w, frame_h) if cam.zones_size else zones

    def camera(self, name: str) -> Camera:
        for c in self.cameras:
            if c.name == name:
                return c
        raise KeyError(
            f"no camera named {name!r} in the config (cameras: {', '.join(c.name for c in self.cameras) or 'none'})"
        )

    @property
    def segments_dir(self) -> Path:
        return self.data_dir / "segments"

    @property
    def clips_dir(self) -> Path:
        return self.data_dir / "clips"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "app.sqlite"


def load(path: str | Path | None = None, expand_secrets: bool = True) -> Config:
    path = Path(path or os.environ.get("RSS_CONFIG") or DEFAULT_CONFIG)
    if not path.exists():
        raise FileNotFoundError(
            f"no config at {path}: copy configs/config.example.yaml to configs/config.yaml, or set RSS_CONFIG"
        )
    raw = yaml.safe_load(path.read_text()) or {}
    cams = []
    for c in raw.get("cameras", []):
        c = dict(c)
        if expand_secrets and c.get("enabled", True):
            c["rtsp"] = _expand(c.get("rtsp", ""))
        if c.get("zones_size"):
            c["zones_size"] = tuple(c["zones_size"])
        cams.append(Camera(**c))
    data_dir = Path(os.environ.get("RSS_DATA_DIR") or raw.get("data_dir", "data/live"))
    cfg = Config(
        data_dir=data_dir,
        cameras=cams,
        mode=raw.get("mode", "live"),
        zones_dir=Path(raw.get("zones_dir", "configs/cameras")),
        **{k: raw.get(k) or {} for k in SECTIONS},
    )
    if os.environ.get("RSS_REVIEW_HOST"):
        cfg.review["host"] = os.environ["RSS_REVIEW_HOST"]
    validate(cfg, raw)
    return cfg


SECTIONS = ("recorder", "worker", "judge", "alerts", "audit", "review", "retention")
MODES = ("live", "segments")


def validate(cfg: Config, raw: dict) -> None:
    """Catch config mistakes at start-up rather than hours into a run."""
    unknown = set(raw) - {"data_dir", "mode", "cameras", "zones_dir", *SECTIONS}
    if unknown:
        raise ValueError(f"unknown config sections: {', '.join(sorted(unknown))}")
    if cfg.mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, not {cfg.mode!r}")
    names = [c.name for c in cfg.cameras]
    if len(names) != len(set(names)):
        raise ValueError("camera names must be unique")
    for c in cfg.cameras:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", c.name):
            raise ValueError(f"camera name {c.name!r}: use letters, digits, - and _ only (it is used in file names)")
        if c.zones and not c.zones_size:
            raise ValueError(
                f"camera {c.name}: zones_size (the size of the image the zones were drawn on) is required with zones"
            )
    if cfg.judge.get("daily_budget_usd", 5.0) < 0:
        raise ValueError("judge.daily_budget_usd must not be negative")
