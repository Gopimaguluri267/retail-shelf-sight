"""Model files: where they live and how to fetch them. Nothing is committed to git; the two models
the app uses are downloaded on first use (or with `retail-shelf-sight fetch-models`) into the models
folder: `models/` in the folder the app runs from, or RSS_MODELS_DIR. Each file is checked against a
known SHA-256, so a changed, swapped or truncated file is never used.

- yolo26m-pose.pt: people and their keypoints (Ultralytics release assets, AGPL-3.0).
- face_detection_yunet_2023mar.onnx: YuNet face detector for the blur (OpenCV Zoo, MIT).
"""

import hashlib
import os
import shutil
import urllib.request
from pathlib import Path

POSE_MODEL = "yolo26m-pose.pt"
FACE_MODEL = "face_detection_yunet_2023mar.onnx"
FACE_MODEL_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
FACE_MODEL_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
POSE_MODEL_SHA256 = "2fbf16367022256a226035695c5c389384c6706e8bb8ab8fcd0e7976f05443c4"


def models_dir() -> Path:
    return Path(os.environ.get("RSS_MODELS_DIR") or "models")


def _check(path: Path, sha256: str) -> Path:
    if _sha256(path) != sha256:
        raise ValueError(f"{path} does not match the expected SHA-256; delete it to download it again")
    return path


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pose_model_path(directory: Path | None = None) -> Path:
    """The pose weights, downloaded from Ultralytics' release assets on first use."""
    path = (directory or models_dir()) / POSE_MODEL
    if not path.exists():
        from ultralytics.utils.downloads import attempt_download_asset

        path.parent.mkdir(parents=True, exist_ok=True)
        got = Path(attempt_download_asset(path))  # may instead point at a copy in Ultralytics' own weights folder
        if got.resolve() != path.resolve() and got.exists():
            shutil.copyfile(got, path)
        if not path.exists():
            raise FileNotFoundError(f"could not download {POSE_MODEL} to {path}")
    return _check(path, POSE_MODEL_SHA256)


def face_model_path(directory: Path | None = None) -> Path:
    """The YuNet face detector, downloaded on first use and checked against its SHA-256."""
    path = (directory or models_dir()) / FACE_MODEL
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        with urllib.request.urlopen(FACE_MODEL_URL, timeout=60) as r, tmp.open("wb") as f:
            shutil.copyfileobj(r, f)
        tmp.replace(path)
    return _check(path, FACE_MODEL_SHA256)


def fetch_all(directory: Path | None = None) -> list[Path]:
    """Download (or check) every model the app needs: `retail-shelf-sight fetch-models`, and `docker build`."""
    return [pose_model_path(directory), face_model_path(directory)]
