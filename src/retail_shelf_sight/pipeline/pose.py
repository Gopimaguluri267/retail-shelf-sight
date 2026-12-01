"""The pose model: yolo26m-pose finds people and their 17 keypoints (tracking.py adds IDs).
The medium model keeps keypoints steadier across frames than the small one, which matters more for
the hand-movement triggers than raw speed."""

from pathlib import Path

import torch
from ultralytics import YOLO

from ..models import pose_model_path

# COCO-17 keypoint indices used by the triggers
LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_ELBOW, RIGHT_ELBOW = 5, 6, 7, 8
LEFT_WRIST, RIGHT_WRIST, LEFT_HIP, RIGHT_HIP = 9, 10, 11, 12


def default_device() -> str:
    if torch.cuda.is_available():  # NVIDIA GPU server
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_pose_model(models_dir: Path | None = None) -> YOLO:
    """The pose model, downloaded into the models folder on first use."""
    return YOLO(str(pose_model_path(models_dir)))
