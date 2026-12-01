"""An empty-store image of a camera to mark shelves on (see make_zones.py). Marking a single frame
traces shoppers into the zones, and a busy camera may have no frame free of people in front of
shelves. Each pixel is the median of the frames where no detected person covers it, so people who
move away are removed; pixels a person covered in every frame keep the plain median. Use a few
minutes of video with people moving around rather than standing still.
"""

from pathlib import Path

import cv2
import numpy as np

from ..pipeline import pose

N_FRAMES = 150
BOX_PAD = 0.15  # grow each person box by this fraction, so hair, bags and arms are masked too


def run(video: Path, camera: str, out_dir: Path = Path("data/zones")) -> Path:
    """Writes <out_dir>/<camera>_clean_plate.png (kept out of git: it shows the store)."""
    model = pose.load_pose_model()
    device = pose.default_device()
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open {video}")
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames, masks = [], []
    for f in np.linspace(0, max(n - 1, 0), N_FRAMES).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
        ok, img = cap.read()
        if not ok:
            continue
        h, w = img.shape[:2]
        covered = np.zeros((h, w), dtype=bool)
        for x1, y1, x2, y2 in model.predict(img, classes=[0], conf=0.2, verbose=False, device=device)[
            0
        ].boxes.xyxy.tolist():
            px, py = (x2 - x1) * BOX_PAD, (y2 - y1) * BOX_PAD
            covered[max(0, int(y1 - py)) : int(y2 + py), max(0, int(x1 - px)) : int(x2 + px)] = True
        frames.append(img)
        masks.append(covered)
    cap.release()
    if len(frames) < 10:
        raise ValueError(f"only {len(frames)} frames could be read from {video}; need at least 10")

    stack = np.stack(frames).astype(np.float32)
    stack[np.stack(masks)] = np.nan
    plate = np.nanmedian(stack, axis=0)  # all-NaN pixels warn and stay NaN; filled below
    never_clear = np.isnan(plate).any(axis=2)
    plate[never_clear] = np.median(np.stack(frames), axis=0)[never_clear]

    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{camera}_clean_plate.png"
    if not cv2.imwrite(str(out), plate.astype(np.uint8)):
        raise OSError(f"could not write {out}")
    print(f"{len(frames)} frames, person-free for every pixel except {100 * never_clear.mean():.2f}% of the image")
    print(f"wrote {out}: check by eye that no one is left in front of the shelves")
    return out
