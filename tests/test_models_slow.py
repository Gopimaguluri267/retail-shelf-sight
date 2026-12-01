"""With the real models (downloaded on first use; run with `pytest -m slow`), on the two sample
photos that ship with Ultralytics, so no footage of real shoppers is needed."""

import cv2
import numpy as np
import pytest
from ultralytics.utils import ASSETS

from retail_shelf_sight.offline import replay
from retail_shelf_sight.pipeline import face_blur, pose

pytestmark = pytest.mark.slow

NOSE, NOSE_CONF = 0, 0.5


@pytest.fixture(scope="module")
def models():
    return pose.load_pose_model(), face_blur.load_face_detector()


@pytest.mark.parametrize("photo", ["zidane.jpg", "bus.jpg"])
def test_every_visible_face_is_pixelated(models, photo):
    model, faces = models
    img = cv2.imread(str(ASSETS / photo))
    out = face_blur.blur_heads(img, model, faces, "cpu")
    people = model.predict(img, verbose=False, device="cpu")[0]
    noses = [
        (int(kp[NOSE][0]), int(kp[NOSE][1]))
        for kp, c in zip(people.keypoints.xy.tolist(), people.keypoints.conf.tolist(), strict=True)
        if c[NOSE] >= NOSE_CONF
    ]
    assert noses, "the photo should have people facing the camera"
    for x, y in noses:
        r = 12
        before, after = img[y - r : y + r, x - r : x + r].astype(int), out[y - r : y + r, x - r : x + r].astype(int)
        assert (np.abs(after - before).max(axis=2) > 10).mean() > 0.5, f"face at {(x, y)} in {photo} not blurred"
    changed = (np.abs(out.astype(int) - img.astype(int)).max(axis=2) > 10).mean()
    assert changed < 0.5, "the blur should cover heads, not the whole picture"


def test_replay_runs_end_to_end(tmp_path):
    """Tracking, trigger and the review page on a short video of a still photo: people are tracked,
    nobody reaches, so there are no clips and nothing is sent."""
    img = cv2.imread(str(ASSETS / "bus.jpg"))
    video = tmp_path / "bus.mp4"
    out = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10, (img.shape[1], img.shape[0]))
    for _ in range(30):
        out.write(img)
    out.release()
    page = replay.run(video, zones=None, out=tmp_path / "out")
    table = __import__("pandas").read_pickle(tmp_path / "out" / "table.pkl")
    assert table.track_id.nunique() >= 3 and page.exists()
    assert (tmp_path / "out" / "clips.json").read_text().strip() == "[]"
