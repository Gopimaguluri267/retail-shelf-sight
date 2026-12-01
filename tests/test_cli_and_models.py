"""The command line (subcommands, start-up checks, restarting processes) and model files."""

import hashlib
import subprocess
import sys

import pytest

from conftest import PASSWORD
from retail_shelf_sight import cli, models

# --- command line ---


def test_every_subcommand_is_there():
    p = cli.parser()
    for argv in (
        ["run"],
        ["camera", "c"],
        ["review"],
        ["record"],
        ["process", "--once"],
        ["feed", "v.mp4", "c"],
        ["replay", "v.mp4", "--camera", "c"],
        ["clean-plate", "v.mp4", "c"],
        ["make-zones", "a.png", "b.png", "c"],
        ["fetch-models"],
    ):
        assert p.parse_args(argv).func.__name__.startswith("cmd_")


def test_replay_takes_a_camera_or_a_zone_file_not_both():
    with pytest.raises(SystemExit):
        cli.parser().parse_args(["replay", "v.mp4", "--camera", "c", "--zones", "z.yaml"])


def test_python_m_runs_the_cli():
    out = subprocess.run(
        [sys.executable, "-m", "retail_shelf_sight", "--help"], capture_output=True, text=True, check=True
    )
    assert "replay" in out.stdout


def test_run_refuses_to_start_without_a_review_password(make_config, monkeypatch):
    make_config()
    monkeypatch.delenv("REVIEW_PASSWORD", raising=False)
    with pytest.raises(SystemExit, match="REVIEW_PASSWORD"):
        cli.main(["run"])


def test_bad_config_is_a_clear_message(make_config, monkeypatch):
    make_config(mode="batch")
    monkeypatch.setenv("REVIEW_PASSWORD", PASSWORD)
    with pytest.raises(SystemExit, match="config: mode must be"):
        cli.main(["review"])


def test_restart_delay_grows_and_is_capped():
    assert [cli.restart_delay(n) for n in range(1, 9)] == [10, 20, 40, 80, 160, 300, 300, 300]


class FakeProc:
    def __init__(self, exits_after: int):
        self.polls, self.exits_after, self.terminated = 0, exits_after, False

    def poll(self):
        self.polls += 1
        self.returncode = 1 if self.polls > self.exits_after else None
        return self.returncode

    def terminate(self):
        self.terminated = True

    def wait(self, timeout=None):
        return 0


def test_a_crashed_process_is_restarted_and_others_keep_running(monkeypatch):
    monkeypatch.setattr(cli, "restart_delay", lambda fails: 0)
    started = []

    def start(cmd):
        p = FakeProc(exits_after=1 if cmd == ["camera", "bad"] else 10_000)
        started.append((cmd, p))
        return p

    loops = iter(range(12))
    cli.supervise([["review"], ["camera", "bad"]], poll_sec=0, start=start, stop=lambda: next(loops, None) is None)
    bad = [p for cmd, p in started if cmd == ["camera", "bad"]]
    good = [p for cmd, p in started if cmd == ["review"]]
    assert len(bad) >= 3 and len(good) == 1  # the review app was never restarted or stopped early
    assert good[0].terminated  # everything still running is stopped at the end


# --- model files ---


def test_a_changed_model_file_is_refused(tmp_path):
    (tmp_path / models.FACE_MODEL).write_bytes(b"not the real model")
    (tmp_path / models.POSE_MODEL).write_bytes(b"not the real model")
    with pytest.raises(ValueError, match="SHA-256"):
        models.face_model_path(tmp_path)
    with pytest.raises(ValueError, match="SHA-256"):
        models.pose_model_path(tmp_path)


def test_a_matching_model_file_is_used(tmp_path, monkeypatch):
    data = b"stand-in model"
    (tmp_path / models.FACE_MODEL).write_bytes(data)
    monkeypatch.setattr(models, "FACE_MODEL_SHA256", hashlib.sha256(data).hexdigest())
    assert models.face_model_path(tmp_path) == tmp_path / models.FACE_MODEL


def test_models_folder_can_be_moved(monkeypatch, tmp_path):
    monkeypatch.setenv("RSS_MODELS_DIR", str(tmp_path))
    assert models.models_dir() == tmp_path
