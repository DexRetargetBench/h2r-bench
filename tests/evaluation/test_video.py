"""Video clock, actual body poses and failure isolation from physical evaluation."""

import json
import os
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from h2r_bench.evaluation.recording import Recording
from h2r_bench.evaluation.visualization import video
from h2r_bench.evaluation.visualization.video_config import resolve_video_config


def test_physical_clock_and_failed_prefix_are_not_stretched():
    # Recording-grid rollouts play every recorded frame once.
    np.testing.assert_array_equal(video.frame_indices([0, 4, 8, 12], 1 / 120, 30), [0, 1, 2, 3])
    # A grid finer than the video rate is sampled; a failure prefix keeps its last state.
    np.testing.assert_array_equal(video.frame_indices(np.arange(13), 1 / 120, 30), [0, 4, 8, 12])
    np.testing.assert_array_equal(video.frame_indices(np.arange(7), 1 / 120, 30), [0, 4, 6])
    np.testing.assert_array_equal(video.frame_indices([0], 1 / 120, 30), [0])
    # A nonintegral rendering ratio picks preceding physical states, never a future state.
    np.testing.assert_array_equal(video.frame_indices(np.arange(13), 1 / 120, 50), [0, 2, 4, 7, 9, 12])


@pytest.mark.parametrize("config", [{"width": 1279}, {"unknown": 1}, {"camera": {"lookat": [0, 1]}},
    {"appearance": {"texture": "guess"}}, {"references": {"object": {"enabled": "object"}}},
    {"references": {"human_hand": {"sides": ["left", "left"]}}}])
def test_invalid_video_config_is_rejected(config):
    with pytest.raises(ValueError, match="video"):
        resolve_video_config(config)


def test_video_scene_uses_recorded_parts_and_never_steps(recording_paths, monkeypatch):
    mujoco = pytest.importorskip("mujoco")

    def forbidden(*args):
        pytest.fail("Video rendering must not integrate or recompute dynamics")

    monkeypatch.setattr(mujoco, "mj_step", forbidden)
    monkeypatch.setattr(mujoco, "mj_forward", forbidden)
    recording = Recording(*recording_paths)
    scene = video.VideoScene(recording, resolve_video_config())
    arrays, _, _ = recording.load_seed(11)
    saved = arrays["robot_q"].copy()
    camera = dict(scene.camera_config)
    scene.update(arrays, 2)
    np.testing.assert_array_equal(scene.data.qpos[scene.q_indices], saved[2])
    for geom, part in scene.object_geoms.items():
        np.testing.assert_allclose(scene.data.geom_xpos[geom], arrays[f"object_{part}_pose"][2, :3])
    scene.update(arrays, 0)
    assert scene.camera_config == camera
    np.testing.assert_array_equal(arrays["robot_q"], saved)


def test_video_failures_never_fail_evaluation(tmp_path, monkeypatch):
    original = '{"status": "finished", "episodes": {}}'
    (tmp_path / "run.json").write_text(original)
    monkeypatch.setattr(video.subprocess, "run", lambda *args, **kw: SimpleNamespace(returncode=-11))
    video.automatic_video(tmp_path)
    assert (tmp_path / "run.json").read_text() == original
    assert json.loads((tmp_path / "video.json").read_text())["status"] == "error"

    def unwritable(*args, **kwargs):
        raise OSError("read-only output")

    monkeypatch.setattr(video.OmegaConf, "save", unwritable)
    monkeypatch.setattr(video, "write_json", unwritable)
    (tmp_path / "unwritable").mkdir()
    video.automatic_video(tmp_path / "unwritable", {"enabled": True})


requires_encoding = pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("ffprobe") or os.environ.get("MUJOCO_GL") not in ("egl", "osmesa"),
    reason="Requires FFmpeg and an explicitly selected headless GL backend")


@requires_encoding
def test_encoded_complete_and_failed_prefixes(recording_paths):
    run, task = recording_paths
    original = {p: p.read_bytes() for p in run.rglob("*") if p.is_file()}
    config = resolve_video_config({"width": 320, "height": 240})
    output = run.parent / "export"
    summary = video.render_videos(run, config, task, output=output)
    for seed, count in ((11, 18), (23, 17)):  # Every recorded 20 Hz frame plus a 0.75 s hold.
        info = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height,r_frame_rate,nb_frames", "-of", "json",
            str(output / f"seed-{seed}/video.mp4")]))["streams"][0]
        assert (info["width"], info["height"], info["r_frame_rate"], int(info["nb_frames"])) == (320, 240, "20/1", count)
    assert summary["episodes"]["seed-31"]["status"] == "no_physical_frames"
    assert not (output / "seed-31/video.mp4").exists()
    assert not (run / "video.json").exists()
    assert all(p.read_bytes() == content for p, content in original.items())
    exported = {p: p.read_bytes() for p in output.rglob("*") if p.is_file()}
    with pytest.raises(FileExistsError):
        video.render_videos(run, config, task, output=output)
    assert all(p.read_bytes() == content for p, content in exported.items())


@requires_encoding
def test_run_attachment_gains_seeds_only_under_the_same_settings(recording_paths):
    run, task = recording_paths
    config = resolve_video_config({"width": 320, "height": 240})
    video.render_videos(run, config, task, seeds=[11])
    first = (run / "seed-11/video.mp4").read_bytes()
    with pytest.raises(FileExistsError, match="already exists"):
        video.render_videos(run, config, task, seeds=[11])
    with pytest.raises(FileExistsError, match="different video configuration"):
        video.render_videos(run, {**config, "width": 640}, task, seeds=[23])
    summary = video.render_videos(run, config, task, seeds=[23])
    assert summary["status"] == "complete" and set(summary["episodes"]) == {"seed-11", "seed-23"}
    assert {name.split("/")[0] for name in summary["source"]["files"]} == {"run.json", "seed-11", "seed-23"}
    assert json.loads((run / "video.json").read_text()) == summary
    assert (run / "seed-11/video.mp4").read_bytes() == first and (run / "seed-23/video.mp4").is_file()
    manifest = json.loads((run / "run.json").read_text())
    (run / "run.json").write_text(json.dumps({**manifest, "note": "changed"}))
    with pytest.raises(ValueError, match="different run"):
        video.render_videos(run, config, task, seeds=[31])
