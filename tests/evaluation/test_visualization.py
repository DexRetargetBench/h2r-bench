import json

import numpy as np
import pytest

from h2r_bench.evaluation.recording import Recording
from h2r_bench.evaluation.visualization.viser import EvaluationViewer
from h2r_io.files import write_json


def test_task_override_and_identity(recording_paths):
    run, task = recording_paths
    with pytest.raises(FileNotFoundError, match="local path"):
        Recording(run)
    Recording(run, task)
    manifest = json.loads((run / "run.json").read_text())
    manifest["task_id"] = "another task"
    write_json(run / "run.json", manifest)
    with pytest.raises(ValueError, match="identities"):
        Recording(run, task)


def test_reference_uses_physical_time_and_named_parts(recording_paths):
    recording = Recording(*recording_paths)
    parts, hands, source = recording.sample_reference(.05)
    assert source == 45.5
    np.testing.assert_allclose(parts["top"][0], [1, 1, 1])
    np.testing.assert_allclose(parts["top"][1], [np.cos(np.pi / 8), 0, 0, np.sin(np.pi / 8)])
    np.testing.assert_array_equal(parts["bottom"][1], [1, 0, 0, 0])
    np.testing.assert_allclose(hands["left"], recording.reference["left_vertices_m"][0] + .5)


def test_recording_uses_the_run_clock_and_only_participating_hands(tmp_path, synthetic_task):
    from h2r_bench.evaluation.task import load_task

    task = synthetic_task(
        tmp_path / "task", scene="<mujoco/>", part_order=["box"], sides=["right"], reference_hz=10., timestep_s=.05,
        objects={"box": {"root": {"part": "box", "body": "object_box", "joint": "object_box_free", "motion": "free"},
                         "parts": {"box": "object_box"}, "joints": {}}},
        arrays=dict(time_s=np.array([0, .1]), part_pos_m=np.zeros((2, 1, 3)),
                    part_quat_wxyz=np.tile([1., 0, 0, 0], (2, 1, 1))),
        semantics={"joint_names": [], "joint_units": [], "body_names": [], "hands": {"right": {}}})
    _, nominal = load_task(task)
    assert (nominal["dt_s"], nominal["end_tick"]) == (.05, 2)
    run = tmp_path / "run"
    run.mkdir()
    # Evaluated with the physics step overridden to 40 Hz and recorded at 20 Hz.
    write_json(run / "run.json", {"format": "h2r-rollout-v2", "task_id": nominal["task_id"], "task_path": str(task),
        "simulator": "mujoco", "seeds": [0], "dt_s": .025, "end_tick": 4, "record_hz": 20, "record_stride_ticks": 2,
        "episodes": {"seed-0": {"reason": "target_end", "last_valid_tick": 4, "last_recorded_tick": 4}}})
    (run / "seed-0").mkdir()
    pose = np.tile([0., 0, 0, 1, 0, 0, 0], (3, 1))
    np.savez(run / "seed-0/physical.npz", tick=np.array([0, 2, 4]), physics_time_s=np.array([0, .05, .1]),
             robot_q=np.empty((3, 0)), object_box_pose=pose)
    recording = Recording(run)
    assert (recording.task["dt_s"], recording.task["end_tick"], recording.frame_hz) == (.025, 4, 20)
    arrays, _, _ = recording.load_seed(0)
    np.testing.assert_allclose(arrays["time_s"], [0, .05, .1])
    _, hands, _ = recording.sample_reference(.05)
    assert set(hands) == {"right"}


def test_seeds_load_interrupted_prefixes_and_follow_the_recording_grid(recording_paths):
    recording = Recording(*recording_paths)
    arrays, result, _ = recording.load_seed(23)
    assert arrays["tick"].tolist() == [0, 1] and result is None
    arrays, result, _ = recording.load_seed(31)
    assert len(arrays["tick"]) == 0 and result["reason"] == "invalid_initialization"
    with np.load(recording.path / "seed-11/physical.npz") as data:
        arrays = {key: data[key] for key in data.files}
    arrays["tick"] = np.array([0, 2, 4])
    np.savez(recording.path / "seed-11/physical.npz", **arrays)
    with pytest.raises(ValueError, match="recording grid"):
        recording.load_seed(11)


def test_viewer_replays_named_joints_and_actual_objects_without_physics(recording_paths, monkeypatch):
    mujoco = pytest.importorskip("mujoco")
    viser = pytest.importorskip("viser")

    def forbidden(*args):
        pytest.fail("Playback must never step or recompute dynamics")

    monkeypatch.setattr(mujoco, "mj_step", forbidden)
    monkeypatch.setattr(mujoco, "mj_forward", forbidden)
    server = viser.ViserServer(host="127.0.0.1", port=0)
    try:
        recording = Recording(*recording_paths)
        viewer = EvaluationViewer(server, recording)
        viewer.seek(2)
        body = viewer.scene.model.body("hand").id
        np.testing.assert_allclose(viewer.scene.robot_frames[body].position, [2.4, 0, .2])
        np.testing.assert_array_equal(viewer.scene.object_frames["top"].position, [3, 4, 5])
        np.testing.assert_array_equal(viewer.scene.target_frames["top"].position, [2, 2, 2])
        assert viewer.scene.data.time == 0
        viewer.seed.value = "seed-31"
        viewer.select_seed()
        assert viewer.play.disabled and not viewer.scene.robot.visible
    finally:
        server.stop()
