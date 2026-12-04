import numpy as np
import pytest

import h2r_io
from h2r_io.method_rollout import CONDITIONS, load_method_rollout, state_names, write_method_rollout

SIMULATOR = {"name": "toy", "version": "1", "physics_dt_s": .01, "control_dt_s": .05, "device": "cpu",
             "deterministic": True}
VERDICT = {"success": True, "reason": None, "ended_at_s": None, "metrics": {"object_error_m": .01}}


def states(task, time):
    names = state_names(task)
    roots = np.tile([0., 0, 0, 1, 0, 0, 0], (len(time), len(names["object_roots"]), 1))
    return {"time_s": np.asarray(time, dtype=float), "robot_q": np.zeros((len(time), len(names["joint_names"]))),
            "object_root_poses": roots, "object_q": np.zeros((len(time), len(names["object_joints"])))}


def write(path, task, episode_states, **changes):
    options = dict(method="toy", controller={"checkpoint": "model.pt", "sha256": "abc"}, training_seed=1,
                   simulator=SIMULATOR, conditions=CONDITIONS, criteria="object within 1 cm",
                   episodes=[{"states": episode_states, "verdict": VERDICT}])
    return write_method_rollout(path, task, **{**options, **changes})


def test_package_round_trip_binds_the_task_and_its_files(suite, tmp_path):
    first, other = (case.load() for case in h2r_io.load_suite(suite).cases)
    assert state_names(first) == {"joint_names": [], "object_roots": ["box"], "object_joints": ["lid"]}
    package = write(tmp_path / "package", first, states(first, [0, .01, .02]))
    manifest, episodes = load_method_rollout(package, first)
    assert manifest["binding"] == {"demo_id": first.demo.demo_id, "robot_id": first.robot.robot_id, "method": "toy",
                                   "controller": {"checkpoint": "model.pt", "sha256": "abc"}}
    assert manifest["episodes"][0]["verdict"] == VERDICT and manifest["conditions"] == CONDITIONS
    assert episodes[0]["time_s"].tolist() == [0, .01, .02] and episodes[0]["object_root_poses"].shape == (3, 1, 7)
    with pytest.raises(ValueError, match="another task"):
        load_method_rollout(package, other)
    file = package / "episode-0/states.npz"
    np.savez_compressed(file, **{**episodes[0], "object_q": np.ones((3, 1))})
    with pytest.raises(ValueError, match="Missing or changed file"):
        load_method_rollout(package, first)


@pytest.mark.parametrize("change, message", [
    (lambda s: s.update(time_s=np.array([0, .02, .01])), "increase strictly"),
    (lambda s: s.update(time_s=np.array([.01, .02, .03])), "start at 0"),
    (lambda s: s.update(robot_q=np.zeros((3, 2))), "robot_q"),
    (lambda s: s["object_root_poses"].__setitem__((1, 0, 3), 2.), "unit length"),
    (lambda s: s["object_q"].__setitem__((2, 0), np.nan), "object_q"),
])
def test_invalid_states_are_not_written(suite, tmp_path, change, message):
    task = h2r_io.load_suite(suite).cases[0].load()
    value = states(task, [0, .01, .02])
    change(value)
    with pytest.raises(ValueError, match=message):
        write(tmp_path / "package", task, value)
    assert not (tmp_path / "package").exists()


def test_manifest_requires_the_declared_fields(suite, tmp_path):
    task = h2r_io.load_suite(suite).cases[0].load()
    value = states(task, [0, .01])
    for changes in ({"simulator": {**SIMULATOR, "physics_dt_s": 0}}, {"conditions": {"assistance": "none"}},
                    {"criteria": ""}, {"episodes": [{"states": value, "verdict": {"success": True}}]}):
        with pytest.raises(ValueError):
            write(tmp_path / "package", task, value, **changes)
