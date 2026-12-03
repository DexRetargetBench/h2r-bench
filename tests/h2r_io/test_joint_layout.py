from types import SimpleNamespace

import numpy as np
import pytest

from h2r_io import joint_layout
from h2r_io.method_rollout import CONDITIONS, load_method_rollout, write_method_rollout

SEMANTICS = {"joint_names": ["left_wrist_joint", "left_finger", "base_x"], "joint_units": ["pose_wxyz", "rad", "m"]}


def test_a_pose_joint_takes_seven_position_and_six_velocity_columns():
    layout = joint_layout(SEMANTICS)
    assert list(layout) == SEMANTICS["joint_names"]
    assert [(q.start, q.stop, v.start, v.stop) for q, v in layout.values()] == [(0, 7, 0, 6), (7, 8, 6, 7), (8, 9, 7, 8)]
    with pytest.raises(ValueError):
        joint_layout({"joint_names": ["a", "b"], "joint_units": ["m"]})


def test_a_self_reported_rollout_stores_the_pose_and_checks_its_quaternion(tmp_path):
    task = SimpleNamespace(task_id="task", demo=SimpleNamespace(demo_id="demo"),
                           robot=SimpleNamespace(robot_id="robot", semantics=SEMANTICS),
                           object_binding={"roots": {"box": {}}, "joints": {}})
    robot_q = np.zeros((3, 9))
    robot_q[:, 3] = 1  # Unit quaternions in the pose columns.
    states = {"time_s": np.array([0, .01, .02]), "robot_q": robot_q,
              "object_root_poses": np.tile([0., 0, 0, 1, 0, 0, 0], (3, 1, 1)), "object_q": np.zeros((3, 0))}
    options = dict(method="toy", controller={}, training_seed=1, criteria="none", conditions=CONDITIONS,
                   simulator={"name": "toy", "version": "1", "physics_dt_s": .01, "control_dt_s": .01,
                              "device": "cpu", "deterministic": True},)
    verdict = {"success": None, "reason": None, "ended_at_s": None, "metrics": {}}
    package = write_method_rollout(tmp_path / "ok", task, episodes=[{"states": states, "verdict": verdict}], **options)
    assert load_method_rollout(package, task)[1][0]["robot_q"].shape == (3, 9)
    with pytest.raises(ValueError, match="robot_q"):
        write_method_rollout(tmp_path / "narrow", task, episodes=[{"states": {**states, "robot_q": robot_q[:, :3]},
                                                                   "verdict": verdict}], **options)
    robot_q[1, 3] = 2
    with pytest.raises(ValueError, match="Pose joint quaternions"):
        write_method_rollout(tmp_path / "bad", task, episodes=[{"states": states, "verdict": verdict}], **options)
