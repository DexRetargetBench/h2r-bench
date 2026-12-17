"""Evaluating a robot whose arm is a pose joint: a free joint commanded by its world pose (vw_free).

A synthetic task: a free box with a hinged lid, and a hand whose carriage hangs on a free joint `wrist` with one
hinged finger. The finger has a position servo; UniSim's floating-root servo drives the wrist.
"""

import json
import os
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from h2r_io.files import content_hash
from h2r_bench.evaluation.randomization import Samples, default_dr, resolve_disturbance, resolve_dr
from h2r_bench.evaluation.recording import read_record_arrays

mujoco = pytest.importorskip("mujoco")
pytest.importorskip("unisim")

GAINS = {"kp_translation": 300.0, "kd_translation": 40.0, "kp_rotation": 20.0, "kd_rotation": 2.0}
HOME = [1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0]


@pytest.fixture
def pose_task(tmp_path):
    from h2r_bench.preprocess.scene import compiled_parameters as base_parameters
    from h2r_bench.robots.model import compiled_parameters

    path = tmp_path / "task"
    path.mkdir()
    (path / "scene.xml").write_text('''<mujoco><compiler angle="radian"/><option timestep="0.008333333333333333"/>
      <worldbody><geom name="table" type="plane" size="1 1 .1"/>
      <body name="object_bottom" pos="0 0 1"><freejoint name="object_bottom_free"/>
        <inertial pos="0 0 0" mass="1" diaginertia=".02 .03 .04"/>
        <geom name="bottom" type="box" size=".1 .1 .1"/>
        <body name="object_top" pos="0 0 .2"><joint name="object_hinge" axis="0 1 0"/>
          <inertial pos="0 0 .05" mass=".3" diaginertia=".01 .01 .01"/>
          <geom name="top" type="box" size=".05 .05 .1"/></body></body>
      <body name="carriage" pos="1 0 1" gravcomp="1"><joint name="wrist" type="free"/>
        <inertial pos="0 0 0" mass="1" diaginertia=".05 .05 .05"/>
        <body name="robot" gravcomp="1"><geom name="robot_geom" type="sphere" size=".03" mass=".2"/>
          <body name="finger_body" pos="0 0 .1" gravcomp="1"><joint name="finger" axis="0 1 0" damping=".1" armature=".01"/>
            <geom name="finger_geom" type="box" size=".01 .01 .1" mass=".1"/></body></body></body></worldbody>
      <actuator><position name="finger_drive" joint="finger" kp="10" kv="1" ctrlrange="-1 1" forcerange="-2 2"/></actuator>
      <keyframe><key name="reference_initial"/></keyframe></mujoco>''')
    model = mujoco.MjModel.from_xml_path(str(path / "scene.xml"))
    semantics = {"arm": "fixture", "hand": "fixture", "joint_names": ["wrist", "finger"],
                 "joint_units": ["pose_wxyz", "rad"], "joint_groups": {},
                 "actuator_names": ["finger_drive"], "actuator_joint_names": ["finger"],
                 "body_names": ["carriage", "robot", "finger_body"],
                 "hands": {"right": {"wrist_body": "robot", "wrist_frame_in_body": [0, 0, 0, 1, 0, 0, 0],
                                     "arm": {"joints": ["wrist"], "control": "pose"},
                                     "fingers": {"joints": ["finger"], "control": "position"}}},
                 "pose_servos": {"wrist": {"body": "carriage", **GAINS}}}
    task = {"task_id": "pose-task", "demo_id": "demo", "robot_id": "robot", "dataset": "synthetic",
            "profile": "clip", "robot_name": "synthetic", "hand_sides": ["right"], "semantics": semantics,
            "scene": "scene.xml", "demo": str(tmp_path / "demo"), "dt_s": 1 / 120, "end_tick": 120,
            "object": {"roots": {"bottom": {"body": "object_bottom", "joint": "object_bottom_free"}},
                       "parts": {"bottom": "object_bottom", "top": "object_top"}, "scoring_parts": ["bottom", "top"],
                       "surface_geoms": {"bottom": ["bottom_visual"], "top": ["top_visual"]},
                       "joints": {"hinge": "object_hinge"}, "reference_joint_keys": {"hinge": "joint_hinge_rad"}},
            "environment": {},
            "initialization": {"robot": "method_proposal", "velocity": "zero",
                               "object_roots": {"bottom": [0, 0, 1, 1, 0, 0, 0]}, "object_joints": {"hinge": 0}},
            "observation": {"contacts": False, "bodies": ["carriage", "robot", "finger_body", "object_bottom",
                                                          "object_top"],
                            "quaternion": "wxyz", "body_velocity": "world_at_body_origin"}}
    structure = {"bodies": {"bottom": {}, "top": {}}, "roots": ["bottom"],
                 "joints": {"hinge": {"parent": "bottom", "child": "top"}}}
    (path / "compiled.json").write_text(json.dumps({"robot": compiled_parameters(model, semantics),
                                                   "base_scene": base_parameters(model, structure)}))
    return path, task


def episodes(path, task, output, backend="mujoco", mode="sim", settings=None, seeds=(11, 23), mjwarp_capacity=None):
    from h2r_bench.evaluation.episode import Episodes

    config = {"mode": mode, "backend": backend, "workers": 0,
              "dr": resolve_dr(settings or default_dr(), mode, backend), "record_hz": 30,
              "initialization": {"max_penetration_m": .001}, "disturbance": resolve_disturbance({"enabled": False}, mode),
              "mjwarp_capacity": mjwarp_capacity}
    return Episodes(path, task, backend, seeds, output, evaluation_config=config)


def start(e, initial):
    initial = initial if isinstance(initial, list) else [initial] * len(e.ids)
    return e.start({"type": "start", "task_id": "pose-task",
                    "binding": {"demo_id": "demo", "robot_id": "robot", "method": "test", "controller": "test"},
                    "requirements": {"bodies": ["robot"], "contacts": False, "control_dt_s": 1 / 30},
                    "initial_robot": dict(zip(e.ids, initial))})


def run(e, frames, targets):
    """Command fixed targets (one per episode) until every episode ends; returns the frames seen."""
    seen = [frames]
    while not frames["done"]:
        frames = e.step({"type": "step", "commands": {
            f["episode_id"]: {"tick": f["tick"], "joint_targets": targets[e.ids.index(f["episode_id"])]}
            for f in frames["episodes"] if not f["done"]}})
        seen.append(frames)
    return seen


@pytest.mark.parametrize("backend", ["mujoco", "mjwarp"])
def test_a_pose_target_moves_the_wrist_to_its_world_pose(pose_task, tmp_path, backend):
    if backend == "mjwarp" and not os.environ.get("H2R_TEST_GPU"):
        pytest.skip("set H2R_TEST_GPU=1 for GPU batch checks")
    path, task = pose_task
    e = episodes(path, task, tmp_path / "run", backend)
    try:
        hello = e.hello()
        assert hello["joint_units"] == ["pose_wxyz", "rad"] and hello["joint_controls"] == ["pose", "position"]
        assert hello["joint_command_delay_s"] == [0, 0]  # One value per joint, including the seven-column pose.
        assert hello["ctrl_range"][0] is None and hello["ctrl_limited"] == [False, True]
        unnormalized = [*HOME[:3], 1.0005, 0.0, 0.0, 0.0]  # Within the tolerance: used normalized.
        first = start(e, {"wrist": unnormalized, "finger": .2})
        frame = first["episodes"][0]
        assert frame["effective_target"] == pytest.approx([*HOME, .2])
        assert len(frame["robot_q"]) == 8 and len(frame["robot_dq"]) == len(frame["actuator_force"]) == 7
        np.testing.assert_allclose(frame["robot_q"][:7], HOME, atol=1e-6)
        assert frame["actuator_force"][:6] == [0.0] * 6  # No solve yet.
        goal = Rotation.from_rotvec([0, 0, 2.5])
        target = {"wrist": [1.1, -.05, 1.02, *goal.as_quat(scalar_first=True)], "finger": .3}
        seen = run(e, first, [target] * 2)
    finally:
        e.close()
    assert all(r["reason"] == "target_end" for r in e.results), e.results
    second = seen[1]["episodes"][0]
    force = np.array(second["actuator_force"][:6])
    # The last solve's servo output: a world force towards the target and a body-frame torque about +z.
    assert force[0] > 0 and force[1] < 0 and force[5] > 0
    record = read_record_arrays(e.output / "seed-11/physical.npz")
    robot_q, wrist = record["robot_q"], record["wrist_right_pose_wxyz"]
    assert robot_q.shape[1] == 8
    np.testing.assert_allclose(robot_q[:, :7], wrist, atol=1e-6)  # The joint's position is the wrist pose.
    np.testing.assert_allclose(robot_q[-1, :3], [1.1, -.05, 1.02], atol=2e-3)
    reached = Rotation.from_quat(robot_q[-1, 3:7], scalar_first=True)
    assert (reached.inv() * goal).magnitude() < .02
    # The run records the hash of the compiled model's description.
    compiled = e.physics.compiled
    assert json.loads((e.output / "run.json").read_text())["compiled_sha256"] == content_hash(compiled)
    assert compiled["pose_servos"]["servos"]["wrist"] == {"body": "carriage", **GAINS}


@pytest.mark.parametrize("value,reason", [
    ([1.0, 0, 1, 1, 0, 0], "seven real numbers"), (1.0, "seven real numbers"),
    ([1.0, 0, 1, 1.1, 0, 0, 0], "unit quaternion"), ([1.0, 0, 1, True, 0, 0, 0], "seven real numbers"),
    ([1.0, 0, 1e39, 1, 0, 0, 0], "representable"),  # The wire protocol has no non-finite numbers.
])
def test_invalid_pose_targets_end_the_episode(pose_task, tmp_path, value, reason):
    path, task = pose_task
    e = episodes(path, task, tmp_path / "start")
    try:
        frames = start(e, [{"wrist": value, "finger": 0}, {"wrist": HOME, "finger": 0}])
        assert e.results[0]["reason"] == "invalid_initialization" and reason in e.results[0]["detail"]
        assert not frames["episodes"][1]["done"]
    finally:
        e.close()
    e = episodes(path, task, tmp_path / "step")
    try:
        frames = start(e, {"wrist": HOME, "finger": 0})
        run(e, frames, [{"wrist": value, "finger": 0}, {"wrist": HOME, "finger": 0}])
    finally:
        e.close()
    assert e.results[0]["reason"] == "invalid_control" and reason in e.results[0]["detail"]
    assert e.results[1]["reason"] == "target_end"


@pytest.mark.parametrize("backend", ["mujoco", "mjwarp"])
def test_a_seed_rejected_at_start_does_not_stop_the_others(pose_task, tmp_path, backend):
    if backend == "mjwarp" and not os.environ.get("H2R_TEST_GPU"):
        pytest.skip("set H2R_TEST_GPU=1 for GPU batch checks")
    path, task = pose_task
    e = episodes(path, task, tmp_path / "run", backend)
    inside = [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0]  # The wrist sphere inside the object.
    try:
        frames = start(e, [{"wrist": inside, "finger": 0}, {"wrist": HOME, "finger": 0}])
        assert e.results[0]["reason"] == "initial_collision" and not frames["episodes"][1]["done"]
        # The rejected world holds the robot's default pose: a valid pose target, not a zero row.
        np.testing.assert_allclose(e.targets[0], e.physics.default_qpos()[e.physics.q_indices])
        run(e, frames, [{"wrist": HOME, "finger": 0}] * 2)
    finally:
        e.close()
    assert e.results[0]["reason"] == "initial_collision"
    assert e.results[1]["reason"] == "target_end", e.results[1]


@pytest.mark.skipif(not os.environ.get("H2R_TEST_GPU"), reason="set H2R_TEST_GPU=1 for GPU batch checks")
def test_an_mjwarp_capacity_overflow_is_a_physics_error(pose_task, tmp_path):
    path, task = pose_task
    # Too few constraint rows for the box landing on the table: the run must not continue without them.
    e = episodes(path, task, tmp_path / "run", "mjwarp", mjwarp_capacity={"nconmax": 512, "njmax": 4})
    try:
        assert e.physics.compiled["mjwarp_capacity"] == {"nconmax": 512, "njmax": 4, "overflow_check_interval": 1}
        run(e, start(e, {"wrist": HOME, "finger": 0}), [{"wrist": HOME, "finger": 0}] * 2)
    finally:
        e.close()
    for result in e.results:
        assert result["reason"] == "physics_error" and "overflow" in result["detail"], result


def test_a_diverging_world_ends_alone(pose_task, tmp_path):
    path, task = pose_task
    e = episodes(path, task, tmp_path / "run")
    try:
        run(e, start(e, {"wrist": HOME, "finger": 0}),
            [{"wrist": [1e30, 0, 1, 1, 0, 0, 0], "finger": 0}, {"wrist": HOME, "finger": 0}])
    finally:
        e.close()
    assert e.results[0]["reason"] in {"non_finite_state", "physics_clock_changed"}, e.results[0]
    assert e.results[1]["reason"] == "target_end"


def test_gain_and_armature_dr_set_each_worlds_servo_and_carriage(pose_task, tmp_path):
    path, task = pose_task
    settings = default_dr()
    for name, term in settings["shared"].items():
        term["enabled"] = name in {"actuator_gains", "joint_armature"}
    e = episodes(path, task, tmp_path / "run", mode="sim-dr", settings=settings)
    try:
        run(e, start(e, {"wrist": HOME, "finger": 0}), [{"wrist": HOME, "finger": 0}] * 2)
    finally:
        e.close()
    with np.load(e.output / "effective_physics.npz") as physics:
        gains, mass, inertia = physics["pose_servo_gains"], physics["body_mass"], physics["body_inertia"]
    model = mujoco.MjModel.from_xml_path(str(path / "scene.xml"))
    carriage = model.body("carriage").id
    assert gains.shape == (2, 1, 4) and not np.allclose(gains[0], gains[1])
    nominal = np.array([GAINS[k] for k in ("kp_translation", "kd_translation", "kp_rotation", "kd_rotation")])
    assert np.all(np.abs(gains / nominal - 1) < .2)
    assert np.all(mass[:, carriage] != 1) and np.all(inertia[:, carriage] != .05)
    others = np.arange(model.nbody) != carriage
    np.testing.assert_array_equal(mass[:, others], np.broadcast_to(model.body_mass[others], mass[:, others].shape))
    compiled = e.physics.compiled["randomization"]
    assert compiled["verified"] and compiled["pose_servo_gains"]["verified"]


def test_delayed_observations_interpolate_a_pose_joint_on_the_sphere(pose_task):
    from h2r_bench.evaluation.observations import Observations
    from h2r_bench.robots.model import joint_addresses

    path, task = pose_task
    model = mujoco.MjModel.from_xml_path(str(path / "scene.xml"))
    q_indices, dq_indices = joint_addresses(model, task["semantics"])
    physics = SimpleNamespace(model=model, effective_models=None, names=task["semantics"]["joint_names"], task=task,
                              q_indices=q_indices, dq_indices=dq_indices,
                              object_indices=[int(model.joint("object_hinge").qposadr[0])],
                              object_vel_indices=[int(model.joint("object_hinge").dofadr[0])],
                              qpos=np.tile(model.qpos0, (1, 1)), qvel=np.zeros((1, model.nv)))
    settings = default_dr()
    for term in settings["shared"].values():
        term["enabled"] = False
    settings["shared"]["observation_lag"].update(enabled=True, range_s=[0, .04], groups=["object", "wrist", "hand"])
    sample = Samples("pose-task", 11, resolve_dr(settings, "sim-dr", "mujoco"))
    sample.observation_lags = lambda: {"object": 0., "wrist": .005, "hand": 0.}
    observations = Observations(physics, sample, 0)
    address = int(model.joint("wrist").qposadr[0])
    for tick in range(2):  # The wrist turns 0.4 rad about x per 0.01 s.
        physics.qpos[0, address:address + 3] = [1 + tick * .1, 0, 1]
        physics.qpos[0, address + 3:address + 7] = Rotation.from_rotvec([tick * .4, 0, 0]).as_quat(scalar_first=True)
        frame = observations.frame({"tick": tick, "time_s": tick * .01, "bodies": {}})
    seen = np.array(frame["robot_q"][:7])
    np.testing.assert_allclose(seen[:3], [1.05, 0, 1], atol=1e-12)
    np.testing.assert_allclose(seen[3:], Rotation.from_rotvec([.2, 0, 0]).as_quat(scalar_first=True), atol=1e-12)


def test_a_self_reported_rollout_resamples_a_pose_on_the_sphere_and_places_the_wrist(pose_task):
    from h2r_bench.evaluation.method_rollout import Kinematics, resample

    path, task = pose_task
    task = {**task, "initialization": {**task["initialization"], "max_penetration_m": .001}}
    turn = Rotation.from_rotvec([[0, 0, 0], [0, 0, 1.0], [0, 0, 2.0]])
    robot_q = np.column_stack([np.tile([1.0, 0, 1], (3, 1)), turn.as_quat(scalar_first=True), np.zeros(3)])
    states = {"time_s": np.array([0, .1, .2]), "robot_q": robot_q,
              "object_root_poses": np.tile([0., 0, 1, 1, 0, 0, 0], (3, 1, 1)), "object_q": np.zeros((3, 1))}
    kinematics = Kinematics(path, task, task["semantics"]["hands"])
    assert kinematics.quaternions == [slice(3, 7)]
    sampled, info = resample(states, np.array([0, .05, .1]), kinematics.quaternions)
    assert info["interpolated_frames"] == 1
    halfway = Rotation.from_quat(sampled["robot_q"][1, 3:7], scalar_first=True)
    assert np.linalg.norm(sampled["robot_q"][1, 3:7]) == pytest.approx(1)
    assert abs(halfway.as_rotvec()[2] - .5) < .05  # On the spline through the recorded turn, not a chord.
    kinematics.admit(robot_q[0])  # No range check for the free joint; only the initial-collision rule.
    record = kinematics.record(sampled)
    np.testing.assert_allclose(record["wrist_right_pose_wxyz"], sampled["robot_q"][:, :7], atol=1e-12)
