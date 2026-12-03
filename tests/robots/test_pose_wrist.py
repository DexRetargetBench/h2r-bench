"""The free-floating virtual wrist (vw_free_sharpa_wave): one free joint per hand, commanded by pose."""

import numpy as np
from omegaconf import OmegaConf
import pytest

import h2r_io
from h2r_bench.config import suite_version_directory
from h2r_bench.robots.model import (
    compiled_parameters, compose_config, model_semantics, prepare_robot, robot_groups, set_joint_targets,
    validate_robot, verify_parameters,
)

mujoco = pytest.importorskip("mujoco")
VERSION = "v0.1"
SOURCE = suite_version_directory(VERSION) / "robot" / "vw_free_sharpa_wave" / "bimanual.xml"
IDENTITY = {"arm": "vw_free", "hand": "sharpa_wave"}
SIDES = ("left", "right")


def config(output, *overrides, robot="vw_free_sharpa_wave"):
    return OmegaConf.to_container(compose_config(VERSION, [f"robot={robot}", f"output_root={output}", *overrides]),
                                  resolve=True)


@pytest.fixture(scope="module")
def packages(tmp_path_factory):
    output = tmp_path_factory.mktemp("robots")
    return {"vw_free_sharpa_wave": h2r_io.load_robot(prepare_robot(config(output)))}


def edited(change):
    """The source model with one change to its MJCF text."""
    text = change(SOURCE.read_text())
    return mujoco.MjModel.from_xml_string(text.replace('"../../../_meshes/', f'"{SOURCE.parents[3]}/_meshes/'))


def test_each_hand_is_one_pose_joint_with_the_virtual_wrist_servo(packages):
    semantics = packages["vw_free_sharpa_wave"].semantics
    layout = h2r_io.joint_layout(semantics)
    for side in SIDES:
        joint = f"{side}_wrist_joint"
        assert semantics["hands"][side]["arm"] == {"joints": [joint], "control": "pose"}
        assert semantics["joint_units"][semantics["joint_names"].index(joint)] == "pose_wxyz"
        assert (layout[joint][0].stop - layout[joint][0].start, layout[joint][1].stop - layout[joint][1].start) == (7, 6)
        assert joint not in semantics["actuator_joint_names"]
        assert h2r_io.joint_roles(semantics)[joint] == {"group": "arm", "side": side, "control": "pose"}
    assert len(semantics["actuator_names"]) == 44  # The fingers only.
    assert list(layout.values())[-1][0].stop == 44 + 2 * 7
    # Each kd critically damps the joint's mean reflected inertia at the zero pose.
    configured = config("unused")["robot"]["physics"]["pose_servo"]
    compiled = packages["vw_free_sharpa_wave"].compiled["joints"]
    for side in SIDES:
        servo = semantics["pose_servos"][f"{side}_wrist_joint"]
        reflected = compiled[f"{side}_wrist_joint"]["dof_M0"]
        assert servo["body"] == f"{side}_wrist_carriage"
        for part, axes in (("translation", slice(0, 3)), ("rotation", slice(3, 6))):
            kp, ratio = configured[part]["kp"], configured[part]["dampratio"]
            assert servo[f"kp_{part}"] == kp
            assert servo[f"kd_{part}"] == pytest.approx(2 * ratio * np.sqrt(kp * np.mean(reflected[axes])))


def test_the_free_joint_carries_the_hand_plus_the_configured_carriage(packages):
    package = packages["vw_free_sharpa_wave"]
    servo = config("unused")["robot"]["physics"]["pose_servo"]
    for side in SIDES:
        carriage = package.compiled["bodies"][f"{side}_wrist_carriage"]
        assert (carriage["parent"], carriage["mass"], carriage["inertia"]) == (
            "world", servo["translation"]["mass"], [servo["rotation"]["inertia"]] * 3)


def test_configured_servo_mass_and_inertia_set_the_carriage_and_the_damping(tmp_path):
    path = prepare_robot(config(tmp_path, "robot.physics.pose_servo.translation.mass=4.0",
                                "robot.physics.pose_servo.rotation.dampratio=0.5"))
    package = h2r_io.load_robot(path)
    joint = package.compiled["joints"]["left_wrist_joint"]
    assert package.compiled["bodies"]["left_wrist_carriage"]["mass"] == 4.0
    np.testing.assert_allclose(joint["damping_ratio"][:3], 1.0)
    np.testing.assert_allclose(joint["damping_ratio"][3:], .5, rtol=.02)
    assert joint["dof_M0"][0] == pytest.approx(4.0 + 1.24819, abs=1e-4)  # The carriage and the hand.


@pytest.mark.parametrize("override,message", [
    ("robot.physics.pose_servo.translation.kp=0", "positive"),
    ("robot.physics.pose_servo.rotation.inertia=-1", "positive"),
    ("robot.physics.pose_servo.rotation.dampratio=-1", "nonnegative"),
    ("~robot.physics.pose_servo", "requires exactly these fields"),
    ("robot.hands.left.arm.control=position", "describe the packaged"),
])
def test_invalid_pose_servo_settings_are_rejected(override, message):
    with pytest.raises(ValueError, match=message):
        validate_robot(config("unused", override)["robot"], VERSION)


def test_pose_control_is_for_a_hands_arm_only():
    robot = config("unused")["robot"]
    robot["hands"]["left"]["fingers"]["control"] = "pose"
    with pytest.raises(ValueError, match="pose is implemented for a hand's arm only"):
        robot_groups(robot)


@pytest.mark.parametrize("change,message", [
    (lambda text: text.replace('<joint name="left_wrist_joint" type="free" />',
                               '<joint name="left_wrist_joint" type="free" damping="1" />'), "no damping"),
    (lambda text: text.replace('<body name="left_hand_C_MC" pos="0 0 0"', '<body name="left_hand_C_MC" pos="0 0 .01"'),
     "frame on frame"),
    (lambda text: text.replace('<inertial pos="0 0 0" mass="2.1274" diaginertia="0.21616 0.21616 0.21616" />',
                               '<inertial pos="0 0 0" mass="2.1274" diaginertia="0.21616 0.21616 0.21616" />'
                               '<geom type="sphere" size=".01" />', 1), "no geometry"),
    (lambda text: text.replace('<actuator>', '<actuator><motor name="push" joint="left_wrist_joint" gear="1 0 0 0 0 0" />'),
     "a pose joint none"),
])
def test_model_semantics_check_each_pose_joint(change, message):
    robot = config("unused")["robot"]
    model_semantics(edited(lambda text: text), robot, list(SIDES), IDENTITY)  # The source itself is accepted.
    with pytest.raises(ValueError, match=message):
        model_semantics(edited(change), robot, list(SIDES), IDENTITY)


def test_a_pose_arm_needs_a_free_joint_without_actuators():
    model = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
      <body name="right_palm"><joint name="right_wrist" axis="0 1 0"/><geom type="sphere" size=".03"/>
        <body name="right_index_body"><joint name="right_index" axis="0 1 0"/><geom type="sphere" size=".02"/></body>
      </body></worldbody>
      <actuator><position joint="right_wrist" kp="10"/><position joint="right_index" kp="1"/></actuator></mujoco>""")
    robot = {"hands": {"right": {"wrist_body": "right_palm", "wrist_frame_in_body": [0, 0, 0, 1, 0, 0, 0],
                                 "arm": {"joints": ["right_wrist"], "control": "pose"},
                                 "fingers": {"joints": ["right_index"], "control": "position"}}}}
    with pytest.raises(ValueError, match="a pose joint none"):
        model_semantics(model, robot, ["right"], {"arm": "hinge", "hand": "one"})


def test_named_targets_cannot_drive_a_pose_joint(packages):
    package = packages["vw_free_sharpa_wave"]
    model = mujoco.MjModel.from_xml_path(str(package.mjcf))
    with pytest.raises(ValueError, match="pose joint has no actuator"):
        set_joint_targets(model, mujoco.MjData(model), package.semantics,
                          {name: 0.0 for name in package.semantics["joint_names"]})
    verify_parameters(compiled_parameters(model, package.semantics), package.compiled)


def test_viewer_drags_a_pose_joint_with_a_handle_at_its_body(packages):
    import socket

    from scipy.spatial.transform import Rotation

    from h2r_bench.robots.viewer import RobotPose, RobotViewer

    pose = RobotPose(packages["vw_free_sharpa_wave"])
    assert pose.poses == {"left_wrist_joint": "left", "right_wrist_joint": "right"}
    assert all(c.group == "fingers" for c in pose.controls)  # Pose joints have handles, not sliders.
    before = pose.wrist_frames()["left"][0]
    np.testing.assert_allclose(before, [0, -.15, 0], atol=1e-12)
    # A pitch of 90 degrees, the singularity of a serial XYZ wrist, is just another pose.
    turn = Rotation.from_euler("XYZ", [.3, np.pi / 2, .5])
    pose.set_pose("left_wrist_joint", [.1, -.15, .2], 2 * turn.as_quat(scalar_first=True))
    position, orientation = pose.wrist_frames()["left"]
    np.testing.assert_allclose(position, [.1, -.15, .2], atol=1e-12)
    np.testing.assert_allclose(orientation, turn.as_quat(scalar_first=True), atol=1e-12)
    viser = pytest.importorskip("viser")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    server = viser.ViserServer(host="127.0.0.1", port=port, verbose=False)
    try:
        viewer = RobotViewer(server, pose)
        handle = viewer.handles["right_wrist_joint"]
        handle.position, handle.wxyz = (0, .4, .1), (0, 0, 0, 1)
        viewer.dragged("right_wrist_joint")
        np.testing.assert_allclose(pose.pose("right_wrist_joint"), [0, .4, .1, 0, 0, 0, 1])
        assert "0.400" in viewer.readouts["right_wrist_joint"].content
        viewer.home()
        np.testing.assert_allclose(pose.pose("left_wrist_joint"), [0, -.15, 0, 1, 0, 0, 0])
        np.testing.assert_allclose(viewer.handles["left_wrist_joint"].position, [0, -.15, 0])
    finally:
        server.stop()


def test_simulation_lets_the_pose_servo_pull_the_wrist_to_its_handle(packages):
    from h2r_bench.robots.viewer import RobotPose

    pose = RobotPose(packages["vw_free_sharpa_wave"])
    pose.start_simulation()
    start = pose.pose("left_wrist_joint")
    target = start.copy()
    target[0] += .1
    pose.pose_targets["left_wrist_joint"] = target
    pose.simulate(1 / 60)
    moved = pose.pose("left_wrist_joint")[0] - start[0]
    assert 0 < moved < .01  # The servo pulls; the hand does not jump to its handle.
    pose.simulate(3.0)  # About 1.5 Hz, critically damped: settled after 3 s.
    np.testing.assert_allclose(pose.pose("left_wrist_joint"), target, atol=1e-3)
    np.testing.assert_allclose(pose.pose("right_wrist_joint"), pose.pose_targets["right_wrist_joint"], atol=1e-3)
    pose.stop_simulation()
    assert not pose.pose_targets and pose.pose("left_wrist_joint")[0] == pytest.approx(target[0], abs=1e-3)
