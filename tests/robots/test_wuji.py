"""Wuji Hand 2.2 Bare on two virtual wrists."""

import numpy as np
from omegaconf import OmegaConf
import pytest

import h2r_io
from h2r_bench.evaluation.correspondence import load_correspondence
from h2r_bench.robots.model import compose_config, prepare_robot, robot_source, validate_robot

mj = pytest.importorskip("mujoco")
VERSION = "wuji-v0.0"
ROBOT = "vw_free_wuji_hand2_2"


def config(tmp_path, *overrides):
    cfg = compose_config(VERSION, [f"robot={ROBOT}", f"output_root={tmp_path}", *overrides])
    return OmegaConf.to_container(cfg, resolve=True)


def test_wuji_joint_order_limits_and_pad_frames(tmp_path):
    cfg = config(tmp_path)
    package = h2r_io.load_robot(prepare_robot(cfg))
    model = mj.MjModel.from_xml_path(str(package.mjcf))
    assert (model.nq, model.nv, model.nu) == (54, 52, 40)
    source, manifest = robot_source(VERSION, ROBOT)
    bare = mj.MjModel.from_xml_path(str(source / manifest["mjcf"]))
    gains = cfg["robot"]["physics"]["finger_joints"]
    np.testing.assert_allclose(model.actuator_gainprm[:, 0], bare.actuator_gainprm[:, 0] * gains["kp_scale"])
    np.testing.assert_allclose(model.actuator_biasprm[:, 2], bare.actuator_biasprm[:, 2] * gains["kv_scale"])
    correspondence = load_correspondence(package.semantics["hand"])
    hands = package.semantics["hands"]
    correspondence.check_model(model, hands)
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    pads = {}
    for side, hand in hands.items():
        assert hand["arm"]["control"] == "pose"
        fingers = hand["fingers"]["joints"]
        assert len(fingers) == 20
        limits = [0.6, 0.6, 0.3, 0.3] + [2.0, 0.2, 0.3, 0.3] * 4
        for name, torque in zip(fingers, limits, strict=True):
            joint = model.joint(name)
            actuator = model.actuator(name + "_ctrl")
            assert actuator.trnid[0] == joint.id
            assert actuator.ctrllimited[0] and actuator.forcelimited[0]
            np.testing.assert_allclose(actuator.ctrlrange, joint.range)
            np.testing.assert_allclose(actuator.forcerange, [-torque, torque])
        pads[side] = correspondence.robot_fingertips(model, data, side) - data.body(hand["wrist_body"]).xpos
    np.testing.assert_allclose(pads["left"], pads["right"] * [1, -1, 1], atol=5e-6)
    assert np.all(np.diff(pads["left"][:, 0]) < 0)
    assert np.all(pads["left"][:, 2] < -0.06)


def test_absolute_overrides_take_precedence_over_gain_scales(tmp_path):
    cfg = config(tmp_path, "robot.physics.finger_joints.kp=3", "robot.physics.finger_joints.kv=0")
    package = h2r_io.load_robot(prepare_robot(cfg))
    model = mj.MjModel.from_xml_path(str(package.mjcf))
    np.testing.assert_allclose(model.actuator_gainprm[:, 0], 3)
    np.testing.assert_allclose(model.actuator_biasprm[:, 2], 0)


@pytest.mark.parametrize("override", ["kp_scale=0", "kv_scale=-1"])
def test_invalid_gain_scales(tmp_path, override):
    cfg = config(tmp_path, f"robot.physics.finger_joints.{override}")
    with pytest.raises(ValueError, match="finger_joints"):
        validate_robot(cfg["robot"], VERSION)
