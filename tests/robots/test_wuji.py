"""Wuji Hand 2.2 Bare on two virtual wrists."""

import numpy as np
from omegaconf import OmegaConf
import pytest

import h2r_io
from h2r_bench.evaluation.correspondence import load_correspondence
from h2r_bench.robots.model import compose_config, prepare_robot

mj = pytest.importorskip("mujoco")
VERSION = "set1-v0.5"
ROBOT = "vw_free_wuji_hand2_2"
# Per finger joint: kp (N·m/rad), kv (N·m·s/rad) and torque limit (N·m) of the vendor's MIT_V2 "Stiffer"
# configuration, and the armature (kg·m²) of wuji-sim's model_overrides.toml (see ATTRIBUTION.md).
FINGER = {
    "thumb_cmc_flex": (6.565079, 0.082063, 0.6204, 0.0001457162066834878),
    "thumb_cmc_abd": (5.626984, 0.070337, 0.53175, 0.00013663892981144644),
    "thumb_mcp": (3.51746, 0.043968, 0.3324, 0.00012735528418833324),
    "thumb_ip": (2.109524, 0.026369, 0.19935, 8.768902139971928e-05),
    "index_finger_mcp_flex": (6.565079, 0.082063, 0.6204, 0.00011304740105532539),
    "index_finger_mcp_abd": (2.655556, 0.033194, 0.25095, 5.1271605241470905e-05),
    "index_finger_pip": (2.655556, 0.033194, 0.25095, 4.843782959990254e-05),
    "index_finger_dip": (2.655556, 0.033194, 0.25095, 7.906192627320932e-05),
    "middle_finger_mcp_flex": (6.565079, 0.082063, 0.6204, 0.00020110478286346846),
    "middle_finger_mcp_abd": (2.655556, 0.033194, 0.25095, 7.106655434321573e-05),
    "middle_finger_pip": (2.655556, 0.033194, 0.25095, 6.05474605842666e-05),
    "middle_finger_dip": (2.655556, 0.033194, 0.25095, 5.659271669130923e-05),
    "ring_finger_mcp_flex": (6.565079, 0.082063, 0.6204, 0.00013938973043403448),
    "ring_finger_mcp_abd": (2.655556, 0.033194, 0.25095, 3.544107855351169e-05),
    "ring_finger_pip": (2.655556, 0.033194, 0.25095, 5.233973575843903e-05),
    "ring_finger_dip": (2.655556, 0.033194, 0.25095, 6.0479482928204684e-05),
    "pinky_mcp_flex": (7.080952, 0.088512, 0.66915, 9.70625901007757e-05),
    "pinky_mcp_abd": (1.769841, 0.022123, 0.16725, 3.8260542056944675e-05),
    "pinky_pip": (1.769841, 0.022123, 0.16725, 4.664456024117704e-05),
    "pinky_dip": (1.769841, 0.022123, 0.16725, 4.74377771614785e-05),
}
MANO_WRIST_TO_MIDDLE_MCP_M = 0.0947  # mean MANO hand (zero shape), wrist joint to middle MCP joint


@pytest.fixture(scope="module")
def package(tmp_path_factory):
    cfg = compose_config(VERSION, [f"robot={ROBOT}", f"output_root={tmp_path_factory.mktemp('robots')}"])
    return h2r_io.load_robot(prepare_robot(OmegaConf.to_container(cfg, resolve=True)))


def test_wuji_finger_actuators_follow_the_documented_sources(package):
    model = mj.MjModel.from_xml_path(str(package.mjcf))
    assert (model.nq, model.nv, model.nu) == (54, 52, 40)
    for side, hand in package.semantics["hands"].items():
        assert hand["arm"]["control"] == "pose"
        assert hand["fingers"]["joints"] == [f"{side}_{name}" for name in FINGER]
        for name, (kp, kv, torque, armature) in FINGER.items():
            joint, actuator = model.joint(f"{side}_{name}"), model.actuator(f"{side}_{name}_ctrl")
            assert actuator.trnid[0] == joint.id
            assert actuator.ctrllimited[0] and actuator.forcelimited[0]
            np.testing.assert_allclose(actuator.ctrlrange, joint.range)
            np.testing.assert_allclose([actuator.gainprm[0], -actuator.biasprm[1], -actuator.biasprm[2]], [kp, kp, kv])
            np.testing.assert_allclose(actuator.forcerange, [-torque, torque])
            np.testing.assert_allclose(model.jnt_actfrcrange[joint.id], [-torque, torque])
            np.testing.assert_allclose(model.dof_armature[joint.dofadr[0]], armature)


def test_wuji_has_no_mount_and_a_wrist_frame_at_the_mano_wrist(package):
    model = mj.MjModel.from_xml_path(str(package.mjcf))
    names = [model.geom(i).name for i in range(model.ngeom)] + [model.mesh(i).name for i in range(model.nmesh)]
    assert not [name for name in names if "mount" in name]
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    hands = package.semantics["hands"]
    for side, hand in hands.items():
        wrist = data.body(hand["wrist_body"])
        np.testing.assert_allclose(model.body_mass[wrist.id], 0.2323)
        frame = wrist.xpos + wrist.xmat.reshape(3, 3) @ np.asarray(hand["wrist_frame_in_body"][:3])
        mcp = data.xanchor[model.joint(f"{side}_middle_finger_mcp_flex").id]
        assert abs(np.linalg.norm(mcp - frame) - MANO_WRIST_TO_MIDDLE_MCP_M) < 5e-4


def test_wuji_fingertip_pads_mirror_between_hands(package):
    model = mj.MjModel.from_xml_path(str(package.mjcf))
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    correspondence = load_correspondence(package.semantics["hand"])
    hands = package.semantics["hands"]
    correspondence.check_model(model, hands)
    pads = {side: correspondence.robot_fingertips(model, data, side) - data.body(hand["wrist_body"]).xpos
            for side, hand in hands.items()}
    np.testing.assert_allclose(pads["left"], pads["right"] * [1, -1, 1], atol=5e-6)
    assert np.all(np.diff(pads["left"][:, 0]) < 0)
    assert np.all(pads["left"][:, 2] < -0.06)
