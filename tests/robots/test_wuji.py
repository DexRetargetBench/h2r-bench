"""Wuji Hand 2.2 with gloves on two virtual wrists."""

import numpy as np
from omegaconf import OmegaConf
import pytest

import h2r_io
from h2r_bench.evaluation.correspondence import load_correspondence
from h2r_bench.robots.model import compose_config, finger_regions, prepare_robot

mj = pytest.importorskip("mujoco")
VERSION = "set1-v0.5"
ROBOT = "vw_free_wuji_hand2_2"
# Each entry lists the MIT_V2 Base kp and kd, the firmware torque limit and the armature.
FINGER = {
    "thumb_cmc_flex": (4.103175, 0.082063, 0.8272, 0.00024776948539584),
    "thumb_cmc_abd": (3.516865, 0.070337, 0.709, 0.00020720700139968),
    "thumb_mcp": (2.198413, 0.043968, 0.4432, 0.00012912503586048),
    "thumb_ip": (1.318452, 0.026369, 0.2658, 7.739132190912e-05),
    "index_finger_mcp_flex": (4.103175, 0.082063, 0.8272, 0.00024776948539584),
    "index_finger_mcp_abd": (1.659722, 0.033194, 0.3346, 3.904132489344e-05),
    "index_finger_pip": (1.659722, 0.033194, 0.3346, 3.904132489344e-05),
    "index_finger_dip": (1.659722, 0.033194, 0.3346, 3.904132489344e-05),
    "middle_finger_mcp_flex": (4.103175, 0.082063, 0.8272, 0.00024776948539584),
    "middle_finger_mcp_abd": (1.659722, 0.033194, 0.3346, 3.904132489344e-05),
    "middle_finger_pip": (1.659722, 0.033194, 0.3346, 3.904132489344e-05),
    "middle_finger_dip": (1.659722, 0.033194, 0.3346, 3.904132489344e-05),
    "ring_finger_mcp_flex": (4.103175, 0.082063, 0.8272, 0.00024776948539584),
    "ring_finger_mcp_abd": (1.659722, 0.033194, 0.3346, 3.904132489344e-05),
    "ring_finger_pip": (1.659722, 0.033194, 0.3346, 3.904132489344e-05),
    "ring_finger_dip": (1.659722, 0.033194, 0.3346, 3.904132489344e-05),
    "pinky_mcp_flex": (4.425595, 0.088512, 0.8922, 9.943990816896e-05),
    "pinky_mcp_abd": (1.106151, 0.022123, 0.223, 2.697100022592e-05),
    "pinky_pip": (1.106151, 0.022123, 0.223, 2.697100022592e-05),
    "pinky_dip": (1.106151, 0.022123, 0.223, 2.697100022592e-05),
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
            dof = joint.dofadr[0]
            np.testing.assert_allclose(model.dof_armature[dof], armature)
            assert model.dof_frictionloss[dof] == model.dof_damping[dof] == 0


def test_wuji_glove_collisions_and_finger_contacts(package):
    model = mj.MjModel.from_xml_path(str(package.mjcf))
    hands = package.semantics["hands"]
    regions = finger_regions(model, package.semantics["hand"], hands)["regions"]
    fingers = {body: region["name"] for region in regions for body in region["bodies"]}

    def can_collide(a, b):
        return (a.contype[0] & b.conaffinity[0]) or (b.contype[0] & a.conaffinity[0])

    for side, other in (("left", "right"), ("right", "left")):
        wrist = hands[side]["wrist_body"]
        covers = [name for name in package.semantics["body_names"]
                  if name.startswith(f"{side}_") and name.endswith("_cover")]
        assert len(covers) == 21
        assert sum(model.body(name).mass[0] for name in covers) == pytest.approx(0.0958)
        assert sum(name in fingers for name in covers) == 14
        for name in covers:
            body = model.body(name)
            parent = model.body(body.parentid[0]).name
            assert body.jntnum[0] == 0
            if parent == wrist:
                assert name not in fingers
            else:
                assert fingers[name] == fingers[parent]
            geom = model.geom(name)
            assert geom.bodyid[0] == body.id and geom.conaffinity[0] & 1  # Scene objects use bit 1.
            assert not can_collide(geom, model.geom(wrist))
            assert not can_collide(geom, model.geom(f"{side}_midpalm_cover"))
            assert can_collide(geom, model.geom(hands[other]["wrist_body"]))
            assert can_collide(geom, model.geom(f"{other}_midpalm_cover"))


def test_wuji_has_no_mount_and_a_wrist_frame_at_the_mano_wrist(package):
    model = mj.MjModel.from_xml_path(str(package.mjcf))
    names = [model.geom(i).name for i in range(model.ngeom)] + [model.mesh(i).name for i in range(model.nmesh)]
    assert not [name for name in names if "mount" in name]
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    hands = package.semantics["hands"]
    for side, hand in hands.items():
        wrist = data.body(hand["wrist_body"])
        np.testing.assert_allclose(model.body_mass[wrist.id], 0.2436916)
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
