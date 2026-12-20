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
# Each entry lists capped Base kp, left and right kv at dampratio 0.9, torque limit and armature.
FINGER = {
    "thumb_cmc_flex": (4.103175, 0.0651855041, 0.0651856098, 0.6204, 0.0001457162066834878),
    "thumb_cmc_abd": (3.516865, 0.0599611521, 0.0599611963, 0.53175, 0.00013663892981144644),
    "thumb_mcp": (2.198413, 0.0330014680, 0.0330015020, 0.3324, 0.00012735528418833324),
    "thumb_ip": (0.9, 0.0162116524, 0.0162116583, 0.19935, 8.768902139971928e-05),
    "index_finger_mcp_flex": (4.103175, 0.0621004836, 0.0621003592, 0.6204, 0.00011304740105532539),
    "index_finger_mcp_abd": (1.659722, 0.0320574412, 0.0320572929, 0.25095, 5.1271605241470905e-05),
    "index_finger_pip": (0.9, 0.0133119626, 0.0133119433, 0.25095, 4.843782959990254e-05),
    "index_finger_dip": (0.9, 0.0152926772, 0.0152926751, 0.25095, 7.906192627320932e-05),
    "middle_finger_mcp_flex": (4.103175, 0.0715858743, 0.0715857556, 0.6204, 0.00020110478286346846),
    "middle_finger_mcp_abd": (1.659722, 0.0336753249, 0.0336751838, 0.25095, 7.106655434321573e-05),
    "middle_finger_pip": (0.9, 0.0147918079, 0.0147917869, 0.25095, 6.05474605842666e-05),
    "middle_finger_dip": (0.9, 0.0129786505, 0.0129786480, 0.25095, 5.659271669130923e-05),
    "ring_finger_mcp_flex": (4.103175, 0.0651212976, 0.0651211758, 0.6204, 0.00013938973043403448),
    "ring_finger_mcp_abd": (1.659722, 0.0307052906, 0.0307051358, 0.25095, 3.544107855351169e-05),
    "ring_finger_pip": (0.9, 0.0138110267, 0.0138110069, 0.25095, 5.233973575843903e-05),
    "ring_finger_dip": (0.9, 0.0134057346, 0.0134057322, 0.25095, 6.0479482928204684e-05),
    "pinky_mcp_flex": (4.425595, 0.0588059641, 0.0588058534, 0.66915, 9.70625901007757e-05),
    "pinky_mcp_abd": (1.106151, 0.0228721171, 0.0228720841, 0.16725, 3.8260542056944675e-05),
    "pinky_pip": (0.9, 0.0129245422, 0.0129245367, 0.16725, 4.664456024117704e-05),
    "pinky_dip": (0.9, 0.0119002649, 0.0119002618, 0.16725, 4.74377771614785e-05),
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
        for name, (kp, left_kv, right_kv, torque, armature) in FINGER.items():
            kv = left_kv if side == "left" else right_kv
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
