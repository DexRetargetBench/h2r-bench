"""Exercise the configured passive spring through MJCF compilation and dynamics."""

import copy
import xml.etree.ElementTree as ET

import numpy as np
from omegaconf import OmegaConf
import pytest

from h2r_bench.preprocess.config import check_keys, compose_config
from h2r_bench.preprocess.physics import resolve_joint
from h2r_bench.preprocess.scene import verify_compilation, write_named_scene

VERSION = "v0.1"  # Tests name one suite version explicitly.

PROFILE = "scene_01__A005++seq__529d7c756240d5a9d5b3__2023-04-24-18-30-05__st06"


def test_tongs_spring_survives_export_and_returns_to_open_pose(tmp_path):
    mujoco = pytest.importorskip("mujoco")
    trimesh = pytest.importorskip("trimesh")
    config = OmegaConf.to_container(compose_config(VERSION, [f"+oakink2/sequences@_global_={PROFILE}"]), resolve=True)
    check_keys(config)
    joint = resolve_joint(config["physical"]["joints"]["tongs_hinge"], {}, np.array([.148]))
    names = [joint["parent"], joint["child"]]
    structure = copy.deepcopy(config["physical"])
    structure.update(bodies={name: structure["bodies"][name] for name in names},
                     roots=[names[0]], scoring_parts=names, joints={"tongs_hinge": joint})
    # Retain the real inertial tensors; dummy visual meshes never contribute mass/contact.
    trimesh.creation.box(extents=[.01] * 3).export(tmp_path / "visual.obj")
    resources = {name: {"visual": "visual.obj", "collision": []} for name in names}
    arrays = {"part_pos_m": np.array([[[0., 0., 1.], [0., 0., 1.]]]),
              "part_quat_wxyz": np.array([[[1., 0., 0., 0.]] * 2]),
              "joint_tongs_hinge_rad": np.array([.148])}
    settings = config["scene"]
    settings["gravity_m_s2"] = [0., 0., 0.]
    path = tmp_path / "scene.xml"
    write_named_scene(path, settings, structure["bodies"], resources, structure, arrays)
    model, compiled = verify_compilation(path, structure["bodies"], {}, structure)
    for field in ("stiffness", "springref_rad", "damping"):
        assert compiled["joints"]["tongs_hinge"][field] == pytest.approx(joint[field])
    hinge = model.joint("object_tongs_hinge")
    q, v = int(hinge.qposadr[0]), int(hinge.dofadr[0])
    assert model.nu == 0
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("reference_initial").id)
    assert data.qpos[q] == pytest.approx(.148)
    data.qpos[q] = joint["springref_rad"] + .1
    data.qvel[v] = .2
    mujoco.mj_forward(model, data)
    assert data.qfrc_passive[v] == pytest.approx(-joint["stiffness"] * .1 - joint["damping"] * .2)
    mujoco.mj_resetDataKeyframe(model, data, model.key("reference_initial").id)
    for _ in range(300):
        mujoco.mj_step(model, data)
    assert not data.warning.number.any()
    assert data.qpos[q] == pytest.approx(joint["springref_rad"], abs=.002)
    assert abs(data.qvel[v]) < .01
    # The compilation audit must reject a lost spring, not just echo config values.
    xml = ET.parse(path)
    xml.find(".//joint[@name='object_tongs_hinge']").set("stiffness", "0")
    xml.write(path)
    with pytest.raises(ValueError, match="stiffness"):
        verify_compilation(path, structure["bodies"], {}, structure)
