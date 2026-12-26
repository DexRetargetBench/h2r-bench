"""The MotrixSim backend: the exported scene keeps the compiled physics, and one step agrees with MuJoCo."""

import xml.etree.ElementTree as ET

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
motrixsim = pytest.importorskip("motrixsim")

from h2r_bench.evaluation.backends.motrix import JointServos, bounding_box, export_scene, hull_vertices  # noqa: E402

TETRAHEDRON = "0 0 0  .02 0 0  0 .02 0  0 0 .02"


@pytest.fixture
def scene(tmp_path):
    path = tmp_path / "source.xml"
    path.write_text(f'''<mujoco><compiler angle="radian"/><option timestep=".004" cone="elliptic" integrator="implicitfast"/>
      <asset><mesh name="part" vertex="{TETRAHEDRON}"/></asset>
      <worldbody><geom name="floor" type="plane" size="1 1 .1" solref=".03 1"/>
        <body name="object" pos="0 0 1"><freejoint name="object_free"/>
          <inertial mass=".5" pos=".02 .01 0" diaginertia=".003 .004 .005"/>
          <geom name="part" type="mesh" mesh="part" pos=".01 0 0" quat=".8 .6 0 0" friction=".7 .01 .001" condim="4"/>
          <geom name="drawn" type="box" size=".1 .1 .1" contype="0" conaffinity="0"/></body>
        <body name="robot" pos=".3 0 1" quat=".9 .1 .3 .3" gravcomp="1">
          <joint name="slide" type="slide" axis="1 0 0" range="-.1 .1" damping=".1" armature=".2" frictionloss=".01"/>
          <inertial mass=".2" pos="0 .01 0" diaginertia=".001 .002 .0025"/>
          <geom name="palm" type="sphere" size=".03"/>
          <body name="link" pos="0 0 .2"><joint name="hinge" axis="0 1 0" pos="0 0 -.02" stiffness=".5" springref=".1"
              damping=".01" armature=".003" actuatorfrcrange="-.7 .7"/>
            <inertial mass=".1" pos=".01 0 0" diaginertia=".001 .001 .001"/></body></body></worldbody>
      <actuator>
        <position name="hinge_servo" joint="hinge" kp="9" kv=".3" ctrlrange="-1 1" forcerange="-2 2"/>
        <position name="slide_servo" joint="slide" kp="40" kv="4" ctrlrange="-.1 .1"/></actuator></mujoco>''')
    return path, mujoco.MjModel.from_xml_path(str(path))


def test_the_export_keeps_the_compiled_physics(scene, tmp_path):
    source, model = scene
    copy = mujoco.MjModel.from_xml_path(str(export_scene(source, model, tmp_path)))
    for field in ("body_mass", "body_inertia", "body_ipos", "body_gravcomp", "jnt_pos", "jnt_axis", "jnt_range",
                  "jnt_solref", "jnt_stiffness", "dof_damping", "dof_armature", "dof_frictionloss", "dof_solimp",
                  "qpos_spring", "actuator_gainprm", "actuator_biasprm"):
        np.testing.assert_allclose(getattr(copy, field), getattr(model, field), atol=1e-9, err_msg=field)
    assert [copy.geom(i).name for i in range(copy.ngeom)] == ["floor", "part", "palm"]  # Without the visual geom.
    for name in ("floor", "part", "palm"):
        for field in ("friction", "solref", "solimp", "condim", "contype", "conaffinity", "margin"):
            np.testing.assert_allclose(getattr(copy.geom(name), field), getattr(model.geom(name), field))
    # The hinge's force limit is the tighter one of its actuator and its joint.
    np.testing.assert_allclose(copy.actuator_forcerange[0], [-.7, .7])


def test_a_dropped_hull_is_replaced_by_its_bounding_box(scene, tmp_path):
    source, model = scene
    exported = export_scene(source, model, tmp_path, boxes=["part"])
    assert ET.parse(exported).find(".//geom[@name='part']").get("type") == "box"
    copy, data, original = mujoco.MjModel.from_xml_path(str(exported)), None, mujoco.MjData(model)
    data = mujoco.MjData(copy)
    mujoco.mj_kinematics(model, original)
    mujoco.mj_kinematics(copy, data)
    vertices = hull_vertices(model, model.geom("part").dataid[0])
    world = vertices @ original.geom("part").xmat.reshape(3, 3).T + original.geom("part").xpos
    local = (world - data.geom("part").xpos) @ data.geom("part").xmat.reshape(3, 3)
    np.testing.assert_allclose(np.abs(local).max(axis=0), copy.geom("part").size, atol=1e-6)
    assert np.linalg.det(bounding_box(vertices)[1]) == pytest.approx(1)


def test_the_recorded_servo_force_is_the_one_mujoco_applies(scene):
    _, model = scene
    servos, data, rng = JointServos(model), mujoco.MjData(model), np.random.default_rng(0)
    for _ in range(5):
        data.qpos[7:], data.qvel[6:], data.ctrl[:] = rng.normal(0, .1, 2), rng.normal(0, 1, 2), rng.normal(0, 1, 2)
        mujoco.mj_forward(model, data)
        np.testing.assert_allclose(servos.forces(data.ctrl[None], data.qpos[None], data.qvel[None])[0],
                                   data.qfrc_actuator[servos.dq], atol=1e-12)


def test_centimetre_sized_hulls_collide(tmp_path):
    """MotrixSim 1.0.0 missed most of such contacts; an upgrade or downgrade must not bring that back."""
    rng, found = np.random.default_rng(0), 0
    for i in range(20):
        a, b = (rng.normal(size=(40, 3)) for _ in range(2))
        a, b = (.008 * v / np.linalg.norm(v, axis=1, keepdims=True) for v in (a, b))  # Balls of 8 mm radius.
        direction = rng.normal(size=3)
        offset = .0145 * direction / np.linalg.norm(direction)  # They overlap by up to 1.5 mm.
        text = [" ".join(f"{x:.9g}" for x in v.reshape(-1)) for v in (a, b)]
        path = tmp_path / f"{i}.xml"
        path.write_text(f'''<mujoco><option timestep=".003" gravity="0 0 0"/>
          <asset><mesh name="a" vertex="{text[0]}"/><mesh name="b" vertex="{text[1]}"/></asset><worldbody>
          <body><freejoint/><inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/><geom type="mesh" mesh="a"/></body>
          <body pos="{offset[0]} {offset[1]} {offset[2]}"><freejoint/><inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <geom type="mesh" mesh="b"/></body></worldbody></mujoco>''')
        reference = mujoco.MjModel.from_xml_path(str(path))
        state = mujoco.MjData(reference)
        mujoco.mj_forward(reference, state)
        if not state.ncon or state.contact.dist.min() > -2e-4:
            continue
        model = motrixsim.load_model(str(path))
        data = motrixsim.SceneData(model)
        model.step(data)
        assert np.ravel(model.get_contact_query(data).num_contacts)[0] > 0
        found += 1
    assert found >= 10
