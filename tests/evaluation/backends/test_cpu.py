"""Native backend boundary checks; each SDK remains an optional dependency."""

import numpy as np
import pytest

mujoco = pytest.importorskip('mujoco')

from h2r_bench.evaluation.backends.cpu import AffineActuators, Audit, materialize_cpu_scene


@pytest.fixture
def source(tmp_path):
    path = tmp_path / 'source.xml'
    path.write_text('''<mujoco model="native_boundary"><compiler angle="radian"/>
      <option timestep="0.002" gravity="0 0 -9.81"/>
      <worldbody>
        <geom name="floor" type="plane" size="1 1 .1"/>
        <body name="object" pos="0 0 2" quat=".7071067812 0 .7071067812 0">
          <freejoint name="object_free"/>
          <inertial mass=".5" pos=".02 .01 0" diaginertia=".003 .004 .005"/>
          <geom name="object_shape" type="box" size=".04 .05 .06"/>
          <body name="object_tip" pos=".1 .02 0"/>
        </body>
        <body name="robot" pos=".3 0 1" euler=".1 .2 .3">
          <joint name="hinge" axis="0 1 0" range="-1 1" damping=".3" armature=".02" actuatorfrcrange="-.7 .7"/>
          <inertial mass=".2" pos="0 .01 0" diaginertia=".001 .002 .0025"/>
          <geom name="robot_shape" type="sphere" size=".03"/>
          <body name="tip" pos=".1 .02 .03"/>
          <body name="slider" pos="0 0 .2">
            <joint name="slide" type="slide" axis="1 0 0" range="-.1 .1" damping=".1" armature=".01"/>
            <inertial mass=".1" pos=".01 0 0" diaginertia=".001 .001 .001"/>
            <geom name="slider_shape" type="box" size=".01 .01 .01"/>
          </body>
        </body>
      </worldbody>
      <actuator>
        <general biastype="affine" name="slide_motor" joint="slide" gainprm="4" biasprm=".2 -4 .5" ctrlrange="-.1 .1" forcerange="-.5 .5"/>
        <general biastype="affine" name="hinge_motor" joint="hinge" gainprm="3" biasprm=".1 -3 .9" ctrlrange="-1 1" forcerange="-2 2"/>
      </actuator>
    </mujoco>''')
    return path, mujoco.MjModel.from_xml_path(str(path))


def test_affine_source_law_and_both_force_limits(source):
    _, model = source
    servo = AffineActuators(model)
    q = np.tile(model.qpos0, (3, 1))
    q[:, -2:] = [[.1, .02], [-.3, .08], [0, -.04]]
    v = np.zeros((3, model.nv))
    v[:, -2:] = [[.2, -.3], [-.5, 1.2], [.1, .5]]
    controls = np.array([[9, -9], [-9, 9], [.03, .1]])
    force = servo.forces(controls, q, v)
    for i in range(3):
        data = mujoco.MjData(model)
        data.qpos[:], data.qvel[:], data.ctrl[:] = q[i], v[i], controls[i]
        mujoco.mj_forward(model, data)
        np.testing.assert_allclose(force[i], data.qfrc_actuator[servo.dq], atol=1e-12)
    assert np.max(np.abs(force[:, 1])) == .7  # joint limit follows actuator limit


def test_unisim_motrixsim_initializes_all_free_roots_and_worlds(source, tmp_path):
    pytest.importorskip('unisim')
    pytest.importorskip('motrixsim')
    import xml.etree.ElementTree as ET
    from h2r_bench.evaluation.backends.unisim_cpu import UniSimCpuRuntime

    path, _ = source
    tree = ET.parse(path)
    tree.find('option').set('timestep', str(1 / 240))
    tree.find('worldbody').append(ET.fromstring('''<body name="second" pos="1 0 2">
      <freejoint name="second_free"/><geom type="box" size=".03 .04 .05" mass=".2"/>
    </body>'''))
    tree.write(path)
    model = mujoco.MjModel.from_xml_path(str(path))
    output = tmp_path / 'multi-root'
    output.mkdir()
    names = ['object', 'object_tip', 'robot', 'second']
    materialized = materialize_cpu_scene(path, model, output)
    audit = Audit('motrixsim')
    runtime = UniSimCpuRuntime(materialized, model, 2, names, audit, workers=2)
    try:
        q = np.tile(model.qpos0, (2, 1))
        v = np.zeros((2, model.nv))
        for name in ('object_free', 'second_free'):
            joint = model.joint(name)
            q[:, joint.qposadr[0]:joint.qposadr[0] + 3] += [[.1, .2, .3], [-.2, -.1, .4]]
            v[:, joint.dofadr[0]:joint.dofadr[0] + 3] = [[.1, .2, -.3], [-.3, -.2, .1]]
        runtime.initialize(q, v)
        actual_q, actual_v, time = runtime.state()
        np.testing.assert_allclose(actual_q, q, atol=2e-7, rtol=0)
        np.testing.assert_allclose(actual_v, v, atol=2e-7, rtol=0)
        np.testing.assert_array_equal(time, [0, 0])
        states = runtime.bodies()
        data = mujoco.MjData(model)
        for k in range(2):
            data.qpos[:], data.qvel[:] = q[k], v[k]
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            mujoco.mj_comVel(model, data)
            for name in names:
                i = model.body(name).id
                row = states[name][k]
                np.testing.assert_allclose(row[:3], data.xpos[i], atol=2e-6, rtol=0)
                assert abs(np.dot(row[3:7], data.xquat[i])) == pytest.approx(1, abs=2e-6)
                velocity = np.zeros(6)
                mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_XBODY, i, velocity, 0)
                np.testing.assert_allclose(row[7:], np.r_[velocity[3:], velocity[:3]], atol=2e-6, rtol=0)
        runtime.step(np.zeros((2, model.nu)))
        assert np.isfinite(runtime.state()[0]).all()
        np.testing.assert_allclose(runtime.state()[2], model.opt.timestep, atol=1e-9, rtol=0)
    finally:
        runtime.close()


def test_materialization_preserves_passive_and_contact_parameters(source, tmp_path):
    path, model = source
    model.jnt_solref[1:] = [.03, .8]
    model.dof_solimp[6:] = [.85, .97, .003, .4, 3]
    model.geom_solmix[:] = .7
    model.geom_priority[:] = 2
    output = tmp_path / 'materialized'
    output.mkdir()
    actual = mujoco.MjModel.from_xml_path(str(materialize_cpu_scene(path, model, output)))
    for field in ('body_mass', 'body_inertia', 'dof_damping', 'dof_armature',
                  'dof_frictionloss', 'jnt_solref', 'dof_solimp', 'geom_friction',
                  'geom_solref', 'geom_solimp', 'geom_solmix', 'geom_priority'):
        np.testing.assert_allclose(getattr(actual, field), getattr(model, field), atol=1e-12)
