"""Lagged controller observations keep the reference SciPy semantics."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation, Slerp

from h2r_bench.evaluation.observations import Observations, interpolate_quaternion
from h2r_bench.evaluation.randomization import Samples, default_dr, resolve_dr


def test_closed_form_slerp_matches_scipy_including_sign():
    rng = np.random.default_rng(0)
    quaternions = rng.normal(size=(200, 2, 4))
    quaternions[:5, 1] = quaternions[:5, 0]  # Identical endpoints.
    quaternions[5:10, 1] = -quaternions[5:10, 0]  # Antipodal representation of one rotation.
    for (a, b), fraction in zip(quaternions, rng.random(200)):
        expected = Slerp([0, 1], Rotation.from_quat(np.array([a, b])[:, [1, 2, 3, 0]]))(fraction).as_quat()[[3, 0, 1, 2]]
        np.testing.assert_allclose(interpolate_quaternion(a, b, fraction), expected, atol=1e-12, rtol=0)


def test_each_lagged_group_sees_its_interpolated_past_state():
    mujoco = pytest.importorskip("mujoco")
    model = mujoco.MjModel.from_xml_string('''<mujoco><compiler angle="radian"/>
      <worldbody>
        <body name="object_bottom"><freejoint name="object_free"/>
          <geom type="box" size=".1 .1 .1" mass="1"/>
          <body name="object_top" pos="0 0 .2"><joint name="object_hinge" axis="0 1 0"/>
            <geom type="box" size=".05 .05 .1" mass=".3"/></body></body>
        <body name="robot" pos="1 0 0"><joint name="wrist" type="slide" axis="1 0 0"/>
          <geom type="sphere" size=".03" mass=".2"/>
          <body name="finger_body" pos="0 0 .1"><joint name="finger" axis="0 1 0"/>
            <geom type="box" size=".01 .01 .1" mass=".1"/></body></body>
      </worldbody></mujoco>''')
    names = ["wrist", "finger"]
    physics = SimpleNamespace(
        model=model, effective_models=None, names=names,
        task={"semantics": {"joint_names": names, "joint_units": ["m", "rad"], "joint_groups": {}, "hands": {"right": {
                  "arm": {"joints": ["wrist"], "control": "position"},
                  "fingers": {"joints": ["finger"], "control": "position"}}}},
              "object": {"roots": {"bottom": {"joint": "object_free"}}, "joints": {"hinge": "object_hinge"}}},
        q_indices=[int(model.joint(name).qposadr[0]) for name in names],
        dq_indices=[int(model.joint(name).dofadr[0]) for name in names],
        object_indices=[int(model.joint("object_hinge").qposadr[0])],
        object_vel_indices=[int(model.joint("object_hinge").dofadr[0])],
        qpos=np.zeros((1, model.nq)), qvel=np.zeros((1, model.nv)))
    settings = default_dr()
    for term in settings["shared"].values():
        term["enabled"] = False
    lags = {"object": .025, "wrist": .01, "hand": 0.}
    settings["shared"]["observation_lag"].update(enabled=True, range_s=[0, .04], groups=list(lags))
    sample = Samples("synthetic-task", 11, resolve_dr(settings, "sim-dr", "mujoco"))
    sample.observation_lags = lambda: dict(lags)
    observations = Observations(physics, sample, 0)
    # Every coordinate moves linearly in time; the free root keeps a unit quaternion.
    for tick in range(6):
        physics.qpos[0] = tick * .1
        physics.qpos[0, 3:7] = Rotation.from_rotvec([0, 0, tick * .1]).as_quat()[[3, 0, 1, 2]]
        frame = observations.frame({"tick": tick, "time_s": tick * .01, "bodies": {"object_bottom": None}})
    # At 0.05 s the object is seen at 0.025 s, the wrist at 0.04 s and the fingers now.
    np.testing.assert_allclose(frame["object_q"], [.25])
    np.testing.assert_allclose(frame["robot_q"], [.4, .5])
    np.testing.assert_allclose(frame["bodies"]["object_bottom"][:3], [.25] * 3)
    expected = Rotation.from_rotvec([0, 0, .25]).as_quat()[[3, 0, 1, 2]]
    np.testing.assert_allclose(frame["bodies"]["object_bottom"][3:7], expected, atol=1e-12)
