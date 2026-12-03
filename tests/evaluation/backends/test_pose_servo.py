"""UniSim's floating-root servo, which drives every pose joint, against the control law the bench documents.

The law (docs/evaluation-protocol.md): F = kp_t (p* - p) - kd_t v, a world force at the body origin; tau =
kp_r Log(q^-1 q*) - kd_r w, a body-frame torque, on the shortest arc, with a 180-degree tie turning towards the
first nonzero imaginary component made positive. Both are the free joint's generalized forces (MuJoCo
qfrc_applied). This is the bench's only copy of the law; it pins the pinned UniSim commit's servo.
"""

import os

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
torch = pytest.importorskip("torch")
pytest.importorskip("unisim")

DT = 1 / 300
GAINS = (300.0, 60.0, 20.0, 4.0)  # kp_t, kd_t, kp_r, kd_r
# A body whose centre of mass and principal axes are off its frame, so origin and centre differ.
MODEL = f"""<mujoco><option timestep="{DT!r}" integrator="implicitfast" gravity="0 0 0"/><worldbody>
  <body name="carriage" pos=".1 -.2 .3"><freejoint name="root"/>
    <inertial pos=".02 -.03 .05" quat=".9 .1 .3 .2" mass="2" diaginertia=".2 .25 .3"/>
    <body name="hand" pos=".05 0 .1"><geom type="box" size=".02 .03 .04" mass=".5" contype="0" conaffinity="0"/></body>
  </body></worldbody></mujoco>"""


def multiply(a, b):
    return np.r_[a[0] * b[0] - a[1:] @ b[1:], a[0] * b[1:] + b[0] * a[1:] + np.cross(a[1:], b[1:])]


def law(qpos, qvel, target):
    """The documented generalized force of one free joint."""
    kp_t, kd_t, kp_r, kd_r = GAINS
    quaternion = qpos[3:] / np.linalg.norm(qpos[3:])
    relative = multiply(quaternion * [1, -1, -1, -1], target[3:] / np.linalg.norm(target[3:]))
    if relative[0] < 0 or (relative[0] == 0 and relative[1:][np.flatnonzero(relative[1:])[0]] < 0):
        relative = -relative
    norm = np.linalg.norm(relative[1:])
    error = 2 * np.arctan2(norm, relative[0]) * relative[1:] / norm if norm > 0 else np.zeros(3)
    return np.r_[kp_t * (target[:3] - qpos[:3]) - kd_t * qvel[:3], kp_r * error - kd_r * qvel[3:]]


def unit(rotvec):
    angle = np.linalg.norm(rotvec)
    return np.r_[np.cos(angle / 2), np.sin(angle / 2) * np.asarray(rotvec) / angle] if angle else np.array([1., 0, 0, 0])


START_QUAT = unit([.4, -.9, .7])
TARGET_QUAT = multiply(START_QUAT, unit([1.1, .3, -.6]))
CASES = {  # initial orientation, initial velocity, target
    "general": (START_QUAT, [.1, -.2, .3, .5, -.4, .2], np.r_[.2, -.1, .4, TARGET_QUAT]),
    "target on the other hemisphere": (START_QUAT, [.1, -.2, .3, .5, -.4, .2], np.r_[.2, -.1, .4, -TARGET_QUAT]),
    "exactly 180 degrees": (np.array([1., 0, 0, 0]), [0.] * 6, np.r_[.1, -.2, .3, 0, 0, 0, -1]),
    "179 degrees": (START_QUAT, [0.] * 6, np.r_[.1, -.2, .3, multiply(START_QUAT, unit(np.radians(179) * np.array(
        [1, 1, 0]) / np.sqrt(2)))]),
}


def unisim_rollout(path, simulator, start, target, steps):
    from unisim import create_backend
    from unisim.floating_root_servo import FloatingRootServoConfig
    from unisim.scene import SceneCfg

    # The bench's MuJoCo options for a task with pose joints.
    options = ({"tracked_body_names": ["carriage", "hand"], "refresh_pre_step_body_state": False}
               if simulator == "mujoco" else {})
    backend = create_backend(simulator, scene=SceneCfg(model_file=str(path)), num_envs=1, sim_dt=DT,
                             body_state_required=True, base_name="carriage", **options)
    try:
        backend.materialize()
        backend.configure_floating_root_servo(FloatingRootServoConfig(
            body_name="carriage", kp_t=GAINS[0], kd_t=GAINS[1], kp_r=GAINS[2], kd_r=GAINS[3]))
        device = backend.get_state_views("qpos")["qpos"].device
        q, v = (torch.tensor(np.asarray(x)[None], dtype=torch.float32, device=device) for x in start)
        if simulator == "mjwarp":
            backend.set_state_tensor_mask(torch.ones(1, dtype=torch.bool, device=device), q, v, full_refresh=True)
        else:
            backend.set_state_tensor(torch.arange(1, device=device), q, v)
        backend.set_floating_root_servo_target("carriage", target)
        states = []
        for _ in range(steps):
            result = backend.step_tensor(torch.zeros((1, 0), dtype=torch.float32, device=device), 1)
            if result is not None and result.get("completion") is not None:
                result["completion"].wait_before_read()
            if simulator == "mujoco":  # Full precision, as the bench reads it.
                state = backend.get_physics_state_layout().split_state(backend.get_physics_state())
                states.append(np.r_[state.qpos[0], state.qvel[0]])
            else:
                views = backend.get_state_views(("qpos", "qvel"))
                states.append(np.r_[views["qpos"][0].cpu().numpy(), views["qvel"][0].cpu().numpy()].astype(float))
            wrench = backend.get_floating_root_servo_wrench("carriage")
        host = lambda x: x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)  # noqa: E731
        return np.array(states), np.r_[host(wrench.force)[0], host(wrench.torque)[0]]
    finally:
        backend.close()


@pytest.mark.parametrize("simulator", ["mujoco", "mjwarp"])
@pytest.mark.parametrize("case", list(CASES))
def test_unisim_servo_follows_the_documented_law(tmp_path, simulator, case):
    if simulator == "mjwarp" and not os.environ.get("H2R_TEST_GPU"):
        pytest.skip("set H2R_TEST_GPU=1 for GPU batch checks")
    quaternion, velocity, target = (np.asarray(x, dtype=float) for x in CASES[case])
    start = (np.r_[.1, -.2, .3, quaternion].astype(np.float32).astype(float), np.asarray(velocity, np.float32).astype(float))
    path = tmp_path / "model.xml"
    path.write_text(MODEL)
    steps = 30
    actual, wrench = unisim_rollout(path, simulator, start, target, steps)
    # The same physics in plain MuJoCo, with the documented law written to qfrc_applied before each step.
    model = mujoco.MjModel.from_xml_string(MODEL)
    data = mujoco.MjData(model)
    data.qpos[:], data.qvel[:] = start
    expected, force = [], None
    for _ in range(steps):
        force = law(data.qpos.copy(), data.qvel.copy(), target)
        data.qfrc_applied[:] = force
        mujoco.mj_step(model, data)
        expected.append(np.r_[data.qpos, data.qvel])
    # UniSim evaluates the servo in its global float32 on both backends; the reference is float64.
    tolerance = 1e-5 if simulator == "mujoco" else 1e-4
    np.testing.assert_allclose(actual, np.array(expected), atol=tolerance, rtol=0)
    np.testing.assert_allclose(wrench, force, atol=tolerance * 1e3, rtol=tolerance)  # The last step's servo output.
    assert np.abs(actual[-1] - actual[0]).max() > 1e-3  # The servo moved the body.
