"""UniSim tensor readback, control order and force payloads at the host/device boundary."""

from types import SimpleNamespace

import numpy as np
import pytest

from h2r_bench.evaluation.backends.unisim import PhysicsBatch


def test_mjwarp_state_readback_selects_tracked_columns_and_returns_copies():
    torch = pytest.importorskip("torch")
    fields = {
        "qpos": torch.tensor([[1., 2.], [3., 4.]]),
        "qvel": torch.tensor([[5.], [6.]]),
        "time": torch.tensor([.1, .2]),
        "sensordata": torch.arange(16, dtype=torch.float32).reshape(2, 8),
    }
    physics = PhysicsBatch.__new__(PhysicsBatch)
    physics.count, physics.simulator, physics._state_packs = 2, "mjwarp", {}
    physics.body_columns = {"body": np.array([3, 1, 7])}
    physics.backend = SimpleNamespace(get_state_views=lambda names: fields)
    state = physics._read_state(("body",))
    expected = (fields["qpos"].numpy(), fields["qvel"].numpy(), fields["time"].numpy()[:, None],
                fields["sensordata"].numpy()[:, [3, 1, 7]])
    for actual, value in zip(state, expected):
        np.testing.assert_array_equal(actual, value)
    previous = tuple(value.copy() for value in state)
    fields["qpos"].add_(10)
    assert physics._read_state(())[3].shape == (2, 0)
    for actual, value in zip(state, previous):
        np.testing.assert_array_equal(actual, value)


def test_mjwarp_step_orders_controls_and_waits_for_completion():
    torch = pytest.importorskip("torch")
    calls, waits = [], []

    class Backend:
        def step_tensor(self, control, nsteps):
            calls.append((control.clone(), nsteps))
            return {"completion": SimpleNamespace(wait_before_read=lambda: waits.append(True))}

    physics = PhysicsBatch.__new__(PhysicsBatch)
    physics.simulator, physics.ctrl_indices = "mjwarp", [1, 0]
    physics.scalar_columns, physics.pose_servos = [0, 1], {}
    physics._control_host = np.empty((2, 2), dtype=np.float64)
    physics._control = torch.empty((2, 2), dtype=torch.float32)
    physics.backend = Backend()
    physics.step(np.array([[1., 2.], [3., 4.]]))
    physics.step(np.array([[5., 6.], [7., 8.]]))
    assert [nsteps for _, nsteps in calls] == [1, 1] and waits == [True, True]
    np.testing.assert_array_equal(calls[0][0].numpy(), [[2., 1.], [4., 3.]])
    np.testing.assert_array_equal(calls[1][0].numpy(), [[6., 5.], [8., 7.]])


def test_force_packets_carry_each_tick_wrench_as_float32():
    torch = pytest.importorskip("torch")
    pytest.importorskip("unisim")
    submitted = []

    class Backend:
        def get_body_ids(self, names):
            return np.array([1], dtype=np.int32)

        def apply_interval_randomization(self, plan):
            submitted.append(tuple(op.payload.clone() for op in plan.ops))

    physics = PhysicsBatch.__new__(PhysicsBatch)
    physics.count, physics.force_bodies, physics.force_object_ids = 2, (), {}
    physics.backend = Backend()
    physics.model = SimpleNamespace(
        nbody=2, body_parentid=np.array([-1, 0]),
        body=lambda name: SimpleNamespace(id=1) if name == "object" else None)
    physics._set_force_bodies(("object",))
    physics.samples = None
    physics.disturbance = {}
    values = [np.array([[1., 2., 3., 4., 5., 6.]]), np.array([[7., 8., 9., 10., 11., 12.]])]
    physics._disturbance_wrenches = lambda i, tick: values[tick]
    for tick in range(2):
        physics.apply_forces(tick, [False, False])
    for tick, (force, torque) in enumerate(submitted):
        expected = np.broadcast_to(values[tick][None], (2, 1, 6)).astype(np.float32)
        assert force.dtype == torque.dtype == torch.float32
        np.testing.assert_array_equal(force.numpy(), expected[..., :3])
        np.testing.assert_array_equal(torque.numpy(), expected[..., 3:])
