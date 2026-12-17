"""Clock, ownership and failure isolation without an optional simulator."""
import json
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
import pytest

from h2r_io.arrays import read_arrays

from h2r_bench.evaluation import episode
from h2r_bench.evaluation.backends.unisim import PhysicsBatch
from h2r_bench.evaluation.protocol import encode
from h2r_bench.evaluation.recording import FLOAT32_CLOCK, physics_time_grid, read_physical


@pytest.fixture
def batch(tmp_path, monkeypatch, physics_backend, task_view, start_request):
    monkeypatch.setattr(episode, "PhysicsBatch", physics_backend)
    task = task_view()
    result = episode.Episodes(tmp_path, task, "mujoco", [11, 23], tmp_path / "run")
    result.start(start_request(task, result.ids))
    yield result
    result.close()


def command(batch, tick):
    return {"type": "step", "commands": {
        identity: {"tick": tick, "joint_targets": {"wrist": 2.0, "finger": 2.0}}
        for identity, done in zip(batch.ids, batch.done) if not done}}


def test_fixed_endpoint_and_native_target_limits(batch):
    batch.step(command(batch, 0))
    result = batch.step(command(batch, 4))
    assert result["done"]
    assert batch.physics.steps == 8
    assert (batch.manifest["control_steps"], batch.manifest["physics_ticks"]) == (2, 8)
    assert batch.manifest["record_stride_ticks"] == 4
    for identity in batch.ids:
        data = read_arrays(batch.output / identity / "physical.npz")
        # Only the 30 Hz metric grid is recorded, its states at float32.
        np.testing.assert_array_equal(data["tick"], [0, 4, 8])
        np.testing.assert_allclose(data["robot_q"][-1], [0.16, 0.08], rtol=1e-6)


def delayed_task(task_view, **clock):
    task = task_view(**clock)
    hand = {"wrist_body": "top", "wrist_frame_in_body": [0, 0, 0, 1, 0, 0, 0],
            "arm": {"joints": ["wrist"], "control": "position"},
            "fingers": {"joints": ["finger"], "control": "position"}}
    task["semantics"].update(joint_groups={}, command_delay_s={"arm": .09, "fingers": 0}, hands={"right": hand})
    return task


def test_arm_delay_on_physics_clock_and_immediate_fingers(tmp_path, monkeypatch, physics_backend,
                                                         task_view, start_request):
    monkeypatch.setattr(episode, "PhysicsBatch", physics_backend)
    task = delayed_task(task_view, dt_s=1 / 300, end_tick=30)
    batch = episode.Episodes(tmp_path, task, "mujoco", [11], tmp_path / "run")
    try:
        hello = batch.hello()
        assert dict(zip(hello["joint_names"], hello["joint_command_delay_s"], strict=True)) == {
            "wrist": .09, "finger": 0}
        batch.start(start_request(task, batch.ids))
        for tick in (0, 10, 20):
            batch.step(command(batch, tick))
        data = read_arrays(batch.output / "seed-11/physical.npz")
        np.testing.assert_allclose(data["robot_q"], [[0, 0], [0, .1], [0, .2], [.06, .3]], rtol=1e-6)
        controls = read_arrays(batch.output / "seed-11/controls.npz")
        np.testing.assert_array_equal(controls["targets"], np.full((3, 2), 2))
        recorded = json.loads((batch.output / "run.json").read_text())["command_delay"]["seed-11"]["right"]
        assert recorded["arm"]["ticks"] == 27 and recorded["fingers"]["ticks"] == 0
    finally:
        batch.close()


def test_fractional_nominal_delay_rejected_at_start(tmp_path, monkeypatch, physics_backend, task_view,
                                                    start_request):
    monkeypatch.setattr(episode, "PhysicsBatch", physics_backend)
    task = delayed_task(task_view)  # 120 Hz
    batch = episode.Episodes(tmp_path, task, "mujoco", [11], tmp_path / "run")
    try:
        with pytest.raises(ValueError, match="command_delay_s.arm.*multiple"):
            batch.start(start_request(task, batch.ids))
        assert not batch.started and batch.physics.steps == 0
    finally:
        batch.close()


def test_an_unknown_backend_is_rejected_before_any_output(tmp_path, task_view):
    output = tmp_path / 'run'
    with pytest.raises(ValueError):
        episode.Episodes(tmp_path, task_view(), 'other-engine', [11], output)
    assert not output.exists()


def test_start_errors_name_the_field_and_the_declared_method(tmp_path, monkeypatch, physics_backend, task_view,
                                                             start_request):
    monkeypatch.setattr(episode, "PhysicsBatch", physics_backend)
    task = task_view()
    batch = episode.Episodes(tmp_path, task, "mujoco", [11, 23], tmp_path / "run", method="declared")
    try:
        request = start_request(task, batch.ids)
        with pytest.raises(ValueError, match="start.binding.method 'fixture' differs from the method 'declared'"):
            batch.start(request)
        request["binding"]["method"] = "declared"
        with pytest.raises(ValueError, match=r"start.initial_robot has missing \['seed-23'\]"):
            batch.start({**request, "initial_robot": {"seed-11": request["initial_robot"]["seed-11"]}})
        with pytest.raises(ValueError, match=r"bodies \['hand'\] are not in hello.observation.bodies"):
            batch.start({**request, "requirements": {**request["requirements"], "bodies": ["hand"]}})
        assert not batch.started
        batch.start(request)
        with pytest.raises(ValueError, match="already started"):
            batch.step(request)
        with pytest.raises(ValueError, match=r"step.commands.seed-11.tick is 3, the current tick is 0"):
            batch.step({"type": "step", "commands": {identity: {"tick": 3, "joint_targets": {"wrist": 0, "finger": 0}}
                                                     for identity in batch.ids}})
    finally:
        batch.close()


def test_bad_tick_cannot_advance_or_replace_an_episode(batch):
    batch.step(command(batch, 0))
    stale = command(batch, 4)
    stale["commands"][batch.ids[1]]["tick"] = 0
    with pytest.raises(ValueError, match="tick"):
        batch.step(stale)
    assert batch.physics.steps == batch.tick == 4
    forbidden = command(batch, 4)
    forbidden["object_q"] = [0]
    with pytest.raises(ValueError, match="fields"):
        batch.step(forbidden)
    assert batch.physics.steps == 4
    assert batch.control_steps == 1  # rejected requests are not control steps


def test_real_contacts_are_forwarded_and_unavailable_is_not_empty(batch):
    assert all(frame["contacts"] is None for frame in batch.frames()["episodes"])
    batch.contact_requested = True
    batch.state["contacts"] = [[{"body1": "hand", "body2": "bottom"}], []]
    message = batch.frames()
    assert message["episodes"][0]["contacts"]["records"] == batch.state["contacts"][0]
    assert message["episodes"][1]["contacts"] == {"solve_tick": None, "records": []}
    batch.log_frames(encode(message))
    assert not (batch.output / "contact_observations.jsonl").exists()  # The debugging log is off by default.
    batch.log_contact_observations = True
    batch.log_frames(encode(message))
    saved = json.loads((batch.output / "contact_observations.jsonl").read_text())
    assert saved == message
    assert not (batch.output / "controller_observations.jsonl").exists()


def test_observation_logs_append_the_exact_payload(batch):
    payload = encode(batch.frames())
    batch.contact_requested = batch.log_contact_observations = True
    batch.observations = [None, None]  # DR-perturbed controller observations are logged too.
    batch.log_frames(payload)
    batch.log_frames(payload)
    for name in ("contact_observations.jsonl", "controller_observations.jsonl"):
        assert (batch.output / name).read_bytes() == (payload + b"\n") * 2


def test_close_releases_all_streams_when_physics_close_fails(batch, monkeypatch):
    payload = encode(batch.frames())
    batch.contact_requested = True
    batch.log_frames(payload)
    streams = [*batch.streams, *batch.observation_streams.values()]

    def interrupted():
        raise OSError("close interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(batch.physics, "close", interrupted)
        with pytest.raises(OSError, match="close interrupted"):
            batch.close()
    assert all(stream.closed for stream in streams)


def test_state_is_read_only_where_records_and_frames_use_it(tmp_path, monkeypatch, physics_backend, task_view,
                                                           start_request):
    monkeypatch.setattr(episode, "PhysicsBatch", physics_backend)
    # Control every 3 ticks, recording every 4 ticks: neither grid follows the other.
    task = task_view()
    batch = episode.Episodes(tmp_path, task, "mujoco", [11], tmp_path / "run")
    try:
        frames = batch.start(start_request(task, batch.ids, bodies=["top"], contacts=True, control_dt_s=1 / 40))
        assert frames["episodes"][0]["contacts"] == {"solve_tick": None, "records": []}
        assert list(frames["episodes"][0]["bodies"]) == ["top"]  # Only the declared body.
        for tick in (0, 3, 6):
            frames = batch.step(command(batch, tick))
        assert frames["done"]
        reads = {s["tick"]: s for s in batch.physics.snapshots}
        assert sorted(reads) == list(range(9))  # Every tick is still checked.
        # The final, truncated control period still ends with a full frame.
        assert [t for t, s in reads.items() if s["contacts"]] == [0, 3, 6, 8]
        assert [t for t, s in reads.items() if s["forces"]] == [0, 3, 6, 8]
        assert {t: s["bodies"] for t, s in reads.items() if s["bodies"]} == {
            0: ("bottom", "top"), 3: ("top",), 4: ("bottom", "top"), 6: ("top",), 8: ("bottom", "top")}
        assert [r["tick"] for r in batch.records[0]] == [0, 4, 8]
    finally:
        batch.close()


def test_disabled_contact_observations_reject_requests_before_initialization(batch, tmp_path, monkeypatch,
                                                                            physics_backend, task_view, start_request):
    class WithoutContacts(physics_backend):
        def __init__(self, *args, observe_contacts):
            assert observe_contacts is False
            super().__init__(*args)

    monkeypatch.setattr(episode, "PhysicsBatch", WithoutContacts)
    task = task_view()
    config = OmegaConf.to_container(OmegaConf.load(batch.output / "resolved_config.yaml"))
    config["contact_sensing"] = {"enabled": False, "include_robot_robot": False}
    other = episode.Episodes(tmp_path, task, "mujoco", [11, 23], tmp_path / "no-contacts",
                             evaluation_config=config)
    try:
        observation = other.hello()["observation"]
        assert observation["contacts"] is False
        assert "contact_schema" not in observation and "contact_coverage" not in observation
        assert other.manifest["contact_observation_enabled"] is False
        request = start_request(task, other.ids)
        request["requirements"]["contacts"] = True
        with pytest.raises(ValueError, match="Unsupported physical observation"):
            other.start(request)
        assert not other.started and other.physics.steps == 0
        request["requirements"]["contacts"] = False
        frames = other.start(request)
        assert all(frame["contacts"] is None for frame in frames["episodes"])
        other.step(command(other, 0))
        other.step(command(other, 4))
        assert all(result["complete"] for result in other.results)
        assert not (other.output / "contact_observations.jsonl").exists()
        assert task == task_view()  # The task view itself is unchanged.
    finally:
        other.close()


def test_one_failed_seed_does_not_reset_or_end_the_other(batch):
    request = command(batch, 0)
    request["commands"][batch.ids[0]]["joint_targets"] = {"object_hinge": 10}
    batch.step(request)
    batch.step(command(batch, 4))
    first, second = batch.results
    assert first["reason"] == "invalid_control" and first["last_valid_tick"] == 0
    assert second["reason"] == "target_end" and second["coverage"] == 1
    assert len(batch.records[0]) == 1 and len(batch.records[1]) == 3
    summary = json.loads((batch.output / "run.json").read_text())
    assert summary["seeds"] == [11, 23] and len(summary["episodes"]) == 2


def test_disconnect_retains_physical_prefix(batch):
    batch.step(command(batch, 0))
    batch.fail_remaining("controller_disconnected")
    assert all(r["last_valid_tick"] == r["last_recorded_tick"] == 4 and not r["complete"] for r in batch.results)
    assert all((batch.output / identity / "physical.npz").is_file() for identity in batch.ids)


def test_each_finished_seed_reaches_the_manifest_immediately(batch):
    batch.step(command(batch, 0))
    batch.finish(0, "controller_disconnected")
    summary = json.loads((batch.output / "run.json").read_text())
    assert summary["episodes"][batch.ids[0]]["reason"] == "controller_disconnected"
    assert summary["episodes"][batch.ids[1]] is None
    batch.step(command(batch, 4))
    summary = json.loads((batch.output / "run.json").read_text())
    assert summary["status"] == "finished" and summary["episodes"][batch.ids[1]]["reason"] == "target_end"
    assert not (batch.output / "run.tmp.json").exists()


def test_interrupted_finalization_leaves_jsonl_prefix_readable(batch, monkeypatch):
    batch.step(command(batch, 0))

    def interrupted(stream, **arrays):
        stream.write(b"partial archive")
        raise OSError("write interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(episode.np, "savez_compressed", interrupted)
        with pytest.raises(OSError, match="write interrupted"):
            batch.finish(0, "controller_disconnected")
    directory = batch.output / batch.ids[0]
    assert not (directory / "physical.npz").exists()
    assert not (directory / ".physical.npz.tmp").exists()
    arrays, source = read_physical(directory)
    assert source == "JSONL prefix"
    np.testing.assert_array_equal(arrays["tick"], [0, 4])


def test_native_reset_cannot_be_recorded_as_task_progress(batch, monkeypatch):
    read = batch.physics.snapshot

    def reset_clock(**kwargs):
        state = read(**kwargs)
        state["physics_time_s"][0] = 0
        return state

    monkeypatch.setattr(batch.physics, "snapshot", reset_clock)
    batch.step(command(batch, 0))
    batch.step(command(batch, 4))
    assert batch.results[0]["reason"] == "physics_clock_changed"
    assert batch.results[0]["last_valid_tick"] == 0
    assert batch.results[1]["complete"]


def test_small_step_float32_clock_roundoff_is_not_a_reset(batch):
    task = {**batch.task, "dt_s": 1 / 510, "end_tick": 12002}
    value = np.float32(0)
    for _ in range(task["end_tick"]):
        value = np.float32(value + np.float32(task["dt_s"]))
    assert not np.isclose(value, task["end_tick"] * task["dt_s"], atol=1e-4, rtol=1e-5)
    batch.task = task
    batch.physics_times = physics_time_grid(task, FLOAT32_CLOCK)
    batch.tick = task["end_tick"]
    # One world really reset; the other only has accumulated clock roundoff.
    batch.state["physics_time_s"] = np.array([0, value], dtype=np.float32)
    batch._check()
    batch._record()
    assert batch.results[0]["reason"] == "physics_clock_changed"
    assert not batch.done[1]
    assert batch.records[1][-1]["physics_time_s"] == float(value)
    assert batch.records[1][-1]["tick"] == task["end_tick"]


@pytest.mark.parametrize("target", [10**500, 1e39])
def test_overflow_is_an_invalid_target_before_batched_stepping(target):
    physics = PhysicsBatch.__new__(PhysicsBatch)
    physics.names = physics.scalar_joints = ["joint"]
    physics.pose_joints, physics.width, physics.layout = [], 1, {"joint": (slice(0, 1), slice(0, 1))}
    with pytest.raises(ValueError, match="representable"):
        physics.targets({"joint": target})


@pytest.mark.parametrize("value,reason", [(np.nan, "non_finite_state"), (0, "invalid_body_pose")])
def test_invalid_wrist_pose_only_ends_affected_seed(batch, value, reason):
    batch.hands = {"right": {"wrist_body": "bottom", "wrist_frame_in_body": [0, 0, 0, 1, 0, 0, 0]}}
    batch.state["bodies"]["bottom"][0, 3:7] = value
    batch._check()
    batch._record()
    assert batch.results[0]["reason"] == reason
    assert batch.results[0]["last_valid_tick"] == 0  # The earlier check of this tick passed.
    assert not batch.done[1] and batch.last_valid[1] == 0
    assert batch.records[1][-1]["wrist_right_pose_wxyz"] == [0, 0, 0, 1, 0, 0, 0]


def test_cpu_snapshot_uses_current_q_without_recomputing_solver_forces(monkeypatch):
    from types import SimpleNamespace
    mujoco = pytest.importorskip("mujoco")
    model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody><body name="hand">
      <joint name="x" type="slide" axis="1 0 0"/>
      <joint name="rz" type="hinge" axis="0 0 1"/>
      <inertial pos=".2 0 0" mass="1" diaginertia=".1 .1 .1"/>
      <geom type="sphere" size=".1"/></body></worldbody>
      <sensor><framepos name="track_pos_w_hand" objtype="xbody" objname="hand"/>
      <framequat name="track_quat_w_hand" objtype="xbody" objname="hand"/>
      <framelinvel name="track_linvel_w_hand" objtype="xbody" objname="hand"/>
      <frameangvel name="track_angvel_w_hand" objtype="xbody" objname="hand"/></sensor></mujoco>''')
    state = SimpleNamespace(qpos=np.array([[.5, .6]]), qvel=np.array([[1., 2.]]), time=np.array([.1]))
    physics = PhysicsBatch.__new__(PhysicsBatch)
    physics.count, physics.simulator, physics._solve = 1, "mujoco", None
    physics.contacts = None
    physics.model, physics.kinematic_data = model, mujoco.MjData(model)
    physics.bodies, physics.force_sensors = ["hand"], ["last_force"]
    physics.q_indices = physics.dq_indices = [0, 1]
    physics.pose_joints = []
    physics.object_indices = physics.object_vel_indices = []
    physics.body_columns = {"hand": np.arange(model.nsensordata)}
    physics.backend = SimpleNamespace(get_physics_state_layout=lambda: SimpleNamespace(split_state=lambda _: state),
                                      get_physics_state=lambda: None)
    physics._readers = {"forces": SimpleNamespace(read_state_sensors=lambda: {
        "last_force": SimpleNamespace(numpy=lambda: np.array([[7.]]))})}

    def forbidden(*args):
        pytest.fail("Reading kinematics must not step or recompute dynamics")

    monkeypatch.setattr(mujoco, "mj_step", forbidden)
    monkeypatch.setattr(mujoco, "mj_forward", forbidden)
    result = physics.snapshot(bodies=("hand",), forces=True)
    np.testing.assert_allclose(result["bodies"]["hand"][0, :3], [.5, 0, 0])
    np.testing.assert_allclose(result["bodies"]["hand"][0, 3:7], [np.cos(.3), 0, 0, np.sin(.3)])
    np.testing.assert_array_equal(result["actuator_force"], [[7.]])
    np.testing.assert_array_equal(state.qpos, [[.5, .6]])


def test_invalid_initial_pose_only_rejects_that_seed(batch, tmp_path, start_request):
    request = start_request(batch.task, batch.ids)
    request["initial_robot"]["seed-11"] = {"object_hinge": 1}
    other = episode.Episodes(tmp_path, batch.task, "mujoco", [11, 23], tmp_path / "invalid-init")
    try:
        other.start(request)
        other.step(command(other, 0))
        other.step(command(other, 4))
        assert other.results[0]["reason"] == "invalid_initialization"
        assert other.records[0] == []
        assert other.results[1]["complete"]
        assert other.frames()["episodes"][0]["tick"] == 0
        # A pose that is no command leaves no record of controls.
        assert [(other.output / identity / "controls.npz").is_file() for identity in other.ids] == [False, True]
    finally:
        other.close()


def test_initial_collision_is_named_persisted_and_isolated(batch, tmp_path, start_request):
    from h2r_bench.evaluation.initialization import InitialCollisionError
    request = start_request(batch.task, batch.ids)
    request["initial_robot"]["seed-11"] = {**request["initial_robot"]["seed-11"], "wrist": .5}
    other = episode.Episodes(tmp_path, batch.task, "mujoco", [11, 23], tmp_path / "collision-init")
    collision = {"body_a": "world", "geom_a": "table", "body_b": "hand", "geom_b": "palm",
                 "penetration_m": .028, "position_m": [0, 0, 0]}
    def initial(targets, env_index=0):
        if targets["wrist"] == .5:
            raise InitialCollisionError(.02, [collision])
        return other.physics.targets(targets)
    other.physics.initialization = initial
    try:
        response = other.start(request)
        failed = response["episodes"][0]
        assert failed["reason"] == "initial_collision" and failed["complete"] is False
        assert "table" in failed["detail"] and "palm" in failed["detail"]
        assert failed["initialization_collision"]["collisions"] == [collision]
        assert failed["tick"] == 0 and other.records[0] == []
        for path in (other.output / "seed-11/result.json", other.output / "run.json"):
            assert "initial_collision" in path.read_text() and "palm" in path.read_text()
        # The rejected pose is recorded, without commands.
        controls = read_arrays(other.output / "seed-11/controls.npz")
        assert controls["initial"].tolist() == [.5, 0] and controls["tick"].size == 0
        other.step(command(other, 0))
        other.step(command(other, 4))
        assert other.results[1]["complete"]
    finally:
        other.close()


def test_recorded_controls_replay_the_run(batch, tmp_path):
    from h2r_bench.evaluation.submission import recorded_requests, same_arrays

    first, second = command(batch, 0), command(batch, 4)
    first["commands"]["seed-11"]["joint_targets"] = {"wrist": 0.1, "finger": 0.3}  # applied at float32
    second["commands"]["seed-23"]["joint_targets"] = {"wrist": 1.0}  # rejected: ends that seed
    batch.step(first)
    batch.step(second)
    controls = read_arrays(batch.output / "seed-11/controls.npz")
    assert controls["tick"].tolist() == [0, 4] and controls["initial"].tolist() == [0, 0]
    np.testing.assert_array_equal(controls["targets"], np.array([[0.1, 0.3], [2, 2]], dtype=np.float32))
    assert np.isnan(read_arrays(batch.output / "seed-23/controls.npz")["targets"][1]).all()
    start, *steps = recorded_requests(batch.output, batch.task["semantics"])
    assert steps[1]["commands"]["seed-23"] == {"tick": 4, "joint_targets": {}}
    replay = episode.Episodes(tmp_path, batch.task, "mujoco", [11, 23], tmp_path / "replay")
    try:
        replay.start(start)
        for step in steps:
            replay.step(step)
    finally:
        replay.close()
    assert [r["reason"] for r in replay.results] == [r["reason"] for r in batch.results] \
        == ["target_end", "invalid_control"]
    for identity in batch.ids:
        for name in ("physical.npz", "controls.npz"):
            assert same_arrays(batch.output / identity / name, replay.output / identity / name)


def test_object_base_deviation_ends_only_the_episode_after_recording(tmp_path, monkeypatch, physics_backend,
                                                                    task_view, start_request):
    monkeypatch.setattr(episode, "PhysicsBatch", physics_backend)
    task = task_view()
    # The fake object stays at the origin while its reference, read from the demo, moves 2.4 m in 8 ticks.
    demo = Path(task["demo"])
    demo.mkdir()
    positions = np.zeros((2, 2, 3))
    positions[1, 0, 0] = 2.4
    np.savez(demo / "reference.npz", time_s=[0, 8 / 120], part_pos_m=positions)
    (demo / "reference.json").write_text(json.dumps({"object_geometry": {"part_order": ["bottom", "top"]}}))
    config = {"mode": "sim", "backend": "mujoco", "workers": 0,
              "dr": episode.resolve_dr(episode.default_dr(), "sim", "mujoco"),
              "termination": {"object_deviation_m": 1.0}}
    batch = episode.Episodes(tmp_path, task, "mujoco", [11], tmp_path / "run", evaluation_config=config)
    try:
        batch.start(start_request(task, batch.ids))
        frames = batch.step(command(batch, 0))
        assert frames["done"] and batch.tick == 4
        result = batch.results[0]
        # 1.2 m at tick 4 exceeds the limit; that recorded state stays in the rollout.
        assert result["reason"] == "object_deviation" and not result["complete"]
        assert result["last_valid_tick"] == result["last_recorded_tick"] == 4
        assert batch.manifest["termination"] == {"object_deviation_m": 1.0, "object_deviation_bodies": ["bottom"]}
    finally:
        batch.close()


@pytest.mark.parametrize("control_hz,ticks", [(20, 15), (100, 3)])
def test_each_client_declares_its_control_period_on_the_same_task(tmp_path, monkeypatch, physics_backend, task_view,
                                                                 start_request, control_hz, ticks):
    monkeypatch.setattr(episode, "PhysicsBatch", physics_backend)
    task = task_view(dt_s=1 / 300, end_tick=30)
    batch = episode.Episodes(tmp_path, task, "mujoco", [11], tmp_path / "run")
    try:
        hello = batch.hello()
        assert hello["protocol"] == "h2r-evaluation-v2" and hello["dt_s"] == 1 / 300 and hello["end_tick"] == 30
        assert "control_ticks" not in hello and batch.manifest["control_ticks"] is None
        frames = batch.start(start_request(task, batch.ids, control_dt_s=1 / control_hz))
        submitted = []
        while not frames["done"]:
            submitted.append(frames["episodes"][0]["tick"])
            frames = batch.step(command(batch, submitted[-1]))
        assert submitted == list(range(0, 30, ticks))
        assert batch.physics.steps == 30 and batch.results[0]["complete"]
        run = json.loads((batch.output / "run.json").read_text())
        assert run["control_ticks"] == ticks and run["dt_s"] == 1 / 300
        # The recording grid stays at 30 Hz whatever the control rate.
        assert [record["tick"] for record in batch.records[0]] == [0, 10, 20, 30]
    finally:
        batch.close()


@pytest.mark.parametrize("period", [1 / 45, 1 / 600, 0, float("nan"), float("inf"), "0.01", True])
def test_control_period_must_be_whole_physics_steps(tmp_path, monkeypatch, physics_backend, task_view, start_request,
                                                    period):
    monkeypatch.setattr(episode, "PhysicsBatch", physics_backend)
    task = task_view(dt_s=1 / 300, end_tick=30)
    batch = episode.Episodes(tmp_path, task, "mujoco", [11], tmp_path / "run")
    try:
        with pytest.raises(ValueError, match="control_dt_s"):
            batch.start(start_request(task, batch.ids, control_dt_s=period))
        assert not batch.started and batch.physics.steps == 0 and batch.manifest["control_ticks"] is None
        # The rejected request changed nothing: the same batch still starts with a valid period.
        batch.start(start_request(task, batch.ids, control_dt_s=1 / 100))
        assert batch.started and batch.control_ticks == 3
    finally:
        batch.close()


def test_initial_pose_admission_threshold_is_an_evaluation_setting(tmp_path, monkeypatch, physics_backend, task_view):
    monkeypatch.setattr(episode, "PhysicsBatch", physics_backend)
    task = task_view()
    assert "max_penetration_m" not in task["initialization"]  # The task carries no evaluation rule.
    default = episode.Episodes(tmp_path, task, "mujoco", [11], tmp_path / "default")
    config = OmegaConf.to_container(OmegaConf.load(default.output / "resolved_config.yaml"))
    stricter = episode.Episodes(tmp_path, task, "mujoco", [11], tmp_path / "stricter",
                                evaluation_config={**config, "initialization": {"max_penetration_m": .015}})
    try:
        for batch, limit in ((default, .02), (stricter, .015)):
            # The backend checks proposed poses against the threshold it receives here.
            assert batch.physics.task["initialization"]["max_penetration_m"] == limit
            assert json.loads((batch.output / "run.json").read_text())["initialization"] == {"max_penetration_m": limit}
        assert default.hello()["task_id"] == stricter.hello()["task_id"]
        assert "max_penetration_m" not in task["initialization"]
    finally:
        default.close()
        stricter.close()


def test_metric_spec_must_share_the_evaluation_physics_step(tmp_path, monkeypatch, physics_backend, task_view):
    monkeypatch.setattr(episode, "PhysicsBatch", lambda *a, **kw: pytest.fail("World created before validation"))
    spec = {"dt_s": 1 / 120, "stride_ticks": 4, "hands": {}, "spec_id": "spec"}
    with pytest.raises(ValueError, match="another physics step"):
        episode.Episodes(tmp_path, task_view(dt_s=1 / 240, end_tick=16), "mujoco", [11], tmp_path / "other",
                         metric_spec=spec)
    assert not (tmp_path / "other").exists()
    monkeypatch.setattr(episode, "PhysicsBatch", physics_backend)
    batch = episode.Episodes(tmp_path, task_view(), "mujoco", [11], tmp_path / "same", metric_spec=spec)
    try:
        assert batch.manifest["metric_spec_id"] == "spec"
    finally:
        batch.close()


class FingerPhysics:
    """Adds the scoring-only finger force reader to the fake backend; forces encode the solve tick."""

    def __init__(self, base):
        self.base = base

    def __call__(self, *args, finger_contacts=None, **options):
        physics = self.base(*args, **options)
        physics.finger_forces = type("Reader", (), {"regions": ["right_thumb", "right_index"],
                                                    "targets": ["bottom"], "metadata": lambda self: {
                                                        "format": "h2r-finger-contact-forces-v1"}})()
        physics.finger_reads = []

        def read():
            physics.finger_reads.append(physics.steps)
            return np.tile([physics.steps - 1.0, 0.0], (physics.count, 1))

        physics.read_finger_forces = read
        return physics


@pytest.mark.parametrize("contacts", [False, True])
def test_finger_forces_have_one_row_per_integrated_interval(tmp_path, monkeypatch, physics_backend, task_view,
                                                            start_request, contacts):
    monkeypatch.setattr(episode, "PhysicsBatch", FingerPhysics(physics_backend))
    binding = {"regions": [{"name": "right_thumb", "side": "right", "finger": "thumb", "bodies": ["a"]},
                           {"name": "right_index", "side": "right", "finger": "index", "bodies": ["b"]}],
               "target_parts": ["bottom"], "target_bodies": ["bottom"]}
    monkeypatch.setattr(episode, "finger_contact_binding", lambda *args: binding)
    task = task_view()
    batch = episode.Episodes(tmp_path, task, "mujoco", [11, 23], tmp_path / "run")
    try:
        # Any control period and contact request give the same rows.
        batch.start(start_request(task, batch.ids, control_dt_s=task["dt_s"], contacts=contacts))
        assert batch.physics.finger_reads == []  # The initialization forward has no interval.
        batch.step(command(batch, 0))
        batch.finish(1, "object_deviation", "test")
        while not all(batch.done):
            batch.step(command(batch, batch.tick))
    finally:
        batch.close()
    assert batch.manifest["finger_contact_forces"]["regions"] == binding["regions"]
    for identity, rows in (("seed-11", 8), ("seed-23", 1)):
        data = read_arrays(batch.output / identity / "finger_contact_forces.npz")
        np.testing.assert_array_equal(data["solve_tick"], np.arange(rows))
        np.testing.assert_array_equal(data["normal_force_n"][:, 0], np.arange(rows))
        assert data["regions"].tolist() == ["right_thumb", "right_index"] and str(data["error"]) == ""


def test_a_velocity_base_is_placed_once_then_commanded_by_velocity(
        tmp_path, monkeypatch, physics_backend, task_view, start_request):
    """A mobile base: the method places it in the initial state, where it is at rest, then sends velocities."""
    monkeypatch.setattr(episode, "PhysicsBatch", physics_backend)
    view = task_view()
    task = {**view, "semantics": {**view["semantics"], "joint_groups": {
        "base": {"kind": "planar", "joints": ["wrist"], "control": "velocity"},
        "body": {"joints": ["finger"], "control": "position"}}}}
    batch = episode.Episodes(tmp_path, task, "mujoco", [11, 23], tmp_path / "run")
    assert batch.hello()["joint_controls"] == ["velocity", "position"]
    batch.start(start_request(task, batch.ids, pose={"wrist": 0.3, "finger": 0.4}))
    # The initial pose is the first target of the position joint only; the base starts at rest. Targets are
    # applied at float32.
    np.testing.assert_array_equal(batch.targets, [[0.0, np.float32(0.4)], [0.0, np.float32(0.4)]])
    first, second = batch.ids
    batch.step({"type": "step", "commands": {
        first: {"tick": 0, "joint_targets": {"wrist": 1.0, "finger": 2.0}},
        second: {"tick": 0, "joint_targets": {"finger": 2.0}}}})
    np.testing.assert_array_equal(batch.targets[0], [1.0, 2.0])
    assert not batch.done[0] and batch.done[1]
    result = json.loads((batch.output / second / "result.json").read_text())
    assert result["reason"] == "invalid_control"
    batch.close()
