"""Distribution, clocks, truth isolation and real per-world physics regression checks."""

from copy import deepcopy
import json
import os

from h2r_io.files import content_hash
from hydra import compose, initialize_config_dir
import numpy as np
import pytest

from h2r_bench.config import config_directory
from h2r_bench.evaluation.cli import resolve_config
from h2r_bench.evaluation.recording import read_record_arrays
from h2r_bench.evaluation.randomization import (default_dr, resolve_dr, resolve_disturbance, disturbance_ticks, Samples,
                                                ActionQueue, force_bodies)

DISTURBANCE = {"enabled": True, "hold_s": 1 / 30, "linear_acceleration_std_m_s2": .5,
               "angular_acceleration_std_rad_s2": 1.}


def only(name, **values):
    """A sim-dr condition with every term off except `name`, updated with `values`."""
    p = default_dr()
    for term in p["shared"].values():
        term["enabled"] = False
    p["shared"][name].update({"enabled": True, **values})
    return p


def config(tmp_path, *overrides):
    with initialize_config_dir(config_dir=str(config_directory() / "evaluation"), version_base="1.3"):
        return resolve_config(compose(config_name="evaluate", overrides=[
            "task=task", "socket=eval.sock", f"output={tmp_path / 'run'}", *overrides]))


@pytest.mark.parametrize("arguments,mode,backend", [
    ([], "sim", "mujoco"), (["mode=sim-dr"], "sim-dr", "mujoco"), (["backend=mjwarp"], "sim", "mjwarp")])
def test_mode_defaults_and_backend_normalization(tmp_path, arguments, mode, backend):
    c = config(tmp_path, *arguments)
    assert (c["mode"], c["backend"]) == (mode, backend)


@pytest.mark.parametrize("arguments", [
    ["backend=other-engine"], ["mode=method-sim"], ["dr.enabled=true"],
    ["dr.shared.observation_noise.finger_joint_half_range_rad=-1"],
    ["dr.shared.object_mass.multiplier_range=[1.2,0.8]"], ["dr.shared.object_mass.multiplier_range=[0,1]"],
    ["dr.shared.action_lag.choices_s=[]"], ["dr.shared.action_lag.choices_s=[0,-1]"],
    ["dr.shared.action_lag.choices_s=[0,0]"], ["dr.shared.observation_lag.groups=[hand,hand]"],
    ["dr.shared.command_delay.arm_offset_range_s=[0,-0.1]"],
    ["dr.shared.command_delay.fingers_offset_range_s=[0,.inf]"],
    ["dr.shared.object_force.interval_s=[0,0]"], ["dr.shared.object_force.duration_s=0"], ["workers=-1"]])
def test_invalid_conditions_rejected_before_output(tmp_path, arguments):
    with pytest.raises(ValueError):
        config(tmp_path, *arguments)
    assert not (tmp_path / "run").exists()


def test_shared_physical_values_apply_to_both_backends(tmp_path):
    overrides = ["dr.shared.object_mass.multiplier_range=[0.95,1.05]",
                 "dr.shared.action_lag.enabled=false"]
    configs = [config(tmp_path, "mode=sim-dr", f"backend={backend}", *overrides)["dr"]
               for backend in ("mujoco", "mjwarp")]
    assert configs[0]["shared"] == configs[1]["shared"]
    assert configs[0]["shared"]["object_mass"]["multiplier_range"] == [.95, 1.05]
    assert not configs[0]["shared"]["action_lag"]["enabled"]
    base = config(tmp_path, "mode=sim-dr")["dr"]
    assert configs[0]["sha256"] == configs[1]["sha256"] != base["sha256"]
    assert Samples("task", 11, configs[0]).identity == Samples("task", 11, configs[1]).identity


def test_independent_named_samples_and_direct_force_amplitudes():
    p = default_dr()
    base = resolve_dr(p, "sim-dr", "mujoco")
    p["shared"]["object_force"]["linear_acceleration"] = {"std_m_s2": 4.905, "max_m_s2": 9.81}
    stronger = resolve_dr(p, "sim-dr", "mujoco")
    first = {seed: Samples("task", seed, base) for seed in [11, 23]}
    reverse = {seed: Samples("task", seed, base) for seed in [23, 11, 99]}
    gpu = resolve_dr(default_dr(), "sim-dr", "mjwarp")
    for seed, sample in first.items():
        assert sample.identity == reverse[seed].identity == Samples("task", seed, gpu).identity
        assert sample.observation_lags() == reverse[seed].observation_lags()
        assert sample.rng("noise", "finger", 4).random() == reverse[seed].rng("noise", "finger", 4).random()
        events = sample.force_events(1 / 120, 2000, "object_a")
        strong = Samples("task", seed, stronger).force_events(1 / 120, 2000, "object_a")
        for a, b in zip(events, strong):
            assert (a["start_tick"], a["end_tick"]) == (b["start_tick"], b["end_tick"])
            np.testing.assert_allclose(np.array(a["linear_acceleration"]) * 2, b["linear_acceleration"])
            assert a["angular_acceleration"] == b["angular_acceleration"]
    assert first[11].observation_lags() != first[23].observation_lags()


def test_unknown_fields_and_zero_amplitude_terms():
    p = default_dr()
    p["shared"]["object_mass"]["unknown"] = 1
    with pytest.raises(ValueError, match="expected fields"):
        resolve_dr(p, "sim-dr", "mujoco")
    # An enabled term without amplitude is the disabled condition.
    zero = resolve_dr(only("object_mass", multiplier_range=[1, 1], inertia_multiplier_range=[1, 1]), "sim-dr", "mujoco")
    assert not zero["has_nonzero_randomization"]
    assert zero["sha256"] == resolve_dr(default_dr(), "sim", "mujoco")["sha256"]


def test_inactive_dr_settings_do_not_change_conditions_or_sample_identity():
    original = default_dr()
    changed = deepcopy(original)
    changed["shared"]["object_mass"]["multiplier_range"] = [.5, 1.5]
    a, b = [resolve_dr(p, "sim", "mujoco") for p in (original, changed)]
    assert a["shared"] != b["shared"]  # The complete request is still recorded.
    assert a["sha256"] == b["sha256"]
    assert Samples("task", 11, a).identity == Samples("task", 11, b).identity
    for p in (original, changed):
        p["shared"]["object_mass"]["enabled"] = False
    a, b = [resolve_dr(p, "sim-dr", "mujoco") for p in (original, changed)]
    assert a["sha256"] == b["sha256"]
    changed["shared"]["observation_noise"]["finger_joint_half_range_rad"] *= 2
    assert resolve_dr(changed, "sim-dr", "mujoco")["sha256"] != a["sha256"]


def test_every_free_object_gets_its_own_force_schedule():
    task = {"object": {"roots": {"a": {"body": "object_a"}}, "parts": {"a": "object_a", "a_link": "object_a_link"}}}
    dr = resolve_dr(default_dr(), "sim-dr", "mujoco")
    assert force_bodies(task, dr) == ("object_a",)
    task["object"]["roots"]["b"] = {"body": "object_b"}
    assert force_bodies(task, dr) == ("object_a", "object_b")
    assert force_bodies(task, resolve_dr(default_dr(), "sim", "mujoco")) == ()
    # Independent draws per object, unchanged by which other objects the task has.
    sample = Samples("task", 11, dr)
    a, b = (sample.force_events(1 / 120, 2000, body) for body in ("object_a", "object_b"))
    assert a and b and {e["body"] for e in a} == {"object_a"} and {e["body"] for e in b} == {"object_b"}
    assert [e["start_tick"] for e in a] != [e["start_tick"] for e in b]
    assert a == Samples("task", 11, dr).force_events(1 / 120, 2000, "object_a")


def test_fractional_delivery_initial_hold_and_stale_arrivals():
    p = default_dr()
    p["shared"]["action_lag"]["choices_s"] = [1 / 60]
    sample = Samples("task", 11, resolve_dr(p, "sim-dr", "mujoco"))
    queue = ActionQueue([.3, .4], sample, 1 / 120)
    queue.submit([1, 2], 0)
    np.testing.assert_array_equal(queue.at(0), [.3, .4])
    np.testing.assert_array_equal(queue.at(1), [.3, .4])
    np.testing.assert_array_equal(queue.at(2), [1, 2])
    # A late old command must not overwrite a more recently submitted command.
    queue.pending = [(9, 1, np.array([3, 4])), (8, 2, np.array([5, 6]))]
    np.testing.assert_array_equal(queue.at(9), [5, 6])
    queue = ActionQueue([0], sample, .01)
    queue.submit([1], 0)
    r = queue.records[0]
    assert 0 <= r["actual_delay_s"] - r["requested_delay_s"] < .01
    assert r["delivery_tick"] == 2


def test_command_delay_condition_and_independent_draws(tmp_path):
    base = config(tmp_path, "mode=sim-dr")["dr"]
    assert not base["shared"]["command_delay"]["enabled"]
    # All previous defaults are active. Adding a disabled term preserves the previous condition.
    previous = {k: v for k, v in base["shared"].items() if k != "command_delay"}
    assert base["sha256"] == content_hash({"enabled": True, "terms": previous})
    enabled = config(tmp_path, "mode=sim-dr", "dr.shared.command_delay.enabled=true")["dr"]
    assert enabled["sha256"] != base["sha256"]
    zero = config(tmp_path, "mode=sim-dr", "dr.shared.command_delay.enabled=true",
                  "dr.shared.command_delay.arm_offset_range_s=[0,0]")["dr"]
    assert zero["sha256"] == base["sha256"]
    groups = {g: {"control": "position"} for g in ("arm", "fingers")}
    semantics = {"hands": {"left": groups, "right": groups}, "command_delay_s": {"arm": .09, "fingers": 0}}
    sample = Samples("task", 11, enabled)
    assert sample.command_delays({"hands": semantics["hands"]}, 1 / 300) == {}
    draws = sample.command_delays(semantics, 1 / 300)
    assert draws["left"]["arm"] != draws["right"]["arm"]
    other = resolve_dr(only("command_delay"), "sim-dr", "mjwarp")
    assert draws == Samples("task", 11, other).command_delays(semantics, 1 / 300)
    assert draws != Samples("task", 23, enabled).command_delays(semantics, 1 / 300)
    assert draws != Samples("other", 11, enabled).command_delays(semantics, 1 / 300)
    for side in draws.values():
        assert .08 <= side["arm"]["requested_delay_s"] <= .1
        assert side["fingers"]["ticks"] == 0
    semantics["command_delay_s"]["arm"] = 0
    with pytest.raises(ValueError, match="minimum offset"):
        sample.command_delays(semantics, 1 / 300)


@pytest.mark.parametrize("backend", ["mujoco", "mjwarp"])
def test_command_delay_adds_to_action_lag_and_records_delivery(physical_task, tmp_path, backend):
    if backend == "mjwarp" and not os.environ.get("H2R_TEST_GPU"):
        pytest.skip("set H2R_TEST_GPU=1 for GPU batch checks")
    path, task = physical_task
    dt = task["dt_s"]
    task["semantics"]["joint_groups"] = {}
    task["semantics"]["hands"]["right"]["arm"]["joints"] = ["wrist"]
    task["semantics"]["command_delay_s"] = {"arm": 6 * dt, "fingers": 0}
    settings = only("command_delay", arm_offset_range_s=[-2 * dt, 2 * dt], fingers_offset_range_s=[.001, .001])
    settings["shared"]["action_lag"].update(enabled=True, choices_s=[dt])
    targets = []
    batch, _ = run_physics(path, task, tmp_path / backend, settings, backend,
                           probe=lambda e: targets.append(e.applied_targets.copy()))
    # Even after sampling, the controller sees only the task's nominal delays.
    assert batch.hello()["joint_command_delay_s"] == [6 * dt, 0]
    run = json.loads((batch.output / "run.json").read_text())
    for i, identity in enumerate(batch.ids):
        record = json.loads((batch.output / identity / "randomization.json").read_text())
        assert record["command_delay"] == run["command_delay"][identity]
        for j, group in enumerate(("arm", "fingers")):
            delay = record["command_delay"]["right"][group]
            assert delay["actual_delay_s"] == delay["ticks"] * dt
            assert 0 <= delay["actual_delay_s"] - delay["requested_delay_s"] < dt
            if group == "fingers":
                assert delay["ticks"] == 1
            # targets[0] is initialization. Each later row follows the solve it describes.
            arrival = 1 + delay["ticks"]
            column = np.asarray(targets)[1:, i, j]
            np.testing.assert_allclose(column[:arrival], (.1, .2)[j])
            np.testing.assert_allclose(column[arrival:], (.3, .5)[j])


@pytest.fixture
def physical_task(tmp_path):
    return write_physical_task(tmp_path)


def write_physical_task(tmp_path, ball=False, ball_z=1, velocity_base=False):
    """A free box with a hinged lid; `ball` adds a second free object out of its reach.

    `velocity_base` makes the robot's slide a planar base with a velocity servo.
    """
    mujoco = pytest.importorskip("mujoco")
    from h2r_bench.preprocess.scene import compiled_parameters as base_parameters
    from h2r_bench.robots.model import compiled_parameters

    path = tmp_path / "task"
    path.mkdir()
    source = path / "scene.xml"
    source.write_text('''<mujoco><compiler angle="radian"/><option timestep="0.008333333333333333"/>
      <worldbody><geom name="table" type="plane" size="1 1 .1"/>
      <body name="object_bottom" pos="0 0 1"><freejoint name="object_bottom_free"/>
        <inertial pos="0 0 0" mass="1" diaginertia=".02 .03 .04"/>
        <geom name="bottom" type="box" size=".1 .1 .1"/>
        <body name="object_top" pos="0 0 .2"><joint name="object_hinge" axis="0 1 0"/>
          <inertial pos="0 0 .05" mass=".3" diaginertia=".01 .01 .01"/>
          <geom name="top" type="box" size=".05 .05 .1"/></body></body>
      {ball}
      <body name="robot" pos="1 0 1"><joint name="wrist" type="slide" axis="1 0 0" armature=".1"/>
        <geom name="robot_geom" type="sphere" size=".03" mass=".2"/>
        <body name="finger_body" pos="0 0 .1"><joint name="finger" axis="0 1 0" damping=".1" armature=".01"/>
          <geom name="finger_geom" type="box" size=".01 .01 .1" mass=".1"/></body></body></worldbody>
      <actuator>{wrist_drive}
        <position name="finger_drive" joint="finger" kp="10" kv="1" ctrlrange="-1 1" forcerange="-2 2"/></actuator>
      <keyframe><key name="reference_initial"/></keyframe></mujoco>'''.replace("{ball}", (
        f'<body name="object_ball" pos="0 .6 {ball_z}"><freejoint name="object_ball_free"/>'
        '<inertial pos="0 0 0" mass=".5" diaginertia=".002 .002 .002"/><geom name="ball" type="sphere" size=".05"/>'
        '</body>') if ball else "").replace("{wrist_drive}", (
        '<velocity name="wrist_drive" joint="wrist" kv="20" forcerange="-5 5"/>' if velocity_base else
        '<position name="wrist_drive" joint="wrist" kp="20" kv="2" forcerange="-5 5"/>')))
    model = mujoco.MjModel.from_xml_path(str(source))
    semantics = {"arm": "fixture", "hand": "fixture", "joint_names": ["wrist", "finger"], "joint_units": ["m", "rad"],
                 "joint_groups": {"body": {"joints": ["wrist"], "control": "position"}},
                 "actuator_names": ["wrist_drive", "finger_drive"], "body_names": ["robot", "finger_body"],
                 "hands": {"right": {"wrist_body": "robot", "wrist_frame_in_body": [0, 0, 0, 1, 0, 0, 0],
                                     "arm": {"joints": [], "control": "position"},
                                     "fingers": {"joints": ["finger"], "control": "position"}}}}
    if velocity_base:
        semantics["joint_groups"] = {"base": {"kind": "planar", "joints": ["wrist"], "control": "velocity"}}
    # The evaluator's view of this task (evaluation.task.load_task), without a sealed demo behind it.
    task = {"task_id": "synthetic-task", "demo_id": "demo", "robot_id": "robot", "dataset": "synthetic",
            "profile": "clip", "robot_name": "synthetic", "hand_sides": ["right"], "semantics": semantics,
            "scene": "scene.xml", "demo": str(tmp_path / "demo"), "dt_s": 1 / 120, "end_tick": 16,
            "object": {"roots": {"bottom": {"body": "object_bottom", "joint": "object_bottom_free"}},
                       "parts": {"bottom": "object_bottom", "top": "object_top"}, "scoring_parts": ["bottom", "top"],
                       "surface_geoms": {"bottom": ["bottom_visual"], "top": ["top_visual"]},
                       "joints": {"hinge": "object_hinge"}, "reference_joint_keys": {"hinge": "joint_hinge_rad"}},
            "environment": {},
            "initialization": {"robot": "method_proposal", "velocity": "zero",
                               "object_roots": {"bottom": [0, 0, 1, 1, 0, 0, 0]}, "object_joints": {"hinge": 0}},
            "observation": {"contacts": False, "bodies": ["robot", "finger_body", "object_bottom", "object_top"],
                            "quaternion": "wxyz", "body_velocity": "world_at_body_origin"}}
    structure = {"bodies": {"bottom": {}, "top": {}}, "roots": ["bottom"],
                 "joints": {"hinge": {"parent": "bottom", "child": "top"}}}
    if ball:
        task["object"]["roots"]["ball"] = {"body": "object_ball", "joint": "object_ball_free"}
        task["object"]["parts"]["ball"] = "object_ball"
        task["object"]["scoring_parts"].append("ball")
        task["object"]["surface_geoms"]["ball"] = ["ball_visual"]
        task["initialization"]["object_roots"]["ball"] = [0, .6, ball_z, 1, 0, 0, 0]
        task["observation"]["bodies"].append("object_ball")
        structure["bodies"]["ball"] = {}
        structure["roots"].append("ball")
    (path / "compiled.json").write_text(json.dumps({"robot": compiled_parameters(model, semantics),
                                                   "base_scene": base_parameters(model, structure)}))
    return path, task


def run_physics(path, task, output, settings, backend="mujoco", seeds=(11, 23), mode="sim-dr", control_dt_s=1 / 30,
                probe=None, disturbance=None):
    """Run a fixed controller; probe(episodes) observes the physics after every tick.

    The seed disturbance is off unless given, so DR checks see only DR.
    """
    pytest.importorskip("unisim")
    from h2r_bench.evaluation.episode import Episodes
    c = {"mode": mode, "backend": backend, "workers": 0,
         "dr": resolve_dr(settings, mode, backend), "record_hz": 30, "initialization": {"max_penetration_m": .001},
         "disturbance": resolve_disturbance(disturbance or {"enabled": False}, mode)}
    e = Episodes(path, task, backend, seeds, output, evaluation_config=c)
    if probe is not None:
        observe = e._observe

        def probed(*, control):
            observe(control=control)
            probe(e)
        e._observe = probed
    initial = {"wrist": .1, "finger": .2}
    r = {"type": "start", "task_id": task["task_id"],
         "binding": {"demo_id": "demo", "robot_id": "robot", "method": "test", "controller": "test"},
         "requirements": {"bodies": task["observation"]["bodies"], "contacts": False, "control_dt_s": control_dt_s},
         "initial_robot": {identity: initial for identity in e.ids}}
    try:
        frames = e.start(r)
        first = deepcopy(frames)
        assert frames == e.frames()  # repeated reads cannot resample
        while not frames["done"]:
            frames = e.step({"type": "step", "commands": {x["episode_id"]: {"tick": x["tick"],
                "joint_targets": {"wrist": .3, "finger": .5}} for x in frames["episodes"] if not x["done"]}})
        assert all(r["reason"] == "target_end" for r in e.results), e.results
        return e, first
    finally:
        e.close()


@pytest.mark.parametrize("backend", ["mujoco", "mjwarp"])
def test_evaluation_physics_step_overrides_only_the_runtime_copy_of_the_scene(physical_task, tmp_path, backend):
    if backend == "mjwarp" and not os.environ.get("H2R_TEST_GPU"):
        pytest.skip("set H2R_TEST_GPU=1 for GPU batch checks")
    import mujoco

    path, task = physical_task
    sealed = {name: (path / name).read_bytes() for name in ("scene.xml", "compiled.json")}
    task.update(dt_s=1 / 300, end_tick=40)
    batch, _ = run_physics(path, task, tmp_path / "run", default_dr(), backend, mode="sim")
    states = read_record_arrays(batch.output / "seed-11/physical.npz")
    np.testing.assert_allclose(states["physics_time_s"], np.arange(0, 41, 10) / 300, atol=1e-6)
    assert all((path / name).read_bytes() == content for name, content in sealed.items())
    assert mujoco.MjModel.from_xml_path(str(path / "scene.xml")).opt.timestep == pytest.approx(1 / 120)
    assert batch.physics.model.opt.timestep == 1 / 300
    # The run's compiled parameters are the sealed ones with the evaluation step; run.json records their hash.
    compiled = batch.physics.compiled
    assert json.loads((batch.output / "run.json").read_text())["compiled_sha256"] == content_hash(compiled)
    expected = json.loads(sealed["compiled.json"])
    assert compiled["base_scene"]["options"].pop("timestep") == 1 / 300
    assert expected["base_scene"]["options"].pop("timestep") == pytest.approx(1 / 120)
    assert compiled["base_scene"]["options"] == expected["base_scene"]["options"]


def test_per_episode_randomization_does_not_depend_on_the_control_period(physical_task, tmp_path):
    path, task = physical_task
    slow, _ = run_physics(path, task, tmp_path / "30hz", default_dr(), control_dt_s=1 / 30)
    fast, _ = run_physics(path, task, tmp_path / "60hz", default_dr(), control_dt_s=1 / 60)
    assert (slow.manifest["control_ticks"], fast.manifest["control_ticks"]) == (4, 2)
    assert slow.manifest["dr_samples"] == fast.manifest["dr_samples"]
    assert slow.manifest["dr_config_sha256"] == fast.manifest["dr_config_sha256"]
    # Physical parameters of every world: mass, friction, centre of mass, joint and actuator gains.
    with np.load(slow.output / "effective_physics.npz") as x, np.load(fast.output / "effective_physics.npz") as y:
        assert x.files and set(x.files) == set(y.files)
        for field in x.files:
            np.testing.assert_array_equal(x[field], y[field])
    for seed in (11, 23):
        a, b = (json.loads((e.output / f"seed-{seed}/randomization.json").read_text()) for e in (slow, fast))
        assert a["sample_id"] == b["sample_id"] and a["observation_lag_s"] == b["observation_lag_s"]
        # Force events are sampled on the physics clock; only the applied wrench depends on the reached state.
        events = [[{k: v for k, v in event.items() if k != "wrench"} for event in r["force_events"]] for r in (a, b)]
        assert events[0] == events[1]
    # The two controllers really ran at different rates.
    assert len(slow.action_queues[0].records) * 2 == len(fast.action_queues[0].records)


@pytest.mark.parametrize("backend", ["mujoco", "mjwarp"])
def test_physics_is_per_world_and_observations_are_separate(physical_task, tmp_path, backend):
    if backend == "mjwarp" and not os.environ.get("H2R_TEST_GPU"):
        pytest.skip("set H2R_TEST_GPU=1 for GPU batch checks")
    path, task = physical_task
    p = default_dr()
    p["shared"]["object_force"]["interval_s"] = [.03, .03]
    wrenches = []
    e, frames = run_physics(path, task, tmp_path / backend, p, backend,
                            probe=lambda e: wrenches.append((e.tick, e.physics.wrenches[0, 0].copy())))
    with np.load(e.output / "effective_physics.npz") as data:
        assert data["body_mass"].shape[0] == 2
        assert not np.array_equal(data["body_mass"][0], data["body_mass"][1])
    compiled = e.physics.compiled
    assert compiled["randomization"]["verified"]
    true = e.records[0][0]
    seen = frames["episodes"][0]
    assert seen["robot_q"][1] != true["robot_q"][1]
    assert seen["bodies"]["object_bottom"][:3] != true["object_bottom_pose"][:3]
    assert np.linalg.norm(seen["bodies"]["object_bottom"][3:7]) == pytest.approx(1)
    # Both equivalent robot representations are derived from the noisy q.
    assert seen["bodies"]["finger_body"][3:7] != [1, 0, 0, 0]
    event = json.loads((e.output / "seed-11/randomization.json").read_text())["force_events"][0]
    # The wrench observed after tick t acted during the step from t - 1.
    for tick, wrench in wrenches:
        if event["start_tick"] < tick <= event["end_tick"]:
            np.testing.assert_allclose(wrench, event["wrench"])
    assert np.linalg.norm(dict(wrenches)[event["end_tick"] + 1]) == 0


@pytest.mark.parametrize("backend", ["mujoco", "mjwarp"])
def test_zero_amplitudes_and_disabled_pipeline_are_identical(physical_task, tmp_path, backend):
    if backend == "mjwarp" and not os.environ.get("H2R_TEST_GPU"):
        pytest.skip("set H2R_TEST_GPU=1 for GPU batch checks")
    path, task = physical_task
    off = default_dr()
    off["enabled"] = False
    zero = default_dr()
    for name in ("observation_noise", "observation_bias"):
        term = zero["shared"][name]
        term.update({key: 0 for key in term if key != "enabled"})
    zero["shared"]["observation_lag"]["range_s"] = [0, 0]
    zero["shared"]["action_lag"]["choices_s"] = [0]

    def unit(term):
        for key, value in term.items():
            if isinstance(value, dict):
                unit(value)
            elif key.endswith("_range") and key != "relative_half_range":
                term[key] = [1, 1]
    for term in zero["shared"].values():
        unit(term)
    zero["shared"]["object_com"]["half_range_m"] = [0, 0, 0]
    zero["shared"]["object_force"]["linear_acceleration"] = {"std_m_s2": 0, "max_m_s2": 0}
    zero["shared"]["object_force"]["angular_acceleration"] = {"std_rad_s2": 0, "max_rad_s2": 0}
    a, af = run_physics(path, task, tmp_path / "off", off, backend)
    b, bf = run_physics(path, task, tmp_path / "zero", zero, backend)
    nominal, nf = run_physics(path, task, tmp_path / "nominal", default_dr(), backend, mode="sim")
    assert af == bf == nf
    assert a.records == b.records == nominal.records
    assert a.manifest["dr_config_sha256"] == b.manifest["dr_config_sha256"] == nominal.manifest["dr_config_sha256"]


# Per force body (in task order): its parts with mass and CoM offset in the part frame.
PHYSICAL_OBJECTS = ((("object_bottom", 1., [0, 0, 0]), ("object_top", .3, [0, 0, .05])),
                    (("object_ball", .5, [0, 0, 0]),))


def object_probe(observed):
    """Body velocities are not recorded; read them, and the wrenches just applied, after every tick."""
    parts = tuple(name for parts_ in PHYSICAL_OBJECTS for name, _, _ in parts_)

    def probe(e):
        bodies = e.physics.snapshot(bodies=parts)["bodies"]
        observed.append((e.tick, {name: bodies[name].copy() for name in parts}, e.physics.wrenches.copy()))
    return probe


def assert_momentum_matches_wrenches(e, task, observed):
    """Each object's linear momentum is the impulse of its applied wrenches and its weight."""
    from scipy.spatial.transform import Rotation

    for world in range(len(e.ids)):
        for k, object_parts in enumerate(PHYSICAL_OBJECTS):
            impulse = np.zeros(3)
            weight = sum(mass for _, mass, _ in object_parts) * 9.81
            for tick, bodies, wrenches in observed:
                momentum = np.zeros(3)
                for name, mass, com in object_parts:
                    body = bodies[name][world]
                    offset = Rotation.from_quat(body[[4, 5, 6, 3]]).apply(com)
                    momentum += mass * (body[7:10] + np.cross(body[10:13], offset))
                if tick:
                    impulse += task["dt_s"] * (wrenches[world, k, :3] + [0, 0, -weight])
                np.testing.assert_allclose(momentum, impulse, atol=3e-5, rtol=1e-3)


@pytest.mark.parametrize("backend", ["mujoco", "mjwarp"])
def test_force_impulse_matches_actual_object_momentum(tmp_path, backend):
    """Each free object receives its own pulses; its momentum change is its own impulse."""
    if backend == "mjwarp" and not os.environ.get("H2R_TEST_GPU"):
        pytest.skip("set H2R_TEST_GPU=1 for GPU batch checks")
    path, task = write_physical_task(tmp_path, ball=True)
    p = only("object_force", interval_s=[.03, .03], angular_acceleration={"std_rad_s2": 0, "max_rad_s2": 0})
    observed = []
    e, _ = run_physics(path, task, tmp_path / "force", p, backend, probe=object_probe(observed))
    assert e.physics.force_bodies == ("object_bottom", "object_ball")
    assert [tick for tick, _, _ in observed] == list(range(task["end_tick"] + 1))
    for world in range(len(e.ids)):
        events = json.loads((e.output / f"{e.ids[world]}/randomization.json").read_text())["force_events"]
        assert {event["body"] for event in events} == set(e.physics.force_bodies)
    assert_momentum_matches_wrenches(e, task, observed)
    # A fixed interval gives both objects the same times, but independent pushes.
    pushes = [[event["linear_acceleration"] for event in e.physics.force_events[0] if event["body"] == body]
              for body in e.physics.force_bodies]
    assert len(pushes[0]) == len(pushes[1]) and pushes[0] != pushes[1]


def test_disturbance_resolution_sampling_and_hold():
    request = {**DISTURBANCE, "enabled": None}
    # On by default in both physical modes, with the same condition; off in any other mode.
    assert resolve_disturbance(request, "sim") == resolve_disturbance(request, "sim-dr") == DISTURBANCE
    assert resolve_disturbance(request, "method-sim") == {"enabled": False}
    with pytest.raises(ValueError, match="only in sim and sim-dr"):
        resolve_disturbance(DISTURBANCE, "method-sim")
    # Disabled and zero-amplitude requests are one condition; resolution is idempotent.
    zero = {**DISTURBANCE, "linear_acceleration_std_m_s2": 0, "angular_acceleration_std_rad_s2": 0}
    assert resolve_disturbance(zero, "sim") == resolve_disturbance({**DISTURBANCE, "enabled": False}, "sim") \
        == resolve_disturbance({"enabled": False}, "sim") == {"enabled": False}
    assert resolve_disturbance(resolve_disturbance(request, "sim"), "sim") == DISTURBANCE
    for invalid in ({**DISTURBANCE, "hold_s": 0}, {**DISTURBANCE, "linear_acceleration_std_m_s2": -1},
                    {**DISTURBANCE, "enabled": "yes"}, {**DISTURBANCE, "frame": "world"}):
        with pytest.raises(ValueError, match="disturbance"):
            resolve_disturbance(invalid, "sim")
    # The hold time is a whole number of physics steps, never rounded.
    assert disturbance_ticks(DISTURBANCE, 1 / 120) == 4 and disturbance_ticks(DISTURBANCE, 1 / 300) == 10
    assert disturbance_ticks({"enabled": False}, 1 / 120) is None
    with pytest.raises(ValueError, match="multiple of the physics step"):
        disturbance_ticks(DISTURBANCE, 1 / 100)
    # Draws are addressed by task, seed, object and segment; amplitudes only scale them.
    sample = Samples("task", 11, resolve_dr(default_dr(), "sim", "mujoco"))
    linear, angular = sample.disturbance("object_a", 3, DISTURBANCE)
    doubled = {**DISTURBANCE, "linear_acceleration_std_m_s2": 1., "angular_acceleration_std_rad_s2": 2.}
    np.testing.assert_array_equal(sample.disturbance("object_a", 3, doubled)[0], 2 * linear)
    np.testing.assert_array_equal(sample.disturbance("object_a", 3, doubled)[1], 2 * angular)
    others = [sample.disturbance("object_b", 3, DISTURBANCE), sample.disturbance("object_a", 4, DISTURBANCE),
              Samples("task", 23, sample.dr).disturbance("object_a", 3, DISTURBANCE),
              Samples("other", 11, sample.dr).disturbance("object_a", 3, DISTURBANCE)]
    assert all(not np.allclose(other[0], linear) for other in others)
    # A DR condition does not change the disturbance draws of the same task and seed.
    dr = Samples("task", 11, resolve_dr(default_dr(), "sim-dr", "mujoco"))
    np.testing.assert_array_equal(dr.disturbance("object_a", 3, DISTURBANCE)[0], linear)


def test_disturbance_settings_follow_the_mode(tmp_path):
    nominal = config(tmp_path)["disturbance"]
    assert nominal["enabled"] and nominal == config(tmp_path, "mode=sim-dr")["disturbance"]


@pytest.mark.parametrize("pulses", [False, True])
@pytest.mark.parametrize("backend", ["mujoco", "mjwarp"])
def test_disturbance_is_held_per_segment_seeded_and_moves_each_object(tmp_path, backend, pulses):
    """Held wrenches per segment; with DR pulses the two add up on the same object."""
    if backend == "mjwarp" and not os.environ.get("H2R_TEST_GPU"):
        pytest.skip("set H2R_TEST_GPU=1 for GPU batch checks")
    path, task = write_physical_task(tmp_path, ball=True)
    p = only("object_force", enabled=pulses, interval_s=[.03, .03])
    observed = []
    e, _ = run_physics(path, task, tmp_path / "run", p, backend, mode="sim-dr" if pulses else "sim",
                       disturbance=DISTURBANCE, probe=object_probe(observed))
    assert e.manifest["disturbance"] == DISTURBANCE
    assert e.physics.force_bodies == ("object_bottom", "object_ball")
    assert_momentum_matches_wrenches(e, task, observed)
    held = []
    for world, identity in enumerate(e.ids):
        # The seed disturbance is regenerated from the task and seed, not recorded.
        assert not (e.output / f"{identity}/disturbance.npz").exists()
        assert (e.output / f"{identity}/randomization.json").is_file() == pulses  # written under DR only
        record = e.physics.disturbance_record(world)
        held.append(record)
        assert record["bodies"].tolist() == list(e.physics.force_bodies) and int(record["hold_ticks"]) == 4
        assert record["start_tick"].tolist() == [0, 4, 8, 12]
        # Accelerations come from the seed's own stream; forces scale them by each object's mass.
        for segment, start in enumerate(record["start_tick"]):
            for k, body in enumerate(e.physics.force_bodies):
                expected = e.samples[world].disturbance(body, segment, DISTURBANCE)
                np.testing.assert_array_equal(record["linear_acceleration"][segment, k], expected[0])
            np.testing.assert_allclose(record["wrench"][segment, :, :3],
                                       [[1.3], [.5]] * record["linear_acceleration"][segment], rtol=1e-12)
        # The wrench applied by the step that reached tick t belongs to the segment of tick t-1.
        events = [event for event in e.physics.force_events[world]] if pulses else []
        for tick, _, wrenches in observed[1:]:
            pulse = np.zeros((2, 6))
            for event in events:
                if event["start_tick"] <= tick - 1 < event["end_tick"]:
                    pulse[e.physics.force_bodies.index(event["body"])] += event["wrench"]
            np.testing.assert_allclose(wrenches[world], record["wrench"][(tick - 1) // 4] + pulse, atol=1e-12)
    assert not np.allclose(held[0]["linear_acceleration"], held[1]["linear_acceleration"])
    # Different seeds take different paths; the nominal objects would follow identical ones.
    assert e.records[0][-1]["object_q"] != e.records[1][-1]["object_q"]
    if backend == "mujoco" and not pulses:
        solo, _ = run_physics(path, task, tmp_path / "solo", p, backend, mode="sim", seeds=(23,),
                              disturbance=DISTURBANCE)
        assert solo.records[0] == e.records[1]


@pytest.mark.parametrize("backend", ["mujoco", "mjwarp"])
def test_object_com_moves_the_com_of_a_body_compiled_at_its_own_frame(tmp_path, backend):
    """A ball whose inertial frame is its body frame compiles as simple; its sampled COM must still act."""
    if backend == "mjwarp" and not os.environ.get("H2R_TEST_GPU"):
        pytest.skip("set H2R_TEST_GPU=1 for GPU batch checks")
    path, task = write_physical_task(tmp_path, ball=True, ball_z=.05)  # resting on the table
    task["end_tick"] = 60
    p = only("object_com", half_range_m=[.004, .004, 0])

    def tilt(e):  # Rotation angle of the ball at the end of each world's rollout.
        return [2 * np.arccos(min(1, abs(records[-1]["object_ball_pose"][3]))) for records in e.records]
    e, _ = run_physics(path, task, tmp_path / "dr", p, backend)
    with np.load(e.output / "effective_physics.npz") as data:
        assert np.all(np.abs(data["body_ipos"][:, e.physics.model.body("object_ball").id, :2]) > 0)
    nominal, _ = run_physics(path, task, tmp_path / "nominal", default_dr(), backend, mode="sim")
    # The off-centre weight rolls the ball; the nominal ball stays put.
    assert max(tilt(nominal)) < 1e-3
    assert min(tilt(e)) > .02


def test_seed_order_does_not_change_runtime_parameters(physical_task, tmp_path):
    path, task = physical_task
    a, _ = run_physics(path, task, tmp_path / "forward", default_dr())
    b, _ = run_physics(path, task, tmp_path / "reverse", default_dr(), seeds=(23, 11))
    with np.load(a.output / "effective_physics.npz") as x, np.load(b.output / "effective_physics.npz") as y:
        for field in x.files:
            np.testing.assert_array_equal(x[field], y[field][::-1])
    for left, right in zip(a.records, b.records[::-1]):
        assert left == right
    solo, _ = run_physics(path, task, tmp_path / "solo", default_dr(), seeds=(11,))
    assert a.records[0] == solo.records[0]


def test_partial_dr_setup_failure_retains_audit_and_seed_failures(physical_task, tmp_path, monkeypatch):
    pytest.importorskip("unisim")
    from h2r_bench.evaluation.episode import Episodes
    from h2r_bench.evaluation.backends.unisim import PhysicsBatch

    def unsupported(self, samples, output):
        self.samples = samples
        raise NotImplementedError("Unsupported reset field")

    monkeypatch.setattr(PhysicsBatch, "configure_randomization", unsupported)
    path, task = physical_task
    output = tmp_path / "unsupported-dr"
    c = {"mode": "sim-dr", "backend": "mujoco", "workers": 0,
         "dr": resolve_dr(default_dr(), "sim-dr", "mujoco")}
    with pytest.raises(NotImplementedError, match="Unsupported reset field"):
        Episodes(path, task, "mujoco", [11, 23], output, evaluation_config=c)
    run = json.loads((output / "run.json").read_text())
    assert all(r["reason"] == "unsupported_backend" for r in run["episodes"].values())
    assert run["compiled_sha256"]
    for seed in run["seeds"]:
        samples = json.loads((output / f"seed-{seed}/randomization.json").read_text())
        assert samples["physics_parameters"] is None


def test_contact_pair_friction_reproduces_each_sampled_pair(physical_task):
    """The hand-object and object-table frictions are exactly the two independent pair samples."""
    mujoco = pytest.importorskip("mujoco")
    from h2r_bench.evaluation.backends.physics_randomization import friction_groups, object_body_ids, sample_model

    path, task = physical_task
    model = mujoco.MjModel.from_xml_path(str(path / "scene.xml"))
    objects = set(object_body_ids(model, task))
    groups = friction_groups(model, task, objects)
    nominal = {"robot": [1., .005, .0001], "object": [.5, .005, .0001], "table": [.5, .005, .0001]}
    for name, ids in groups.items():
        assert ids
        model.geom_friction[ids] = nominal[name]
    dr = resolve_dr(only("material"), "sim-dr", "mujoco")
    term = dr["shared"]["material"]
    ratios = {pair: [] for pair in ("hand_object", "object_table")}
    for seed in range(200):
        friction = sample_model(model, task, Samples("task", seed, dr))["geom_friction"]
        robot, obj, table = (friction[groups[name]] for name in ("robot", "object", "table"))
        for values in (robot, obj, table):
            assert np.all(values == values[0])  # one value per group
        hand_object = np.maximum(robot[0], obj[0])
        object_table = np.maximum(obj[0], table[0])
        np.testing.assert_array_equal(hand_object, robot[0])
        np.testing.assert_array_equal(object_table, table[0])
        for pair, value, base in (("hand_object", hand_object, nominal["robot"]),
                                  ("object_table", object_table, nominal["table"])):
            ratio = value / base
            assert term[pair]["sliding_range"][0] <= ratio[0] <= term[pair]["sliding_range"][1]
            assert term[pair]["torsional_range"][0] <= ratio[1] <= term[pair]["torsional_range"][1]
            ratios[pair].append(ratio)
    for pair, values in ratios.items():
        values = np.array(values)
        # Unbiased: the sliding mean is the nominal value, and log-uniform halves and doubles alike.
        assert abs(values[:, 0].mean() - 1) < .03
        assert abs(np.log(values[:, 1]).mean()) < .05 and abs(np.log(values[:, 2]).mean()) < .05
    # The two pairs are independent draws.
    assert abs(np.corrcoef(np.array(ratios["hand_object"])[:, 0], np.array(ratios["object_table"])[:, 0])[0, 1]) < .2
    # A group whose geoms differ in nominal friction cannot be sampled by contact pair.
    model.geom_friction[groups["object"][0], 0] = .7
    with pytest.raises(ValueError, match="object geoms differ in nominal friction"):
        sample_model(model, task, Samples("task", 0, dr))


def test_log_uniform_and_inertia_multipliers(physical_task):
    mujoco = pytest.importorskip("mujoco")
    from h2r_bench.evaluation.backends.physics_randomization import sample_model

    sample = Samples("task", 11, resolve_dr(default_dr(), "sim-dr", "mujoco"))
    draws = np.array([sample.log_uniform([.5, 2], "x", i) for i in range(2000)])
    assert draws.min() >= .5 and draws.max() <= 2
    assert abs(np.mean(draws < 1) - .5) < .04 and abs(np.mean(draws < .7071) - .25) < .04
    path, task = physical_task
    model = mujoco.MjModel.from_xml_path(str(path / "scene.xml"))
    dr = resolve_dr(only("object_mass", multiplier_range=[1, 1]), "sim-dr", "mujoco")
    fields = sample_model(model, task, Samples("task", 3, dr))
    np.testing.assert_array_equal(fields["body_mass"], model.body_mass)
    bottom, top = (model.body(name).id for name in ("object_bottom", "object_top"))
    scale = fields["body_inertia"][[bottom, top]] / model.body_inertia[[bottom, top]]
    # One inertia multiplier per independent object, shared by its links, independent of the mass.
    assert np.allclose(scale, scale[0, 0]) and scale[0, 0] != 1 and .85 <= scale[0, 0] <= 1.15
    dr = resolve_dr(only("joint_frictionloss", multiplier_range=[.5, 2]), "sim-dr", "mujoco")
    model.dof_frictionloss[:] = .1
    friction = sample_model(model, task, Samples("task", 3, dr))["dof_frictionloss"]
    robot = [int(model.joint(name).dofadr[0]) for name in ("wrist", "finger")]
    assert np.all(friction[robot] != .1) and np.all((.05 <= friction[robot]) & (friction[robot] <= .2))
    others = np.setdiff1d(np.arange(model.nv), robot)
    np.testing.assert_array_equal(friction[others], .1)


@pytest.mark.parametrize("backend", ["mujoco", "mjwarp"])
def test_encoder_bias_offsets_observation_and_execution_alike(physical_task, tmp_path, backend):
    """The controller sees q + b and the robot executes its target - b; object offsets are constant."""
    if backend == "mjwarp" and not os.environ.get("H2R_TEST_GPU"):
        pytest.skip("set H2R_TEST_GPU=1 for GPU batch checks")
    path, task = physical_task
    task["end_tick"] = 120  # Long enough for the finger servo to settle.
    p = only("observation_bias", finger_joint_half_range_rad=.05, object_position_half_range_m=.01,
             object_orientation_half_range_rad=.05, object_joint_half_range_rad=.05)
    frames = {}

    def probe(e):  # Controller frames exist at control ticks only.
        if e.tick % e.control_ticks == 0:
            frames[e.tick] = e.frames()["episodes"][0]
    e, first = run_physics(path, task, tmp_path / backend, p, backend, probe=probe)
    bias = e.encoder_bias
    assert np.all(bias[:, 0] == 0) and np.all(bias[:, 1] != 0) and bias[0, 1] != bias[1, 1]
    # Physics ran on targets minus the offset: the finger settles about b below its nominal path.
    nominal, _ = run_physics(path, task, tmp_path / f"{backend}-nominal", default_dr(), backend, mode="sim")
    for world in range(2):
        true = np.array([r["robot_q"] for r in e.records[world]])
        reference = np.array([r["robot_q"] for r in nominal.records[0]])
        np.testing.assert_allclose(true[-1, 0], reference[-1, 0], atol=1e-6)
        assert (true[-1, 1] - reference[-1, 1]) == pytest.approx(-bias[world, 1], rel=.02)
        record = json.loads((e.output / f"{e.ids[world]}/randomization.json").read_text())["observation_bias"]
        assert record["finger_joint_rad"] == {"wrist": 0., "finger": bias[world, 1]}
    seen = first["episodes"][0]
    true = e.records[0][0]
    np.testing.assert_allclose(np.array(seen["robot_q"]) - true["robot_q"], bias[0], atol=1e-6)
    offset = np.array(seen["bodies"]["object_bottom"][:3]) - true["object_bottom_pose"][:3]
    assert 0 < np.abs(offset).max() <= .01
    # The offsets are constant over the episode (no noise or lag in this condition).
    later = next(r for r in e.records[0] if r["tick"] > 0 and r["tick"] in frames)
    frame = frames[later["tick"]]
    np.testing.assert_allclose(np.array(frame["robot_q"]) - later["robot_q"], bias[0], atol=1e-6)
    np.testing.assert_allclose(np.array(frame["bodies"]["object_bottom"][:3]) - later["object_bottom_pose"][:3],
                               offset, atol=1e-6)


@pytest.mark.parametrize("backend", ["mujoco", "mjwarp"])
def test_pulses_skip_objects_resting_on_static_geometry(tmp_path, backend):
    """A pulse starting while its object touches the table is dropped; a lifted object is pushed."""
    if backend == "mjwarp" and not os.environ.get("H2R_TEST_GPU"):
        pytest.skip("set H2R_TEST_GPU=1 for GPU batch checks")
    path, task = write_physical_task(tmp_path, ball=True, ball_z=.05)  # the ball rests, the box falls from 1 m
    task["end_tick"] = 24
    results = {}
    for gated in (True, False):
        p = only("object_force", interval_s=[.03, .03], only_when_lifted=gated)
        observed = []
        e, _ = run_physics(path, task, tmp_path / f"{gated}", p, backend,
                           probe=object_probe(observed))
        import mujoco

        model = e.physics.model
        sensors = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SENSOR, i) for i in range(model.nsensor)]
        assert any(name.startswith("h2r_support_") for name in sensors) == gated  # no contact query without the gate
        gate = e.physics.compiled["randomization"]["object_force_gate"]
        assert gate["only_when_lifted"] == gated
        for world, identity in enumerate(e.ids):
            events = json.loads((e.output / f"{identity}/randomization.json").read_text())["force_events"]
            reached = [event for event in events if event["start_tick"] < task["end_tick"]]
            assert reached and all(event["applied"] is not None for event in reached)
            for event in reached:
                assert event["applied"] == (not gated or event["body"] == "object_bottom")
                assert ("wrench" in event) == event["applied"]
        if gated:  # The resting ball never receives a wrench; the schedule is unchanged.
            assert not np.any([wrenches[:, 1] for _, _, wrenches in observed])
            assert np.any([wrenches[:, 0] for _, _, wrenches in observed])
        results[gated] = [[{k: v for k, v in event.items() if k not in {"applied", "wrench"}}
                           for event in world] for world in e.physics.force_events]
    assert results[True] == results[False]


def test_gain_dr_leaves_a_velocity_base_alone(tmp_path):
    """The base servo is never randomized, and a velocity servo never gets a position stiffness."""
    mujoco = pytest.importorskip("mujoco")
    from h2r_bench.evaluation.backends.physics_randomization import effective_model, sample_model

    path, task = write_physical_task(tmp_path, velocity_base=True)
    model = mujoco.MjModel.from_xml_path(str(path / "scene.xml"))
    base, finger = model.actuator("wrist_drive").id, model.actuator("finger_drive").id
    dr = resolve_dr(only("actuator_gains", stiffness_multiplier_range=[.5, 2],
                         damping_ratio_multiplier_range=[.5, 1.5]), "sim-dr", "mujoco")
    fields = sample_model(model, task, Samples("task", 3, dr))
    assert (fields["kp"][base], fields["kd"][base]) == (20, 20)  # A velocity servo: gain kv and damping kv.
    assert fields["kp"][finger] != 10 and fields["kd"][finger] != 1
    effective = effective_model(model, fields)
    np.testing.assert_array_equal(effective.actuator_biasprm[base, :3], [0, 0, -20])
    assert effective.actuator_gainprm[finger, 0] == -effective.actuator_biasprm[finger, 1] == fields["kp"][finger]
    # The same holds in the worlds UniSim runs: its reset writes the sampled gains into the execution arrays.
    live = {}

    def probe(e):
        pool = e.physics.backend._pool
        live.update({name: np.asarray(pool.expand(name)).copy() for name in ("actuator_gainprm", "actuator_biasprm")})

    run_physics(path, task, tmp_path / "run", only(
        "actuator_gains", stiffness_multiplier_range=[.5, 2], damping_ratio_multiplier_range=[.5, 1.5]), probe=probe)
    gain, bias = live["actuator_gainprm"], live["actuator_biasprm"]
    np.testing.assert_array_equal(gain[:, base, 0], 20)
    np.testing.assert_array_equal(bias[:, base, :3], [[0, 0, -20]] * len(gain))
    assert (gain[:, finger, 0] != 10).all() and (bias[:, finger, 1] == -gain[:, finger, 0]).all()


def test_a_velocity_base_tracks_its_velocity_target_through_unisim(tmp_path):
    """The run starts the base at rest where the method placed it; step targets are its velocity."""
    path, task = write_physical_task(tmp_path, velocity_base=True)
    task.update(dt_s=1 / 300, end_tick=90)
    e, _ = run_physics(path, task, tmp_path / "run", default_dr(), mode="sim")
    q = np.array([r["robot_q"][0] for r in e.records[0]])
    t = np.array([r["tick"] for r in e.records[0]]) * task["dt_s"]
    assert q[0] == pytest.approx(.1)  # The initial placement.
    late = t >= .1  # After the servo's time constant (0.3 kg / 20 N·s/m = 15 ms).
    np.testing.assert_allclose(np.diff(q[late]) / np.diff(t[late]), .3, rtol=2e-3)
