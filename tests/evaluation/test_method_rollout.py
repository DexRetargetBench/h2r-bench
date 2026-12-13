"""A method's own-simulator rollout becomes a method-sim run that the ordinary scorer reads."""
import json
import shutil

import numpy as np
from omegaconf import OmegaConf
import pytest
from scipy.spatial.transform import Rotation

import h2r_io
from h2r_io.method_rollout import CONDITIONS, write_method_rollout
from h2r_bench.evaluation.method_rollout import import_method_rollout
from h2r_bench.evaluation.recording import read_physical
from h2r_bench.evaluation.scoring import Scorer
from h2r_bench.evaluation.specification import compose_config, prepare_spec
from h2r_bench.evaluation.reporting import read_report

pytest.importorskip("mujoco")
HANDS = {"right": {"wrist_body": "wrist", "wrist_frame_in_body": [0, 0, .1, 1, 0, 0, 0],
                   "arm": {"joints": ["reach"], "control": "position"},
                   "fingers": {"joints": ["finger"], "control": "position"}}}
# A palm that slides towards a hinged box (reach .9 touches it) and one finger.
SCENE = """<mujoco>
  <compiler angle="radian"/>
  <asset><mesh name="surface" vertex=".1 .2 .3 .2 .2 .3 .1 .3 .3 .1 .2 .4"
    face="0 2 1 0 1 3 0 3 2 1 2 3"/></asset>
  <worldbody>
    <body name="wrist" pos="1 0 1">
      <joint name="reach" type="slide" axis="-1 0 0"/>
      <geom name="palm" type="sphere" size=".05"/>
      <body name="finger"><joint name="finger" type="hinge" limited="true" range="-2 2"/>
        <inertial pos="0 0 0" mass=".1" diaginertia=".1 .1 .1"/></body>
    </body>
    <body name="object_bottom" pos="0 0 1">
      <freejoint name="object_bottom_free"/>
      <geom name="bottom" type="box" size=".1 .1 .1"/>
      <geom name="bottom_visual" type="mesh" mesh="surface" contype="0" conaffinity="0"/>
      <body name="object_top" pos="0 0 .1">
        <joint name="object_hinge" type="hinge" limited="true" range="-2 2"/>
        <inertial pos="0 0 0" mass="1" diaginertia=".1 .1 .1"/>
        <geom name="top_visual" type="mesh" mesh="surface" contype="0" conaffinity="0"/>
      </body>
    </body>
  </worldbody>
  <keyframe><key name="reference_initial" qpos="0 0  0 0 1 1 0 0 0  0"/></keyframe>
</mujoco>"""
DURATION = 4 / 30  # Five reference frames; the metric and recording grids are 30 Hz, the scoring clock 120 Hz.


@pytest.fixture
def case(tmp_path, synthetic_task):
    p, q = np.zeros((5, 2, 3)), np.zeros((5, 2, 4))
    p[:, 0, 2], p[:, 1, 2], q[..., 0] = 1.1, 1, 1
    task = synthetic_task(
        tmp_path / "task", scene=SCENE, profile="move", sides=["right"], timestep_s=1 / 120,
        part_order=["top", "bottom"], scoring_parts=["bottom", "top"],
        objects={"box": {
            "root": {"part": "bottom", "body": "object_bottom", "joint": "object_bottom_free", "motion": "free"},
            "parts": {"bottom": "object_bottom", "top": "object_top"},
            "joints": {"hinge": {"type": "hinge", "parent": "bottom", "child": "top", "mjcf_name": "object_hinge",
                                 "reference_key": "joint_hinge_rad"}}}},
        arrays=dict(time_s=np.arange(5) / 30, part_pos_m=p, part_quat_wxyz=q, joint_hinge_rad=np.zeros(5)),
        semantics={"arm": "fixture", "hand": "fixture", "joint_names": ["reach", "finger"], "joint_units": ["m", "rad"], "joint_groups": {},
                   "body_names": ["wrist", "finger"], "hands": HANDS})
    spec = prepare_spec(task, tmp_path / "spec", OmegaConf.to_container(compose_config().metrics, resolve=True))
    return task, spec, tmp_path


def states(time, *, lift=0., reach=0.):
    """The box at its reference (plus `lift`), a finger moving as t³ and the palm at `reach`."""
    time = np.asarray(time, dtype=float)
    roots = np.tile([0., 0, 1, 1, 0, 0, 0], (len(time), 1, 1))
    roots[:, 0, 2] += lift
    return {"time_s": time, "robot_q": np.column_stack([np.full(len(time), reach), time**3]),
            "object_root_poses": roots, "object_q": np.zeros((len(time), 1))}


def spin(time):
    return Rotation.from_rotvec(np.outer(2 * time, [0, 0, 1]))


def package(case, episodes, name="package", *, deterministic=False, conditions=CONDITIONS, ended=()):
    task, _, root = case
    verdict = {"success": True, "reason": "native rule", "ended_at_s": None, "metrics": {"error_m": .01}}
    return write_method_rollout(
        root / name, h2r_io.load_task(task), method="fixture", controller={"checkpoint": "model.pt", "sha256": "abc"},
        training_seed=3, criteria="mean object error below 3 cm", conditions=conditions,
        simulator={"name": "toy-sim", "version": "1.2", "physics_dt_s": 1 / 120, "control_dt_s": 1 / 30,
                   "device": "cpu", "deterministic": deterministic},
        episodes=[{"states": s, "verdict": {**verdict, "ended_at_s": float(s["time_s"][-1]) if i in ended else None}}
                  for i, s in enumerate(episodes)])


def load(run, seed):
    return read_physical(run / f"seed-{seed}")[0], json.loads((run / f"seed-{seed}/result.json").read_text())


def test_states_on_the_grid_are_recorded_as_they_are_and_scored(case):
    task, spec, root = case
    run = import_method_rollout(package(case, [states(np.arange(17) / 120)]), task, spec, root / "run")
    meta = json.loads((run / "run.json").read_text())
    assert (meta["mode"], meta["provenance"], meta["simulator"], meta["seeds"]) == ("method-sim", "self_reported", "method", [0])
    assert meta["binding"]["controller"]["sha256"] == "abc" and meta["training_seed"] == 3
    rollout = meta["method_rollout"]
    assert rollout["simulator"]["name"] == "toy-sim" and rollout["criteria"] == "mean object error below 3 cm"
    assert rollout["episodes"]["seed-0"]["verdict"]["success"] is True
    assert rollout["episodes"]["seed-0"]["resampling"]["interpolated_frames"] == 0
    arrays, result = load(run, 0)
    time = np.arange(5) / 30
    assert arrays["tick"].tolist() == [0, 4, 8, 12, 16] and result["reason"] == "target_end" and result["complete"]
    # Recorded as they are, at the float32 precision of a rollout record.
    np.testing.assert_array_equal(arrays["robot_q"][:, 1], (time**3).astype(np.float32))
    # Poses come from the task model: the lid sits on the box, the wrist frame 10 cm above its body.
    np.testing.assert_allclose(arrays["object_top_pose"], np.tile([0, 0, 1.1, 1, 0, 0, 0], (5, 1)), atol=1e-7)
    np.testing.assert_allclose(arrays["wrist_right_pose_wxyz"], np.tile([1, 0, 1.1, 1, 0, 0, 0], (5, 1)), atol=1e-7)
    report, _ = Scorer(spec).episode(run, 0)
    assert report["success"] and report["recording_errors"] == [] and report["metric_binding"] == "predeclared"
    assert report["wrist_pose_source"] == {"right": "recorded_pose"}


def test_states_between_grid_times_are_interpolated_with_cubic_splines(case):
    task, spec, root = case
    value = states(np.arange(11) / 75)  # 75 Hz: every second grid time falls between two recorded states.
    # The box turns at 2 rad/s and accelerates along x, starting from its reference pose.
    value["object_root_poses"][:, 0, 3:] = spin(value["time_s"]).as_quat(scalar_first=True)
    value["object_root_poses"][:, 0, 0] = value["time_s"]**2 / 100
    run = import_method_rollout(package(case, [value]), task, spec, root / "run")
    arrays, result = load(run, 0)
    time = np.arange(5) / 30
    resampling = json.loads((run / "run.json").read_text())["method_rollout"]["episodes"]["seed-0"]["resampling"]
    assert resampling["interpolated_frames"] == 2 and resampling["sample_dt_s"] == pytest.approx(1 / 75)
    # Interpolated exactly, then recorded at float32.
    np.testing.assert_allclose(arrays["robot_q"][:, 1], time**3, rtol=1e-7, atol=1e-12)
    np.testing.assert_allclose(arrays["object_bottom_pose"][:, 0], time**2 / 100, rtol=1e-7, atol=1e-12)
    recorded = Rotation.from_quat(arrays["object_bottom_pose"][:, 3:], scalar_first=True)
    assert (recorded * spin(time).inv()).magnitude().max() < 1e-6
    assert result["reason"] == "target_end"


def test_method_end_object_deviation_and_rejected_starts_are_failed_episodes(case):
    task, spec, root = case
    full = np.arange(17) / 120
    left = states(full, lift=np.where(full > .05, 2., 0.))  # Leaves its reference by 2 m after tick 6.
    outside = states(full)
    outside["robot_q"][:, 1] += 3  # The finger starts outside its joint range.
    run = import_method_rollout(package(case, [states(full[:9]), left, states(full, reach=.95), outside], ended=[0]),
                                task, spec, root / "run")
    results = [load(run, seed) for seed in range(4)]
    reasons = ["method_terminated", "object_deviation", "initial_collision", "invalid_initialization"]
    assert [result["reason"] for _, result in results] == reasons
    assert results[0][0]["tick"].tolist() == [0, 4, 8] and results[0][1]["detail"] == "native rule"
    # The state that left the reference is the last recorded one, as in a physical rollout.
    assert results[1][0]["tick"].tolist() == [0, 4, 8] and results[1][0]["object_bottom_pose"][-1, 2] == 3
    assert results[2][0] == {} and results[2][1]["initialization_collision"]["collisions"][0]["geom_a"] == "palm"
    assert results[2][1]["last_recorded_tick"] is None and not (run / "seed-2/physical.npz").exists()
    scorer = Scorer(spec)
    reports = [scorer.episode(run, seed)[0] for seed in range(4)]
    assert [r["failure_reason"] for r in reports] == reasons
    assert not any(r["success"] for r in reports) and reports[0]["physical_frame_coverage"] == pytest.approx(3 / 5)


@pytest.mark.parametrize("build, message", [
    (lambda case: package(case, [states(np.arange(17) / 120)], conditions={**CONDITIONS, "assistance": "object force"}),
     "needs the conditions"),
    (lambda case: package(case, [states(np.arange(17) / 120)] * 2, deterministic=True), "one trajectory"),
    (lambda case: package(case, [states(np.arange(17) / 120, lift=.01)]), "does not start"),
    (lambda case: package(case, [states(np.arange(3) / 15)]), "more sparsely"),
    (lambda case: package(case, [states(np.arange(9) / 120)]), "ended_at_s"),
])
def test_rollouts_outside_the_protocol_are_rejected_whole(case, build, message):
    task, spec, root = case
    with pytest.raises(ValueError, match=message):
        import_method_rollout(build(case), task, spec, root / "run")
    assert not (root / "run").exists()


def test_summary_keeps_each_method_apart_and_ties_the_rollout_to_the_evaluated_artifact(case):
    from h2r_bench.evaluation.aggregate import summarize_set
    from h2r_bench.evaluation.conditions import method_sim_condition

    task, spec, root = case
    full = np.arange(17) / 120
    own = import_method_rollout(package(case, [states(full)] * 2), task, spec, root / "own")
    # Another method with a deterministic simulator: one trajectory, no pairing with the first.
    other = import_method_rollout(package(case, [states(full)], "other-package", deterministic=True), task, spec,
                                  root / "other")
    meta = json.loads((other / "run.json").read_text())
    meta["binding"]["method"] = "other"
    (other / "run.json").write_text(json.dumps(meta))
    # The bench's own evaluation of the first method: the same recorded states under the sim condition.
    physical = root / "physical"
    shutil.copytree(own, physical)
    meta = json.loads((physical / "run.json").read_text())
    sim = dict(evaluation_mode="sim", backend_implementation="unisim", dr_config_sha256="off", dt_s=1 / 120,
               initialization={"max_penetration_m": .02}, disturbance={"enabled": False},
               termination={"object_deviation_m": 1.0})
    for key in ("provenance", "method_rollout"):
        del meta[key]
    meta.update({k: v for k, v in sim.items() if k != "evaluation_mode"}, mode="sim", simulator="mujoco",
                body_state_timing="post_integration", dr_samples={"0": "a", "1": "b"})
    (physical / "run.json").write_text(json.dumps(meta))
    shared = {"spec": str(spec), "training_seed": 3, "case_id": "move"}
    condition = method_sim_condition(1 / 120, {"max_penetration_m": .02}, {"object_deviation_m": 1.0})
    entries = [{"method": "fixture", "run": str(physical), "seeds": [0, 1], "simulator": "mujoco", "group": "sim", **sim},
               {"method": "fixture", "run": str(own), "seeds": [0, 1], "simulator": "method", "group": "method-sim", **condition},
               {"method": "other", "run": str(other), "seeds": [0], "simulator": "method", "group": "method-sim", **condition},
               # Declared, but the method handed no package over: its trajectories stay in the denominator.
               {"method": "absent", "run": str(root / "absent"), "seeds": [0, 1], "simulator": "method",
                "group": "method-sim", **condition}]
    manifest = root / "set.json"
    manifest.write_text(json.dumps({"format": "h2r-evaluation-set-v1", "entries": [{**shared, **e} for e in entries]}))
    output = summarize_set(manifest, root / "report")
    report = read_report(output / "summary.json")
    groups = {(g["evaluation_mode"], g["method"]): g for g in report["groups"]}
    assert set(groups) == {("sim", "fixture"), ("method-sim", "fixture"), ("method-sim", "other"),
                           ("method-sim", "absent")}
    absent = groups["method-sim", "absent"]
    assert (absent["n_expected"], absent["n_success"], absent["metrics"]["success_rate_pct"]["mean"]) == (2, 0, 0)
    assert groups["method-sim", "fixture"]["provenance"] == "self_reported" and groups["sim", "fixture"]["provenance"] is None
    assert report["paired_jerk"] == []  # No group holds two methods.
    source = next(s for s in report["inputs"] if s["method"] == "other")
    assert source["method_rollout"]["verdict"] == {"n_success": 1, "n_reported": 1, "n_expected": 1}
    assert source["method_rollout"]["simulator"]["name"] == "toy-sim" and source["evaluation_simulator"] == "method"
    assert "| move | absent | not imported | — | 2 | 0.0 | 0.0 | — | — | — | — | — |" in (output / "results.md").read_text()
    # A rollout of another checkpoint than the evaluated one is not that method's method-sim result.
    meta["binding"]["controller"]["sha256"] = "retrained"
    (physical / "run.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="another artifact"):
        summarize_set(manifest, root / "report-2")
    # Declared as a variant, the retrained artifact is checked only against rollouts of that variant.
    declared = json.loads(manifest.read_text())
    declared["entries"][0]["variant"] = "retrained"
    manifest.write_text(json.dumps(declared))
    summarize_set(manifest, root / "report-3")


def test_an_import_takes_the_declared_condition_overrides(case):
    from h2r_bench.evaluation.aggregate import summarize_set
    from h2r_bench.evaluation.declaration import declare
    from h2r_bench.evaluation.layout import create_batch

    task, spec, root = case
    batch = create_batch("import", root)
    overrides = ["termination.object_deviation_m=null", "initialization.max_penetration_m=0.01"]
    declare(batch, method="fixture", case_id="move", task=task, spec=spec, run_prefix="mine", backend="mujoco",
            modes=["method-sim"], method_sim_trajectories=1, training_seed=3, overrides=overrides)
    rollout = package(case, [states(np.arange(17) / 120, lift=np.where(np.arange(17) > 6, 2., 0.))],
                      deterministic=True)
    default = import_method_rollout(rollout, task, spec, batch / "rollouts/mine-method-sim")
    # The default rule ends the episode that left its reference, and the summary refuses the undeclared rule.
    assert load(default, 0)[1]["reason"] == "object_deviation"
    with pytest.raises(ValueError, match="differs from declared condition"):
        summarize_set(batch / "evaluation_set.json", root / "refused")
    shutil.rmtree(default)
    run = import_method_rollout(rollout, task, spec, batch / "rollouts/mine-method-sim", overrides=overrides)
    meta = json.loads((run / "run.json").read_text())
    assert meta["initialization"] == {"max_penetration_m": .01} and meta["termination"]["object_deviation_m"] is None
    assert load(run, 0)[1]["reason"] == "target_end"
    report = read_report(summarize_set(batch / "evaluation_set.json", root / "report") / "summary.json")
    assert report["groups"][0]["n_expected"] == 1
    with pytest.raises(ValueError, match="Only dr"):
        import_method_rollout(rollout, task, spec, root / "other", overrides=["mode=sim"])
