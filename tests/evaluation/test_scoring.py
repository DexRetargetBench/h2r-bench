import copy
import json
from pathlib import Path
import shutil
import sys
import weakref

import numpy as np
from omegaconf import OmegaConf
import pytest

import h2r_bench.evaluation.scoring as scoring_module
from h2r_bench.evaluation.aggregate import summarize_set
from h2r_bench.evaluation.conditions import condition_metadata
from h2r_bench.evaluation.metrics import ACCELERATION, JERK, KEYPOINT_ACCELERATION, KEYPOINT_JERK
from h2r_bench.evaluation.recording import FLOAT32_CLOCK
from h2r_bench.evaluation.scoring import Scorer, score_run
import h2r_bench.evaluation.specification as specification_module
from h2r_bench.evaluation.specification import compose_config, keypoint_binding, load_spec, prepare_spec
from h2r_bench.evaluation.reporting import read_report
from h2r_io.files import sha256, write_json


CONDITION = dict(evaluation_mode="sim", backend_implementation="unisim", dr_config_sha256="off",
                 dt_s=1 / 120, initialization={"max_penetration_m": .02},
                 disturbance={"enabled": False}, termination={"object_deviation_m": 1.0})
HANDS = {"right": {"wrist_body": "wrist", "wrist_frame_in_body": [0, 0, 0, 1, 0, 0, 0],
                   "arm": {"joints": [], "control": "position"}, "fingers": {"joints": ["finger"], "control": "position"}}}
SCENE = """<mujoco>
  <compiler angle="radian"/>
  <asset><mesh name="surface" vertex=".1 .2 .3 .2 .2 .3 .1 .3 .3 .1 .2 .4"
    face="0 2 1 0 1 3 0 3 2 1 2 3"/></asset>
  <worldbody>
    <body name="wrist" pos="1 0 0">
      <body name="finger"><joint name="finger" type="hinge" limited="true" range="-2 2"/>
        <geom type="sphere" size=".01"/><body name="tip" pos=".1 0 0"/></body>
    </body>
    <body name="object_bottom" pos="0 0 1">
      <freejoint name="object_bottom_free"/>
      <inertial pos=".03 0 0" mass="1" diaginertia=".1 .1 .1"/>
      <geom name="bottom_visual" type="mesh" mesh="surface" contype="0" conaffinity="0" pos=".01 0 0"/>
      <body name="object_top">
        <joint name="object_hinge" type="hinge" limited="true" range="-2 2"/>
        <inertial pos=".03 0 0" mass="1" diaginertia=".1 .1 .1"/>
        <geom name="top_visual" type="mesh" mesh="surface" contype="0" conaffinity="0" pos=".01 0 0"/>
      </body>
    </body>
  </worldbody></mujoco>"""


def seal_case(synthetic_task, root, frames=5):
    """A static hinged box and a one-finger robot: `frames` reference frames at 30 Hz, nominal 120 Hz physics."""
    p, q = np.zeros((frames, 2, 3)), np.zeros((frames, 2, 4))
    p[..., 2], q[..., 0] = 1, 1
    return synthetic_task(
        root, scene=SCENE, profile="move", sides=["right"], timestep_s=1 / 120,
        part_order=["top", "bottom"], scoring_parts=["bottom", "top"],
        objects={"box": {
            "root": {"part": "bottom", "body": "object_bottom", "joint": "object_bottom_free", "motion": "free"},
            "parts": {"bottom": "object_bottom", "top": "object_top"},
            "joints": {"hinge": {"type": "hinge", "parent": "bottom", "child": "top", "mjcf_name": "object_hinge",
                                 "reference_key": "joint_hinge_rad"}}}},
        arrays=dict(time_s=np.arange(frames) / 30, part_pos_m=p, part_quat_wxyz=q, joint_hinge_rad=np.zeros(frames)),
        semantics={"arm": "fixture", "hand": "fixture", "joint_names": ["finger"], "joint_units": ["rad"], "joint_groups": {},
                   "body_names": ["wrist", "finger"], "hands": HANDS})


def recorded(end_tick, dt):
    """A complete per-tick record: the object at its reference, a cubic finger motion and a fixed wrist."""
    count = end_tick + 1
    time = np.arange(count) * dt
    pose = np.zeros((count, 7))
    pose[:, 2] = pose[:, 3] = 1
    wrist = np.zeros((count, 7))
    wrist[:, 0] = wrist[:, 3] = 1
    return dict(tick=np.arange(count), physics_time_s=time, robot_q=time[:, None]**3, object_q=np.zeros((count, 1)),
                object_bottom_pose=pose, object_top_pose=pose.copy(), wrist_right_pose_wxyz=wrist,
                # Deliberately unrelated to the positions; scoring must not read velocities.
                robot_dq=np.full((count, 1), 50.), object_dq=np.full((count, 1), 90.))


@pytest.fixture
def scoring_case(tmp_path, synthetic_task):
    pytest.importorskip("mujoco")
    task = seal_case(synthetic_task, tmp_path / "task")
    cfg = OmegaConf.to_container(compose_config().metrics, resolve=True)
    spec = prepare_spec(task, tmp_path / "spec", cfg)
    run = tmp_path / "run"
    (run / "seed-11").mkdir(parents=True)
    result = {"reason": "target_end", "complete": True, "last_valid_tick": 16, "last_recorded_tick": 16}
    write_json(run / "run.json", {"format": "h2r-rollout-v2", "task_id": load_spec(spec)[1]["task_id"],
        "task_path": str(task), "seeds": [11, 23], "simulator": "mujoco", "hands": HANDS,
        "body_state_timing": "post_integration", "mode": "sim",
        "backend_implementation": "unisim", "dr_config_sha256": "off",
        # This run recorded every physics tick; the metric grid is every fourth one.
        "dt_s": 1 / 120, "end_tick": 16, "record_hz": 120, "record_stride_ticks": 1,
        "initialization": {"max_penetration_m": .02}, "disturbance": {"enabled": False},
        "termination": {"object_deviation_m": 1.0, "object_deviation_bodies": ["object"]},
        "dr_samples": {"11": "sample-11", "23": "sample-23"},
        "binding": {"method": "fixture"}, "episodes": {"seed-11": result, "seed-23": None}})
    arrays = recorded(16, 1 / 120)
    np.savez(run / "seed-11/physical.npz", **arrays)
    return task, spec, run, arrays, cfg


def test_full_scoring_uses_recorded_positions_only(scoring_case, tmp_path):
    _, spec, run, arrays, _ = scoring_case
    scorer = Scorer(spec)
    r, frames = scorer.episode(run, 11)
    assert r["success"] and r["complete_valid_rollout"]
    assert r["n_frames"] == 5 and r["n_physics_frames"] == 17
    assert r["wrist_pose_source"]["right"] == "recorded_pose"
    assert r["metrics"]["surface_velocity_error_m_s"]["value"] == 0
    assert r["metrics"][ACCELERATION[2]]["value"] == pytest.approx(np.sqrt(np.mean(np.array([.2, .4, .6])**2)))
    assert r["metrics"][JERK[2]]["value"] == pytest.approx(6)
    assert r["metrics"][JERK[0]]["value"] == 0
    assert r["metrics"]["synthesis_time_ratio"]["value"] is None
    assert scorer.points.shape == (2, 128, 3)
    assert np.all(scorer.points[..., 0] >= .11 - 1e-7)
    assert np.all(scorer.points[..., 0] <= .21 + 1e-7)
    arrays["robot_dq"][:] = -999
    arrays["object_dq"][:] = -999
    np.savez(run / "seed-11/physical.npz", **arrays)
    other, _ = scorer.episode(run, 11)
    assert other["metrics"] == r["metrics"]
    # The wrist pose is the recorded one; it is never reconstructed from the executed joints.
    arrays.pop("wrist_right_pose_wxyz")
    np.savez(run / "seed-11/physical.npz", **arrays)
    unrecorded, _ = scorer.episode(run, 11)
    assert unrecorded["wrist_pose_source"] == {} and unrecorded["metrics"][JERK[0]]["value"] is None
    wrist_metrics = JERK[:2] + ACCELERATION[:2]
    assert all(unrecorded["metrics"][name]["value"] is None for name in wrist_metrics)
    assert {k: v for k, v in unrecorded["metrics"].items() if k not in wrist_metrics} == {
        k: v for k, v in r["metrics"].items() if k not in wrist_metrics}
    reports = score_run(run, spec, tmp_path / "scores")
    assert len(reports) == 2 and reports[1]["metrics"]["add_auc_10_pct"]["value"] == 0


def test_initial_collision_failure_reaches_scores_and_summary(scoring_case, tmp_path):
    _, spec, run, _, _ = scoring_case
    diagnostics = {"threshold_m": .02, "collisions": [
        {"body_a": "world", "geom_a": "table", "body_b": "hand", "geom_b": "palm",
         "penetration_m": .028, "position_m": [0, 0, 0]}]}
    detail = "Initial-frame collision exceeds 20 mm: world [table] <-> hand [palm]: 28 mm"
    result = {"reason": "initial_collision", "complete": False, "last_valid_tick": None, "last_recorded_tick": None,
              "detail": detail, "initialization_collision": diagnostics}
    (run / "seed-11/physical.npz").unlink()
    write_json(run / "seed-11/result.json", result)
    manifest = json.loads((run / "run.json").read_text())
    manifest["episodes"]["seed-11"] = result
    write_json(run / "run.json", manifest)
    report, _ = Scorer(spec).episode(run, 11)
    assert not report["success"] and report["failure_reason"] == "initial_collision"
    assert report["failure_detail"] == detail and report["initialization_collision"] == diagnostics
    declaration = {"format": "h2r-evaluation-set-v1", "entries": [
        {"method": "fixture", "spec": str(spec), "run": str(run), "seeds": [11, 23],
         "simulator": "mujoco", "group": "main", **CONDITION}]}
    write_json(tmp_path / "set.json", declaration)
    output = summarize_set(tmp_path / "set.json", tmp_path / "summary")
    summary = read_report(output / "summary.json")
    failed = next(e for e in summary["episodes"] if e["seed"] == 11)
    assert failed["initialization_collision"] == diagnostics and failed["failure_detail"] == detail
    assert summary["groups"][0]["n_expected"] == 2 and summary["groups"][0]["n_success"] == 0


def test_small_step_clock_scoring_requires_explicit_arithmetic(scoring_case, synthetic_task, tmp_path):
    _, _, run, arrays, cfg = scoring_case
    physics_hz, n_frames = 510, 707
    stride = physics_hz // 30
    end_tick = (n_frames - 1) * stride
    dt = 1 / physics_hz
    # A longer nominal 120 Hz task, evaluated at the smaller step: the spec owns that clock.
    task = seal_case(synthetic_task, tmp_path / "long-task", frames=n_frames)
    spec = prepare_spec(task, tmp_path / "small-step-spec", cfg, physics_hz=physics_hz)
    assert (load_spec(spec)[1]["dt_s"], load_spec(spec)[1]["end_tick"]) == (dt, end_tick)
    saved = {key: np.repeat(value[:1], end_tick + 1, axis=0) for key, value in arrays.items()}
    saved["tick"] = np.arange(end_tick + 1)
    value = np.float32(0)
    clock = [float(value)]
    for _ in range(end_tick):
        value = np.float32(value + np.float32(dt))
        clock.append(float(value))
    saved["physics_time_s"] = np.asarray(clock)
    np.savez(run / "seed-11/physical.npz", **saved)
    metadata = json.loads((run / "run.json").read_text())
    metadata.update(task_id=load_spec(spec)[1]["task_id"], physics_time_clock=FLOAT32_CLOCK,
                    simulator="mjwarp", dt_s=dt, end_tick=end_tick, record_hz=physics_hz)
    metadata["episodes"]["seed-11"].update(last_valid_tick=end_tick, last_recorded_tick=end_tick)
    write_json(run / "run.json", metadata)
    scorer = Scorer(spec)
    result, _ = scorer.episode(run, 11)
    assert result["success"] and result["complete_valid_rollout"]
    missing, _ = scorer.episode(run, 23)
    assert not missing["complete_valid_rollout"] and missing["n_physics_frames"] == 0
    assert missing["metrics"]["add_auc_10_pct"]["value"] == 0
    # Without the marker the readback must equal tick * dt; float32 accumulation is not excused.
    metadata.pop("physics_time_clock")
    write_json(run / "run.json", metadata)
    unmarked, _ = scorer.episode(run, 11)
    assert not unmarked["complete_valid_rollout"]
    metadata["physics_time_clock"] = FLOAT32_CLOCK
    write_json(run / "run.json", metadata)
    for invalid in (np.zeros(end_tick + 1), saved["tick"] * 0.002):
        saved["physics_time_s"] = invalid
        np.savez(run / "seed-11/physical.npz", **saved)
        invalid_result, _ = scorer.episode(run, 11)
        assert not invalid_result["success"] and not invalid_result["complete_valid_rollout"]


def test_holes_invalid_frames_and_full_denominators(scoring_case):
    _, spec, run, arrays, _ = scoring_case
    scorer = Scorer(spec)
    arrays["object_top_pose"][8, :3] = np.nan
    np.savez(run / "seed-11/physical.npz", **arrays)
    r, _ = scorer.episode(run, 11)
    assert not r["success"] and not r["complete_valid_rollout"]
    assert r["metrics"]["add_auc_10_pct"]["value"] == pytest.approx(80)
    assert r["metrics"]["object_position_error_cm"]["value"] is None
    arrays["object_top_pose"][8, :3] = [0, 0, 1]
    # A missing non-evaluation tick still makes the physical recording incomplete.
    missing = {k: np.delete(v, 1, axis=0) for k, v in arrays.items()}
    np.savez(run / "seed-11/physical.npz", **missing)
    r, _ = scorer.episode(run, 11)
    assert not r["success"] and r["metrics"]["add_auc_10_pct"]["value"] == 100
    assert r["metrics"][JERK[2]]["value"] is None
    # Transient finite tracking violation outside the grid is not a 30 Hz SR violation.
    arrays["object_top_pose"][1, 0] = 10
    np.savez(run / "seed-11/physical.npz", **arrays)
    assert scorer.episode(run, 11)[0]["success"]


def test_spec_grid_config_identity_and_sealing(scoring_case, tmp_path):
    task, spec, run, _, cfg = scoring_case
    original = load_spec(spec)[1]
    cfg2 = copy.deepcopy(cfg)
    cfg2["success"]["position_threshold_m"] = .04
    alternate = prepare_spec(task, tmp_path / "alternate", cfg2)
    assert load_spec(alternate)[1]["protocol_id"] != original["protocol_id"]
    run_info = json.loads((run / "run.json").read_text())
    run_info["metric_spec_id"] = original["spec_id"]
    write_json(run / "run.json", run_info)
    rescored, _ = Scorer(alternate).episode(run, 11)
    assert rescored["complete_valid_rollout"] and rescored["metric_binding"] == "rescored"
    with np.load(spec / "surface_points.npz") as a, np.load(alternate / "surface_points.npz") as b:
        np.testing.assert_array_equal(a["points"], b["points"])
    cfg2["eval_hz"] = 24
    with pytest.raises(ValueError, match="endpoint"):
        prepare_spec(task, tmp_path / "bad-grid", cfg2)
    # A spec counts ticks of one physics step; a run evaluated with another step is not scored with it.
    assert original["dt_s"] == 1 / 120 and (original["stride_ticks"], original["end_tick"]) == (4, 16)
    other_step = prepare_spec(task, tmp_path / "other-step", cfg, physics_hz=240)
    doubled = load_spec(other_step)[1]
    assert doubled["dt_s"] == 1 / 240 and (doubled["stride_ticks"], doubled["end_tick"]) == (8, 32)
    assert (doubled["task_id"], doubled["protocol_id"]) == (original["task_id"], original["protocol_id"])
    mismatched, _ = Scorer(other_step).episode(run, 11)
    assert not mismatched["success"] and "different physics steps" in mismatched["recording_errors"][0]
    with (spec / "resolved_config.yaml").open("a") as stream:
        stream.write("\nchanged: true\n")
    with pytest.raises(ValueError, match="dependency changed"):
        load_spec(spec)


def test_scored_parts_are_grouped_by_object():
    mujoco = pytest.importorskip("mujoco")
    from h2r_bench.evaluation.specification import scored_objects
    model = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
      <body name="object_cup"><freejoint name="object_cup_free"/><geom size=".1"/></body>
      <body name="object_base"><freejoint name="object_base_free"/><geom size=".1"/>
        <body name="object_lid"><joint name="object_hinge" type="hinge"/><geom size=".1"/></body></body>
      <body name="object_scale"><geom size=".1"/></body>
    </worldbody></mujoco>""")
    task = {"object": {"parts": {name: f"object_{name}" for name in ("cup", "base", "lid", "scale")},
                       "roots": {name: {"body": f"object_{name}", "joint": f"object_{name}_free"}
                                 for name in ("cup", "base")}}}
    # A hinged object is one object named after its root; a free object or a fixed part stands alone.
    assert scored_objects(model, task, ["lid", "cup", "base", "scale"]) == [
        {"name": "base", "parts": ["lid", "base"]}, {"name": "cup", "parts": ["cup"]},
        {"name": "scale", "parts": ["scale"]}]
    assert scored_objects(model, task, ["lid"]) == [{"name": "base", "parts": ["lid"]}]


def test_objects_are_judged_on_their_mean_surface_error_and_specs_are_content_identified(scoring_case, tmp_path):
    task, spec, run, arrays, cfg = scoring_case
    strict_cfg = copy.deepcopy(cfg)
    strict_cfg["success"]["position_threshold_m"] = .03
    strict_path = prepare_spec(task, tmp_path / "strict", strict_cfg)
    # The same task and configuration give the same specification wherever it is prepared.
    again = prepare_spec(task, tmp_path / "elsewhere/strict", strict_cfg)
    assert load_spec(again)[1]["spec_id"] == load_spec(strict_path)[1]["spec_id"] != load_spec(spec)[1]["spec_id"]
    assert load_spec(spec)[1]["objects"] == [{"name": "box", "parts": ["bottom", "top"]}]
    info = json.loads((run / "run.json").read_text())
    info["metric_spec_id"] = load_spec(strict_path)[1]["spec_id"]
    write_json(run / "run.json", info)

    # The hinged top is 8 cm away: the object's two parts average 4 cm.
    arrays["object_top_pose"][4:, 0] = .08
    np.savez(run / "seed-11/physical.npz", **arrays)
    strict, _ = Scorer(strict_path).episode(run, 11)
    current, _ = Scorer(spec).episode(run, 11)
    assert not strict["success"] and strict["metric_binding"] == "predeclared"
    assert strict["first_violation"]["kind"] == "surface_position" and strict["first_violation"]["name"] == "box"
    assert current["success"] and current["metric_binding"] == "rescored"
    assert current["maximum_errors"]["object_surface_error_m"] == pytest.approx([.04])
    assert current["maximum_errors"]["part_surface_error_m"] == pytest.approx([0, .08])
    assert strict["protocol_id"] != current["protocol_id"]
    for name in strict["metrics"]:
        if name != "success_rate_pct":
            assert strict["metrics"][name] == current["metrics"][name]

    arrays["object_top_pose"][-1, 0] = .12
    np.savez(run / "seed-11/physical.npz", **arrays)
    current, _ = Scorer(spec).episode(run, 11)
    first = current["first_violation"]
    assert not current["success"] and current["complete_valid_rollout"]
    assert first["kind"] == "surface_position" and (first["name"], first["column"]) == ("box", 0)
    assert first["tick"] == 16 and first["time_s"] == pytest.approx(4/30) and first["error"] == pytest.approx(.06)
    assert current["maximum_errors"]["surface_error_m"] == pytest.approx(.06)
    assert not current["recording_errors"]

    manifest = tmp_path / "mixed.json"
    write_json(manifest, {"format": "h2r-evaluation-set-v1", "entries": [
        {"method": "fixture", "spec": str(path), "run": str(run), "seeds": [11],
         "simulator": "mujoco", "group": "nominal", **CONDITION} for path in (strict_path, spec)]})
    with pytest.raises(ValueError, match="different metric protocols"):
        summarize_set(manifest, tmp_path / "mixed-report")


def test_summarize_releases_surface_grid_when_switching_specs(scoring_case, tmp_path, monkeypatch):
    task, spec, run, _, _ = scoring_case
    other = shutil.copytree(spec, tmp_path / "other-spec")
    entries = [{"method": "fixture", "case_id": f"case-{i}", "spec": str(path), "task": str(task),
                "run": str(run), "seeds": [11, 23], "simulator": "mujoco", "group": "nominal", **CONDITION}
               for i, path in enumerate((spec, spec, other, spec))]
    manifest = tmp_path / "set.json"
    write_json(manifest, {"format": "h2r-evaluation-set-v1", "entries": entries})
    references = []
    prepare = scoring_module.prepare_reference

    def track_reference(*args, **kwargs):
        assert all(ref() is None for ref in references)
        result = prepare(*args, **kwargs)
        references.append(weakref.ref(result.surface_points))
        return result

    monkeypatch.setattr(scoring_module, "prepare_reference", track_reference)
    # In one process: consecutive entries of one specification share its grid (worker processes free theirs
    # after every entry).
    summarize_set(manifest, tmp_path / "report", workers=1)
    assert len(references) == 3


def test_declared_missing_runs_seed_first_and_pairing(scoring_case, tmp_path):
    _, spec, run, _, _ = scoring_case
    entries = [{"method": "fixture", "spec": str(spec), "run": str(run), "seeds": [11, 23],
                "simulator": "mujoco", "group": "nominal", **CONDITION},
               {"method": "absent", "spec": str(spec), "run": str(tmp_path / "missing"), "seeds": [11, 23],
                "simulator": "mujoco", "group": "nominal", **CONDITION}]
    manifest = tmp_path / "set.json"
    write_json(manifest, {"format": "h2r-evaluation-set-v1", "entries": entries})
    output = summarize_set(manifest, tmp_path / "report")
    summaries = read_report(output / "summary.json")["groups"]
    fixture = next(s for s in summaries if s["method"] == "fixture")
    assert fixture["metrics"]["success_rate_pct"]["mean"] == 50
    assert fixture["metrics"]["success_rate_pct"]["std"] == pytest.approx(np.sqrt(5000))
    assert fixture["metrics"]["add_auc_10_success_pct"]["mean"] == 100
    assert fixture["metrics"]["add_auc_10_success_pct"]["n_seeds_excluded_no_success"] == 1
    assert fixture["metrics"]["add_auc_10_all_pct"]["mean"] == 50
    assert fixture["metrics"]["add_auc_10_all_pct"]["std"] == pytest.approx(np.sqrt(5000))
    assert fixture["metrics"]["add_auc_10_all_pct"]["n_seeds_excluded_no_success"] == 0
    absent = next(s for s in summaries if s["method"] == "absent")
    assert absent["metrics"]["success_rate_pct"]["mean"] == 0
    assert absent["metrics"]["add_auc_10_success_pct"]["mean"] is None
    assert absent["metrics"]["add_auc_10_success_pct"]["status"] == "no_successful_trajectories"
    assert absent["metrics"]["add_auc_10_all_pct"]["mean"] == 0
    assert absent["metrics"]["add_auc_10_all_pct"]["status"] == "valid"
    report = read_report(output / "summary.json")
    assert len(report["episodes"]) == 4
    # Coverage details list a case only for the metrics with excluded or invalid trajectories.
    coverage = [line.split(" | ") for line in (output / "results.md").read_text().split("Coverage details")[-1]
                .splitlines() if line.startswith("| ")][2:]
    label = fixture["sequences"][0]["label"]
    listed = {row[1] for row in coverage if row[0] == f"| {label}"}
    assert "add_auc_10_success_pct" in listed and "success_rate_pct" not in listed
    efficiency = {"synthesis_time_ratio", "online_control_time_ratio"}
    assert {row[1] for row in coverage if row[0] == "| Overall"} == set(fixture["metrics"]) - efficiency
    # The only case of the group has the group's metrics; where the group lists the counts of each seed, the
    # case holds their totals, and its per-seed summaries are its episodes.
    case = fixture["sequences"][0]
    assert "per_seed" not in case and "per_seed" in fixture
    for name, metric in fixture["metrics"].items():
        counts = metric.get("per_seed_counts", [])
        totals = {key: sum(c[key] for c in counts) for key in (counts[0] if counts else {}) if key != "seed"}
        assert case["metrics"][name] == {**{k: v for k, v in metric.items() if k != "per_seed_counts"}, **totals}
    assert fixture["n_expected"] == 2 and fixture["n_success"] == 1
    paired = report["paired_jerk"][0]
    assert all(s["n_common"] == 0 for s in paired["per_seed"])
    assert paired["summary"][JERK[0]]["fixture"]["mean"] is None
    entries.append(copy.deepcopy(entries[0]))
    write_json(manifest, {"format": "h2r-evaluation-set-v1", "entries": entries})
    with pytest.raises(ValueError, match="Duplicate"):
        summarize_set(manifest, tmp_path / "duplicate")


@pytest.mark.parametrize("corruption", ["truncated_npz", "disagreeing_jsonl", "null_row", "bad_tick"])
def test_corrupt_recording_retains_failed_trajectory(scoring_case, corruption):
    _, spec, run, _, _ = scoring_case
    directory = run / "seed-11"
    archive = directory / "physical.npz"
    if corruption == "truncated_npz":
        archive.write_bytes(archive.read_bytes()[:100])
    elif corruption == "disagreeing_jsonl":  # Never silently recovered by choosing one of them.
        (directory / "physical.jsonl").write_text(json.dumps({"tick": 0, "physics_time_s": 0}) + "\n")
    else:
        archive.unlink()
        row = None if corruption == "null_row" else {"tick": "zero"}
        (directory / "physical.jsonl").write_text(json.dumps(row) + "\n")
    result, _ = Scorer(spec).episode(run, 11)
    assert not result["success"]
    assert result["metrics"]["add_auc_10_pct"]["value"] == 0
    assert result["n_expected_physics_frames"] == 17
    assert result["recording_errors"]


def test_missing_run_stays_in_declared_condition(scoring_case, tmp_path):
    _, spec, run, _, _ = scoring_case
    base = dict(method="fixture", spec=str(spec), simulator="mujoco", group="main", **CONDITION)
    entries = [{**base, "run": str(run), "seeds": [11]},
               {**base, "run": str(tmp_path / "missing"), "seeds": [23]}]
    manifest = tmp_path / "set.json"
    write_json(manifest, {"format": "h2r-evaluation-set-v1", "entries": entries})
    output = summarize_set(manifest, tmp_path / "report")
    groups = read_report(output / "summary.json")["groups"]
    assert len(groups) == 1 and groups[0]["n_expected"] == 2
    assert groups[0]["metrics"]["success_rate_pct"]["mean"] == 50
    entries[1].pop("evaluation_mode")
    write_json(manifest, {"format": "h2r-evaluation-set-v1", "entries": entries})
    with pytest.raises(ValueError, match="evaluation_mode"):
        summarize_set(manifest, tmp_path / "undeclared")


def test_unidentified_or_inconsistent_runs_are_invalid(scoring_case):
    _, spec, run, _, _ = scoring_case
    complete = json.loads((run / "run.json").read_text())
    for field, message in (("mode", "evaluation_mode"), ("initialization", "initialization rule"),
                           ("dt_s", "physics step"), ("disturbance", "seed disturbance"),
                           ("num_trajectories", "trajectory count")):
        metadata = {key: value for key, value in complete.items() if key != field}
        if field == "num_trajectories":
            metadata.update(training_seed=42, num_trajectories=10)
        write_json(run / "run.json", metadata)
        result, _ = Scorer(spec).episode(run, 11)
        assert not result["success"]
        assert any(message in error for error in result["recording_errors"])


def test_training_seeds_stay_separate_with_missing_trajectories(scoring_case, tmp_path):
    _, spec, run, _, _ = scoring_case
    entries = []
    for training_seed in (42, 43):
        directory = tmp_path / f"training-{training_seed}"
        shutil.copytree(run, directory)
        info = json.loads((directory / "run.json").read_text())
        info.update(training_seed=training_seed, num_trajectories=2)
        write_json(directory / "run.json", info)
        entries.append({"method": "fixture", "spec": str(spec), "run": str(directory),
                        "seeds": [11, 23], "training_seed": training_seed,
                        "simulator": "mujoco", "group": "nominal", **CONDITION})
    entries.append({**entries[1], "method": "absent", "run": str(tmp_path / "missing")})
    manifest = tmp_path / "set.json"
    write_json(manifest, {"format": "h2r-evaluation-set-v1", "entries": entries})
    output = summarize_set(manifest, tmp_path / "report")
    report = read_report(output / "summary.json")
    assert len(report["episodes"]) == 6
    assert [(g["method"], g["training_seed"]) for g in report["groups"]] == [
        ("fixture", 42), ("absent", 43), ("fixture", 43)]
    for group in report["groups"]:
        assert group["metrics"]["success_rate_pct"]["mean"] == (0 if group["method"] == "absent" else 50)
        assert group["metrics"]["success_rate_pct"]["n_seeds_expected"] == 2
    # An existing run must not be attributed to another training seed, even
    # when the evaluation seed list and task are identical.
    entries[0]["training_seed"] = 44
    write_json(manifest, {"format": "h2r-evaluation-set-v1", "entries": entries})
    with pytest.raises(ValueError, match="training_seed differs"):
        summarize_set(manifest, tmp_path / "misattributed")


def test_mode_dr_physics_step_and_initialization_rule_are_separate_groups(scoring_case, tmp_path):
    task, spec, run, _, cfg = scoring_case
    base = json.loads((run / "run.json").read_text())
    # The same task evaluated at 240 Hz has its own metric spec and twice the ticks.
    fast_spec = prepare_spec(task, tmp_path / "fast-spec", cfg, physics_hz=240)
    fast = tmp_path / "fast"
    (fast / "seed-11").mkdir(parents=True)
    np.savez(fast / "seed-11/physical.npz", **recorded(32, 1 / 240))
    info = {**copy.deepcopy(base), "dt_s": 1 / 240, "end_tick": 32, "record_hz": 240, "binding": {"method": "fast"}}
    info["episodes"]["seed-11"].update(last_valid_tick=32, last_recorded_tick=32)
    write_json(fast / "run.json", info)
    # ...and at the nominal step under DR or with a stricter admission threshold.
    for method, change in (("dr", {"mode": "sim-dr", "dr_config_sha256": "half"}),
                           ("strict", {"initialization": {"max_penetration_m": .01}})):
        shutil.copytree(run, tmp_path / method)
        write_json(tmp_path / method / "run.json", {**base, **change, "binding": {"method": method}})
    entries = [{"method": method, "spec": str(path), "run": str(directory), "seeds": [11, 23], "simulator": "mujoco",
                "group": "same-name", **condition_metadata(json.loads((directory / "run.json").read_text()))}
               for method, path, directory in (("fixture", spec, run), ("fast", fast_spec, fast),
                                               ("dr", spec, tmp_path / "dr"), ("strict", spec, tmp_path / "strict"))]
    manifest = tmp_path / "conditions.json"
    write_json(manifest, {"format": "h2r-evaluation-set-v1", "entries": entries})
    report = read_report(summarize_set(manifest, tmp_path / "report") / "summary.json")
    # One group name and one task, but four evaluation conditions: no two methods are compared.
    groups = {g["method"]: g for g in report["groups"]}
    assert {m: (g["evaluation_mode"], g["dt_s"], g["initialization"]["max_penetration_m"])
            for m, g in groups.items()} == {"fixture": ("sim", 1 / 120, .02), "fast": ("sim", 1 / 240, .02),
                                            "dr": ("sim-dr", 1 / 120, .02), "strict": ("sim", 1 / 120, .01)}
    assert all(g["metrics"]["success_rate_pct"]["mean"] == 50 for g in groups.values())
    assert report["paired_jerk"] == []  # No group holds two methods.
    # A run cannot be filed under another condition than the one it was evaluated with.
    disturbance = {"enabled": True, "hold_s": 1 / 30, "linear_acceleration_std_m_s2": .1,
                   "angular_acceleration_std_rad_s2": .3}
    for field, value in (("dt_s", 1 / 240), ("initialization", {"max_penetration_m": .01}),
                         ("disturbance", disturbance)):
        write_json(manifest, {"format": "h2r-evaluation-set-v1", "entries": [{**entries[0], field: value}]})
        with pytest.raises(ValueError, match=f"Run {field} differs from declared condition"):
            summarize_set(manifest, tmp_path / f"misdeclared-{field}")


def test_inactive_dr_changes_keep_methods_in_one_comparison(scoring_case, tmp_path):
    from h2r_bench.evaluation.randomization import default_dr, resolve_dr, Samples

    _, spec, run, _, _ = scoring_case
    entries = []
    # Requests that differ only in disabled terms and in the switch of an empty pipeline.
    for method, bounds in [("first", [.9, 1.1]), ("second", [.5, 1.5])]:
        directory = tmp_path / method
        shutil.copytree(run, directory)
        info = json.loads((directory / "run.json").read_text())
        requested = default_dr()
        requested["enabled"] = method == "second"
        for term in requested["shared"].values():
            term["enabled"] = False
        requested["shared"]["object_mass"]["multiplier_range"] = bounds
        dr = resolve_dr(requested, "sim-dr", "mujoco")
        info.update(mode="sim-dr", dr_config_sha256=dr["sha256"], backend_implementation="unisim",
                    dr_enabled=dr["enabled"], has_nonzero_randomization=dr["has_nonzero_randomization"],
                    dr_samples={str(s): Samples(info["task_id"], s, dr).identity for s in info["seeds"]},
                    binding={"method": method})
        write_json(directory / "run.json", info)
        entries.append({"method": method, "spec": str(spec), "run": str(directory),
                        "seeds": [11, 23], "simulator": "mujoco", "group": "paired", **condition_metadata(info)})
    manifest = tmp_path / "inactive-dr.json"
    write_json(manifest, {"format": "h2r-evaluation-set-v1", "entries": entries})
    report = summarize_set(manifest, tmp_path / "inactive-dr-report")
    paired = read_report(report / "summary.json")["paired_jerk"]
    assert len(paired) == 1 and paired[0]["methods"] == ["first", "second"]
    assert paired[0]["dr_enabled"] is None and paired[0]["has_nonzero_randomization"] is False


def test_paired_methods_require_the_same_samples(scoring_case, tmp_path):
    _, spec, run, _, _ = scoring_case
    other = tmp_path / "other"
    shutil.copytree(run, other)
    entries = []
    for directory, method, sample in [(run, "first", "sample"), (other, "second", "changed")]:
        info = json.loads((directory / "run.json").read_text())
        info.update(mode="sim-dr", dr_config_sha256="half", backend_implementation="unisim",
                    dr_samples={"11": sample, "23": "other-seed"}, binding={"method": method})
        write_json(directory / "run.json", info)
        entries.append({"method": method, "spec": str(spec), "run": str(directory),
                        "seeds": [11, 23], "simulator": "mujoco", "group": "paired", **condition_metadata(info)})
    manifest = tmp_path / "paired.json"
    write_json(manifest, {"format": "h2r-evaluation-set-v1", "entries": entries})
    with pytest.raises(ValueError, match="samples differ"):
        summarize_set(manifest, tmp_path / "rejected")


def test_batch_cli_scoring_and_saved_manifest_replay(scoring_case, tmp_path, monkeypatch, capsys):
    from h2r_bench.cli import main

    task, _, run, _, _ = scoring_case
    monkeypatch.chdir(tmp_path)

    def invoke(*args):
        monkeypatch.setattr(sys, "argv", ["h2r-bench", *map(str, args)])
        main()
        return Path(capsys.readouterr().out.strip())

    batch = invoke("create-evaluation-batch", "--label", "fixture")
    assert batch.parent == tmp_path / "runs/evaluation"
    spec = invoke("prepare-metrics", f"task={task}", f"batch={batch}", "name=fixture")
    assert spec == batch / "inputs/metric-specs/fixture"
    assert load_spec(spec)[0] == task
    assert not (tmp_path / ".hydra").exists()
    assert not (tmp_path / "runs/metrics").exists()
    saved_run = batch / "rollouts/fixture-mujoco"
    shutil.copytree(run, saved_run)
    scores = invoke("score-evaluation", "--run", saved_run, "--spec", spec, "--batch", batch, "--name", "single-run")
    assert (scores / "seed-11/metrics.json").is_file()

    manifest_path = batch / "evaluation_set.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["entries"] = [{"method": "fixture", "spec": "inputs/metric-specs/fixture",
                            "run": "rollouts/fixture-mujoco", "task": str(task), "seeds": [11, 23],
                            "simulator": "mujoco", "group": "nominal", **CONDITION}]
    write_json(manifest_path, manifest)
    report = invoke("summarize-evaluations", "--batch", batch)
    assert report.parent == batch / "reports"
    original = read_report(report / "summary.json")
    copied = original["evaluation_set"]
    for key, expected in (("run", saved_run), ("spec", spec), ("task", task)):
        assert (report / copied["entries"][0][key]).resolve() == expected
    assert json.loads(manifest_path.read_text()) == manifest
    repeat = invoke("summarize-evaluations", "--evaluation-set", report / "summary.json", "--batch", batch)
    assert repeat != report
    repeated = read_report(repeat / "summary.json")
    assert repeated["groups"] == original["groups"]
    assert repeated["episodes"] == original["episodes"]


def test_checkpoint_identity_and_no_filename_inference(scoring_case, tmp_path):
    _, spec, run, _, _ = scoring_case
    info = json.loads((run / "run.json").read_text())
    info["binding"]["controller"] = {"checkpoint": "/model_123.pt", "sha256": "first"}
    write_json(run / "run.json", info)
    entry = {"method": "fixture", "spec": str(spec), "run": str(run), "seeds": [11],
             "simulator": "mujoco", "group": "nominal", **CONDITION}
    manifest = tmp_path / "set.json"
    write_json(manifest, {"format": "h2r-evaluation-set-v1", "entries": [entry]})
    output = summarize_set(manifest, tmp_path / "report")
    report = read_report(output / "summary.json")
    assert report["inputs"][0]["checkpoint"]["iteration"] is None
    assert report["groups"][0]["iteration"] is None
    assert report["inputs"][0]["run_sha256"] == sha256(run / "run.json")
    other = tmp_path / "other"
    shutil.copytree(run, other)
    info["binding"]["controller"].update(sha256="second", completed_iterations=456)
    write_json(other / "run.json", info)
    write_json(manifest, {"format": "h2r-evaluation-set-v1", "entries": [entry, {**entry, "run": str(other), "seeds": [23]}]})
    with pytest.raises(ValueError, match="Different checkpoints"):
        summarize_set(manifest, tmp_path / "mixed")
    assert not (tmp_path / "mixed").exists()


def test_build_and_controller_time_reach_the_summary_beside_the_scores(scoring_case, tmp_path):
    _, spec, run, _, _ = scoring_case
    checkpoint = tmp_path / "policy.safetensors"
    checkpoint.write_text("weights")
    record = tmp_path / "methods/fixture/build.jsonl"
    record.parent.mkdir(parents=True)

    def stage(**fields):
        return json.dumps({"format": "h2r-build-stage-v1", "command": ["method"], "host": {"hostname": "node"},
                           "visible_gpus": [{"index": 0, "uuid": "GPU-a", "name": "A800"}], **fields}) + "\n"

    record.write_text(stage(stage="prepare", status="succeeded", wall_s=30.) +
                      stage(stage="train", status="failed", wall_s=5., artifact={"path": str(checkpoint), "sha256": None}) +
                      stage(stage="train", status="succeeded", wall_s=600.,
                            artifact={"path": str(checkpoint), "sha256": sha256(checkpoint)}))
    info = json.loads((run / "run.json").read_text())
    info["binding"]["controller"] = {"checkpoint": str(checkpoint), "sha256": sha256(checkpoint)}
    info.update(controller_start_wait_s=12., controller_step_wait_s=2., control_steps=4, physics_ticks=16)
    write_json(run / "run.json", info)
    entry = {"method": "fixture", "spec": str(spec), "run": str(run), "seeds": [11, 23], "simulator": "mujoco",
             "group": "nominal", "build_record": str(record), **CONDITION}
    manifest = tmp_path / "set.json"
    write_json(manifest, {"format": "h2r-evaluation-set-v1", "entries": [entry]})
    output = summarize_set(manifest, tmp_path / "report")
    report = read_report(output / "summary.json")
    source = report["inputs"][0]
    assert source["checkpoint"]["sha256"] == sha256(checkpoint)
    assert (output / source["build_record"]).resolve() == record
    build = source["resources"]["build"]
    assert (build["verification"], build["status"], build["wall_s"]) == ("checkpoint_sha256", "complete", 630.)
    online = source["resources"]["online"]
    assert online["controller_step_ms"] == 500. and online["controller_s_per_simulated_s"] == pytest.approx(15.)
    group = report["groups"][0]
    assert group["sequences"][0]["resources"]["build"] == build
    assert group["resources"]["build"]["wall_s"]["total"] == 630. and group["resources"]["build"]["n_verified"] == 1
    assert group["resources"]["online"]["controller_step_ms"]["mean"] == 500.
    human = source["resources"]["human_s"]
    assert human > 0 and group["sequences"][0]["resources"]["human_s"] == human
    # Efficiency: successful build time per human second; the failed attempt is excluded.
    for row in (group, group["sequences"][0]):
        ratio = row["metrics"]["synthesis_time_ratio"]
        assert (ratio["status"], ratio["population"], ratio["std"]) == ("valid", "all_input", None)
        assert ratio["mean"] == pytest.approx(630. / human)
    # The snapshot keeps the record relative to the report and replays the same resources.
    repeat = read_report(summarize_set(output / "summary.json", tmp_path / "repeat") / "summary.json")
    assert repeat["groups"] == report["groups"] and repeat["inputs"][0]["resources"] == source["resources"]
    # A record whose latest product is another checkpoint is not this checkpoint's build.
    with record.open("a") as stream:
        stream.write(stage(stage="train", status="succeeded", wall_s=1., artifact={"path": "other", "sha256": "other"}))
    with pytest.raises(ValueError, match="not the evaluated checkpoint"):
        summarize_set(manifest, tmp_path / "mismatch")
    assert not (tmp_path / "mismatch").exists()


def test_a_shared_build_reaches_each_case_and_counts_once(scoring_case, tmp_path):
    _, spec, run, _, _ = scoring_case
    checkpoint = tmp_path / "policy.pt"
    checkpoint.write_text("weights")
    info = json.loads((run / "run.json").read_text())
    info["binding"]["controller"] = {"checkpoint": str(checkpoint), "sha256": sha256(checkpoint)}
    write_json(run / "run.json", info)

    def record(path, **fields):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"format": "h2r-build-stage-v1", "command": ["method"], "status": "succeeded",
                                    "host": {"hostname": "node"}, **fields}) + "\n")
        return str(path)

    shared = record(tmp_path / "group/build.jsonl", stage="train", wall_s=600., cases=["a", "b"],
                    artifact={"path": str(checkpoint), "sha256": sha256(checkpoint)})
    with open(shared, "a") as stream:  # a group-level preparation step
        stream.write(json.dumps({"format": "h2r-build-stage-v1", "command": ["pack"], "status": "succeeded",
                                 "host": {"hostname": "node"}, "stage": "prepare", "wall_s": 4.,
                                 "cases": ["a", "b"]}) + "\n")
    entries = [{"method": "fixture", "case_id": case, "spec": str(spec), "run": str(run), "seeds": [11],
                "simulator": "mujoco", "group": "nominal", "shared_build_record": shared,
                "build_record": record(tmp_path / f"{case}/build.jsonl", stage="prepare", wall_s=wall), **CONDITION}
               for case, wall in (("a", 10.), ("b", 30.))]
    manifest = tmp_path / "set.json"
    write_json(manifest, {"format": "h2r-evaluation-set-v1", "entries": entries})
    output = summarize_set(manifest, tmp_path / "report")
    report = read_report(output / "summary.json")
    builds = [s["resources"]["build"] for s in report["inputs"]]
    assert [b["wall_s"] for b in builds] == [614., 634.]
    assert all(b["verification"] == "checkpoint_sha256" and b["stages"]["train"]["shared"]["n_cases"] == 2
               for b in builds)
    totals = report["groups"][0]["resources"]["build"]
    assert (totals["stages"]["train"]["total"], totals["wall_s"]["total"]) == (600., 644.)
    assert totals["stages"]["prepare"]["total"] == 44.
    # Both cases run the same task: each takes half of every shared run.
    assert [b["processing_s"] for b in builds] == [312., 332.]
    assert report["groups"][0]["metrics"]["synthesis_time_ratio"]["processing_s"] == 644.


def bind_contact_trace(scorer, run, seed, forces, *, regions=("right_thumb", "right_index"), error=""):
    """Give a contact-aware specification and a recorded per-finger force trace to the fixture run."""
    binding = {"regions": [{"name": name, "side": "right", "finger": name[6:], "bodies": [f"{name}_link"]}
                           for name in regions],
               "finger_map": {"source": "fixture", "sha256": "0"}, "target_parts": ["bottom"],
               "target_bodies": ["object"], "target_weight_n": 1.5}
    scorer.spec["contact"] = binding
    manifest = json.loads((run / "run.json").read_text())
    manifest["finger_contact_forces"] = {"format": "h2r-finger-contact-forces-v1", "regions": binding["regions"],
                                         "target_bodies": ["object"], "dt_s": scorer.spec["dt_s"]}
    write_json(run / "run.json", manifest)
    forces = np.asarray(forces, dtype=float)
    np.savez(run / f"seed-{seed}/finger_contact_forces.npz", solve_tick=np.arange(len(forces)),
             normal_force_n=forces, regions=np.array(regions), target_bodies=np.array(["object"]),
             dt_s=np.array(scorer.spec["dt_s"]), error=np.array(error))


def test_contact_chattering_scored_from_the_physics_clock_trace(scoring_case):
    _, spec, run, _, _ = scoring_case
    scorer = Scorer(spec)
    # The synthetic robot has no finger map: its specification binds no regions.
    assert scorer.spec["contact"] is None
    r, _ = scorer.episode(run, 11)
    assert r["metrics"]["contact_chattering_rate_200ms"]["reason"] == "robot_without_finger_regions"
    # 16 solve intervals of 1/120 s and a 30 Hz metric frame of 4 intervals.
    forces = np.zeros((16, 2))
    forces[:, 0] = [1] * 6 + [0] * 2 + [1] * 8  # A 2-interval break is shorter than a frame: absorbed.
    bind_contact_trace(scorer, run, 11, forces)
    r, _ = scorer.episode(run, 11)
    assert r["metrics"]["contact_chattering_rate_200ms"]["value"] == 0
    assert r["metrics"]["contact_coverage_pct"]["value"] == 100
    forces[:, 0] = [1] * 6 + [0] * 4 + [1] * 6  # One frame long: an event.
    bind_contact_trace(scorer, run, 11, forces)
    r, _ = scorer.episode(run, 11)
    assert r["metrics"]["contact_chattering_rate_200ms"]["value"] == pytest.approx(1 / (2 * 16 / 120))
    assert "contact_chattering_rate_100ms" not in r["metrics"]
    assert r["metrics"]["contact_coverage_pct"]["value"] == pytest.approx(100 * 12 / 16)
    assert r["contact"]["events"][0]["start_tick"] == 6
    # Thumb frame means 1, .5, .5, 1: mean |ΔF| 1/3 N per 1/30 s over a mean loaded force of 2/3 N.
    assert r["metrics"]["contact_force_fluctuation_per_s"]["value"] == pytest.approx(15)
    assert r["metrics"]["grip_force_to_weight"]["value"] == pytest.approx(0.75 / 1.5)
    assert "finger_contact_forces.npz" in r["input_files"]
    # Never touching the target is reported as such, with zero coverage.
    bind_contact_trace(scorer, run, 11, np.zeros((16, 2)))
    r, _ = scorer.episode(run, 11)
    assert r["metrics"]["contact_chattering_rate_200ms"]["status"] == "no_contact"
    assert r["metrics"]["contact_coverage_pct"]["value"] == 0


@pytest.mark.parametrize("change, status, reason", [
    (lambda f: f[:10], "invalid_trace", "trace_does_not_cover_the_task"),
    (lambda f: f[:, :1], "invalid_trace", "one force per finger"),
    (lambda f: np.where(f > 0, -1, 0), "invalid_trace", "finite and nonnegative"),
])
def test_contact_trace_must_cover_the_task_with_valid_forces(scoring_case, change, status, reason):
    _, spec, run, _, _ = scoring_case
    scorer = Scorer(spec)
    bind_contact_trace(scorer, run, 11, change(np.ones((16, 2))))
    r, _ = scorer.episode(run, 11)
    m = r["metrics"]["contact_chattering_rate_200ms"]
    assert m["status"] == status and reason in m["reason"] and m["value"] is None
    assert r["metrics"]["contact_coverage_pct"]["value"] is None
    # The other metrics keep their own validity.
    assert r["success"] and r["metrics"][JERK[2]]["value"] == pytest.approx(6)


def test_contact_trace_identity_and_early_termination(scoring_case):
    _, spec, run, arrays, _ = scoring_case
    scorer = Scorer(spec)
    bind_contact_trace(scorer, run, 11, np.ones((16, 2)), regions=("right_index", "right_thumb"))
    scorer.spec["contact"]["regions"].reverse()
    r, _ = scorer.episode(run, 11)
    assert r["metrics"]["contact_coverage_pct"]["status"] == "invalid_trace"
    bind_contact_trace(scorer, run, 11, np.ones((16, 2)), error="capacity exceeded")
    assert scorer.episode(run, 11)[0]["metrics"]["contact_coverage_pct"]["status"] == "invalid_trace"
    # An early-terminated rollout keeps its observed prefix, but no full-trajectory rate.
    bind_contact_trace(scorer, run, 11, np.ones((8, 2)))
    np.savez(run / "seed-11/physical.npz", **{k: v[:9] for k, v in arrays.items()})
    write_json(run / "seed-11/result.json", {"reason": "object_deviation", "complete": False,
                                             "last_valid_tick": 8, "last_recorded_tick": 8})
    manifest = json.loads((run / "run.json").read_text())
    manifest["episodes"]["seed-11"] = json.loads((run / "seed-11/result.json").read_text())
    write_json(run / "run.json", manifest)
    r, _ = scorer.episode(run, 11)
    assert not r["success"]
    assert r["metrics"]["contact_chattering_rate_200ms"]["status"] == "incomplete_or_invalid"
    assert r["metrics"]["contact_coverage_pct"]["value"] is None
    # A seed without any trace is unavailable, not zero.
    assert scorer.episode(run, 23)[0]["metrics"]["contact_chattering_rate_200ms"]["reason"] == "missing_trace"


def test_keypoint_motion_uses_the_task_model_at_recorded_joints(scoring_case):
    _, spec, run, arrays, _ = scoring_case
    scorer = Scorer(spec)
    # The synthetic robot has no keypoint map: its specification binds none and the metric stays empty.
    assert scorer.spec["keypoints"] is None and scorer.hand_kinematics(np.zeros((2, 1))) == ({}, {})
    unbound, _ = scorer.episode(run, 11)
    assert unbound["metrics"][KEYPOINT_JERK]["status"] == "unavailable"
    assert unbound["metrics"][KEYPOINT_ACCELERATION]["status"] == "unavailable"
    scorer.spec["keypoints"] = {"hands": {"right": ["tip"]}}
    scorer.spec["hands"]["right"]["wrist_frame_in_body"] = [0, 0, .5, 1, 0, 0, 0]
    # The wrist frame first, then the tip 0.1 m from the hinge about z of a wrist at x = 1.
    np.testing.assert_allclose(scorer.hand_kinematics(np.array([[0.], [np.pi / 2]]))[0]["right"],
                               [[[1, 0, .5], [1.1, 0, 0]], [[1, 0, .5], [1, .1, 0]]], atol=1e-12)
    scorer.spec["hands"]["right"]["wrist_frame_in_body"] = [0, 0, 0, 1, 0, 0, 0]
    r, _ = scorer.episode(run, 11)
    angle = (np.arange(5) / 30)**3
    tip = np.column_stack((1 + .1 * np.cos(angle), .1 * np.sin(angle), np.zeros(5)))
    jerk = np.diff(tip, n=3, axis=0) * 30**3
    m = r["metrics"][KEYPOINT_JERK]
    # RMS over the two samples and both keypoints; the wrist frame does not move.
    assert m["value"] == pytest.approx(np.sqrt(np.sum(jerk**2) / 4))
    # The tip moves on a 0.1 m arc with an angular jerk of 6 rad/s^3.
    assert m["value"] == pytest.approx(.6 / np.sqrt(2), rel=1e-3)
    assert m["hands"]["right"]["n_keypoints"] == 2 and m["n_samples"] == 2 and m["unit"] == "m/s^3"
    # The same positions differenced twice: three samples of the tip, RMS over them and both keypoints.
    a = r["metrics"][KEYPOINT_ACCELERATION]
    assert a["value"] == pytest.approx(np.sqrt(np.sum((np.diff(tip, n=2, axis=0) * 30**2)**2) / 6))
    assert a["hands"]["right"]["n_keypoints"] == 2 and a["n_samples"] == 3 and a["unit"] == "m/s^2"
    keypoint_metrics = {KEYPOINT_ACCELERATION, KEYPOINT_JERK}
    assert {k: v for k, v in r["metrics"].items() if k not in keypoint_metrics} == {
        k: v for k, v in unbound["metrics"].items() if k not in keypoint_metrics}
    # A task model that cannot be bound stops scoring; it is not turned into a failed trajectory.
    scorer.release_surface_reference()
    scorer.spec["keypoints"] = {"hands": {"right": ["absent"]}}
    with pytest.raises(RuntimeError, match="hand keypoints"):
        scorer.episode(run, 11)
    # An early-terminated rollout has no full-trajectory jerk.
    scorer.spec["keypoints"] = {"hands": {"right": ["tip"]}}
    np.savez(run / "seed-11/physical.npz", **{k: v[:9] for k, v in arrays.items()})
    write_json(run / "seed-11/result.json", {"reason": "object_deviation", "complete": False,
                                             "last_valid_tick": 8, "last_recorded_tick": 8})
    manifest = json.loads((run / "run.json").read_text())
    manifest["episodes"]["seed-11"] = json.loads((run / "seed-11/result.json").read_text())
    write_json(run / "run.json", manifest)
    early = scorer.episode(run, 11)[0]["metrics"]
    assert {early[name]["status"] for name in keypoint_metrics} == {"incomplete_or_invalid"}


def test_keypoint_map_is_checked_on_the_task_model(tmp_path, monkeypatch):
    mujoco = pytest.importorskip("mujoco")
    # Sided body names, as a keypoint map addresses them; the object body is outside the hand.
    scene = SCENE.replace('<body name="finger">', '<body name="right_finger">').replace(
        'name="tip"', 'name="right_tip"').replace('name="object_top"', 'name="object_right"')
    model = mujoco.MjModel.from_xml_string(scene)
    task = {"semantics": {"hand": "fixture"}}
    monkeypatch.setattr(specification_module, "config_directory", lambda: tmp_path)
    assert keypoint_binding(model, task, HANDS) is None

    def mapped(keypoints):
        (tmp_path / "evaluation/hands/fixture").mkdir(parents=True, exist_ok=True)
        OmegaConf.save(OmegaConf.create({"keypoints": keypoints}), tmp_path / "evaluation/hands/fixture/keypoints.yaml")
        return keypoint_binding(model, task, HANDS)

    binding = mapped({"index": ["{side}_finger", "{side}_tip"]})
    assert binding["hands"] == {"right": ["right_finger", "right_tip"]}
    assert binding["keypoint_map"] == {"source": "evaluation/hands/fixture/keypoints.yaml",
                                       "sha256": sha256(tmp_path / "evaluation/hands/fixture/keypoints.yaml")}
    for keypoints, message in (({"index": ["{side}_finger"], "thumb": ["{side}_finger"]}, "listed twice"),
                               ({"index": ["{side}_fingertip"]}, "missing from the model"),
                               ({"index": ["object_{side}"]}, "not below"),
                               ({"index": ["right_finger"]}, "body patterns"),
                               ({"index": []}, "body patterns")):
        with pytest.raises(ValueError, match=message):
            mapped(keypoints)


def test_distances_from_the_human_hand_use_the_correspondence_at_recorded_joints(scoring_case, tmp_path, monkeypatch,
                                                                                 synthetic_task):
    from h2r_bench.evaluation.correspondence import HandCorrespondence

    _, spec, run, arrays, cfg = scoring_case
    # The synthetic robot's hand model has no correspondence: the metrics are unavailable, not zero.
    unbound, _ = Scorer(spec).episode(run, 11)
    assert load_spec(spec)[1]["human_hands"] is None
    assert unbound["metrics"]["human_fingertip_error_cm"]["status"] == "unavailable"
    # MANO axes turned 90 degrees about z; every fingertip at the robot's tip body, 0.1 m from the hinge.
    axes = np.array([[0., -1, 0], [1, 0, 0], [0, 0, 1]])
    correspondence = HandCorrespondence({"right": axes}, (0, 1, 2, 3, 4), (("tip", np.zeros(3)),) * 5, "fixture", "0")
    monkeypatch.setattr(specification_module, "load_correspondence", lambda hand: correspondence)
    # The synthetic demo's MANO hand rests at the origin, unrotated, with every vertex there.
    bound = prepare_spec(seal_case(synthetic_task, tmp_path / "bound-task"), tmp_path / "bound-spec", cfg)
    scorer = Scorer(bound)
    assert scorer.spec["human_hands"]["hands"]["right"]["fingertips"][0] == {"body": "tip", "xyz": [0, 0, 0]}
    assert scorer.spec["protocol_id"] == load_spec(spec)[1]["protocol_id"]
    r, _ = scorer.episode(run, 11)
    angle = (np.arange(5) / 30)**3
    tip = np.column_stack((1 + .1 * np.cos(angle), .1 * np.sin(angle), np.zeros(5)))
    m = r["metrics"]
    assert m["human_wrist_position_error_cm"]["value"] == pytest.approx(100)
    assert m["human_wrist_orientation_error_deg"]["value"] == pytest.approx(90)
    assert m["human_fingertip_error_cm"]["value"] == pytest.approx(100 * np.linalg.norm(tip, axis=1).mean())
    assert m["human_fingertip_error_cm"]["direction"] == "none"
    assert m["human_fingertip_error_cm"]["hands"]["right"]["value"] == m["human_fingertip_error_cm"]["value"]
    # An early-terminated rollout has no full-trajectory distance.
    np.savez(run / "seed-11/physical.npz", **{k: v[:9] for k, v in arrays.items()})
    write_json(run / "seed-11/result.json", {"reason": "object_deviation", "complete": False,
                                             "last_valid_tick": 8, "last_recorded_tick": 8})
    manifest = json.loads((run / "run.json").read_text())
    manifest["episodes"]["seed-11"] = json.loads((run / "seed-11/result.json").read_text())
    write_json(run / "run.json", manifest)
    short, _ = scorer.episode(run, 11)
    assert short["metrics"]["human_wrist_position_error_cm"]["status"] == "incomplete_or_invalid"
    assert short["metrics"]["human_wrist_position_error_cm"]["value"] is None
