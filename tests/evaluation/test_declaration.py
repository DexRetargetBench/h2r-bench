"""Predeclared entries carry the same condition identity as the evaluator."""
import json
import os

import numpy as np
from omegaconf import OmegaConf
import pytest

from h2r_bench.evaluation.conditions import condition_metadata
from h2r_bench.evaluation.declaration import declare
from h2r_bench.evaluation.layout import create_batch
from h2r_bench.evaluation.randomization import default_dr, resolve_dr
from h2r_bench.evaluation.specification import VERSION, compose_config, spec_identity
from h2r_io.files import write_json


def seal_spec(path, task, dt_s=1 / 300):
    """The fields evaluate-server checks against its condition; no surface samples are needed for that."""
    path.mkdir(parents=True)
    spec = {"format": VERSION, "parameters": OmegaConf.to_container(compose_config().metrics, resolve=True),
            "task_id": json.loads((task / "task.json").read_text())["task_id"],
            "task_path": os.path.relpath(task, path), "dt_s": dt_s, "stride_ticks": round(1 / (30 * dt_s)),
            "files": {}}
    write_json(path / "metric_spec.json", {**spec, "spec_id": spec_identity(spec)})


@pytest.fixture
def batch(tmp_path, synthetic_task):
    """A batch with one sealed task (0.1 s at a nominal 300 Hz) and a metric spec directory."""
    batch = create_batch("declare", tmp_path)
    unit = np.tile([1., 0, 0, 0], (4, 1, 1))
    synthetic_task(batch / "inputs/tasks/demo", scene="<mujoco/>", part_order=["box"], timestep_s=1 / 300,
                   objects={"box": {"root": {"part": "box", "body": "object_box", "joint": "object_box_free",
                                             "motion": "free"}, "parts": {"box": "object_box"}, "joints": {}}},
                   arrays=dict(time_s=np.arange(4) / 30, part_pos_m=np.zeros((4, 1, 3)), part_quat_wxyz=unit),
                   semantics={"joint_names": [], "joint_units": [], "body_names": [], "hands": {"left": {}, "right": {}}})
    seal_spec(batch / "inputs/metric-specs/demo", batch / "inputs/tasks/demo")
    seal_spec(batch / "inputs/metric-specs/demo-600hz", batch / "inputs/tasks/demo", dt_s=1 / 600)
    return batch


def test_declares_explicit_sim_and_sim_dr_with_resolved_conditions_and_rejects_duplicates(batch):
    entries = declare(batch, method="ConTrack-H2R", case_id="demo", task="inputs/tasks/demo",
                      spec=batch / "inputs/metric-specs/demo", run_prefix="contrack", backend="mjwarp",
                      seeds=[0, 1], training_seed=0, training_backend="mjwarp", group_prefix="sharpa",
                      modes=["sim", "sim-dr"], overrides=["dr.shared.object_force.enabled=false"])
    saved = json.loads((batch / "evaluation_set.json").read_text())["entries"]
    assert saved == entries
    assert [(e["group"], e["run"], e["spec"], e["task"]) for e in entries] == [
        ("sharpa-sim", "rollouts/contrack-sim", "inputs/metric-specs/demo", "inputs/tasks/demo"),
        ("sharpa-sim-dr", "rollouts/contrack-sim-dr", "inputs/metric-specs/demo", "inputs/tasks/demo")]
    dr = default_dr()
    dr["shared"]["object_force"]["enabled"] = False
    for entry, mode in zip(entries, ("sim", "sim-dr")):
        expected = resolve_dr(dr, mode, "mjwarp")
        assert entry["dr_config_sha256"] == expected["sha256"]
        # The task's nominal step and evaluate.yaml's admission rule, as evaluate-server resolves them.
        assert entry["dt_s"] == 1 / 300 and entry["initialization"] == {"max_penetration_m": .02}
        # The summary accepts the declaration without a run.
        assert condition_metadata({}, entry)["evaluation_mode"] == mode
    with pytest.raises(ValueError, match="already declares"):
        declare(batch, method="ConTrack-H2R", case_id="demo", task="inputs/tasks/demo",
                spec="inputs/metric-specs/demo", run_prefix="contrack", backend="mjwarp", modes=["sim"])
    with pytest.raises(ValueError, match="Only dr"):
        declare(batch, method="other", case_id="demo", task="inputs/tasks/demo",
                spec="inputs/metric-specs/demo", run_prefix="other", backend="mjwarp", overrides=["mode=sim"])


def test_declared_physics_step_and_initialization_follow_the_evaluation_overrides(batch):
    arguments = dict(case_id="demo", task="inputs/tasks/demo", spec="inputs/metric-specs/demo", backend="mujoco",
                     modes=["sim"])
    nominal, = declare(batch, method="nominal", run_prefix="nominal", **arguments)
    changed, = declare(batch, method="changed", run_prefix="changed",
                       **{**arguments, "spec": "inputs/metric-specs/demo-600hz"},
                       overrides=["physics_hz=600", "initialization.max_penetration_m=0.01"])
    assert (changed["dt_s"], changed["initialization"]) == (1 / 600, {"max_penetration_m": .01})
    assert changed["dr_config_sha256"] == nominal["dr_config_sha256"]
    # The termination rule is part of the condition; the task's checked bodies are not.
    run = {"mode": "sim", "backend_implementation": "unisim", "dr_config_sha256": nominal["dr_config_sha256"],
           "dt_s": 1 / 300, "initialization": {"max_penetration_m": .02}, "disturbance": nominal["disturbance"],
           "termination": {"object_deviation_m": 1.0, "object_deviation_bodies": ["object"]}}
    assert condition_metadata(run, nominal)["termination"] == nominal["termination"] == {"object_deviation_m": 1.0}
    looser, = declare(batch, method="looser", run_prefix="looser", **arguments,
                      overrides=["termination.object_deviation_m=2.0"])
    with pytest.raises(ValueError, match="Run termination differs from declared condition"):
        condition_metadata(run, looser)
    # The metric spec must be the one for the declared physics step, as evaluate-server requires.
    with pytest.raises(ValueError, match="another physics step"):
        declare(batch, method="mismatch", run_prefix="mismatch", **arguments, overrides=["physics_hz=600"])
    with pytest.raises(ValueError, match="coincide with a physics tick"):  # 0.1 s is not a whole number of 1/45 s.
        declare(batch, method="uneven", run_prefix="uneven", **arguments, overrides=["physics_hz=45"])
    assert len(json.loads((batch / "evaluation_set.json").read_text())["entries"]) == 3


def test_evaluate_server_settings_must_match_the_declared_run(batch):
    from h2r_bench.evaluation.declaration import check_declared_run, declared_run
    from h2r_bench.evaluation.task import load_task

    declare(batch, method="mine", case_id="demo", task="inputs/tasks/demo", spec="inputs/metric-specs/demo",
            run_prefix="mine", backend="mujoco", modes=["sim"], seeds=[0, 1], training_seed=3, timing=True,
            overrides=["termination.object_deviation_m=2.0"])
    entry = declared_run(batch, "mine-sim")
    assert entry["method"] == "mine" and declared_run(batch, "other-sim") is None
    task = load_task(batch / "inputs/tasks/demo")[1]
    config = {"mode": "sim", "backend": "mujoco", "dr": resolve_dr(default_dr(), "sim", "mujoco"),
              "initialization": None, "disturbance": None, "termination": {"object_deviation_m": 2.0}}
    timing = declared_run(batch, "mine-sim-timing")
    assert timing["run"] == entry["timing_run"] == "rollouts/mine-sim-timing"
    check_declared_run(timing, task, config, training_seed=3, seeds=[0])
    with pytest.raises(ValueError, match="seeds"):
        check_declared_run(timing, task, config, training_seed=3, seeds=[1])
    check_declared_run(entry, task, config, training_seed=3, seeds=[0, 1])
    check_declared_run(entry, task, config, training_seed=3, seeds=[1, 0])  # Order does not matter, as in the summary.
    with pytest.raises(ValueError, match=r"mine-sim: training_seed is 4, declared 3; termination is"):
        check_declared_run(entry, task, {**config, "termination": None}, training_seed=4, seeds=[0, 1])
    with pytest.raises(ValueError, match=r"backend is 'mjwarp', declared 'mujoco'; seeds is \[0\]"):
        check_declared_run(entry, task, {**config, "backend": "mjwarp"}, training_seed=3, seeds=[0])


def test_build_records_are_declared_per_case(batch, tmp_path):
    from h2r_bench.evaluation.declaration import declare_suite

    def stage(**fields):
        return json.dumps({"format": "h2r-build-stage-v1", "stage": "train", "status": "succeeded", "wall_s": 9.,
                           "host": {}, **fields}) + "\n"

    arguments = dict(method="timed", case_id="demo", task="inputs/tasks/demo", spec="inputs/metric-specs/demo",
                     run_prefix="timed", backend="mujoco", modes=["sim"])
    pattern = tmp_path / "methods/{case_id}/build.jsonl"
    with pytest.raises(ValueError, match="Missing build record"):
        declare(batch, **arguments, build_record=pattern)
    own = tmp_path / "methods/demo/build.jsonl"
    own.parent.mkdir(parents=True)
    own.write_text("")
    with pytest.raises(ValueError, match="no stages"):
        declare(batch, **arguments, build_record=pattern)
    own.write_text(stage(status="failed"))
    # One record cannot stand for every case of a suite.
    with pytest.raises(ValueError, match="case_id"):
        declare_suite(batch, tmp_path / "suite", method="timed", backend="mujoco", build_record=own)
    shared = tmp_path / "group/build.jsonl"
    shared.parent.mkdir()
    shared.write_text(stage(cases=["other"]))
    with pytest.raises(ValueError, match="lists no stage for demo"):
        declare(batch, **arguments, shared_build_record=shared)
    shared.write_text(stage(cases=["other", "demo"]))
    # A shared record is not a case's own record.
    with pytest.raises(ValueError, match="shared stages"):
        declare(batch, **arguments, build_record=shared)
    entry, = declare(batch, **arguments, build_record=pattern, shared_build_record=shared)
    assert (entry["shared_build_record"], entry["build_record"]) == (os.path.relpath(shared, batch),
                                                                     os.path.relpath(own, batch))


def test_method_sim_is_declared_with_its_own_trajectories_and_no_bench_physics(batch):
    sim, own = declare(batch, method="spider", case_id="demo", task="inputs/tasks/demo",
                       spec=batch / "inputs/metric-specs/demo", run_prefix="spider", backend="mujoco",
                       modes=("sim", "method-sim"), method_sim_trajectories=1, timing=True)
    assert "timing_run" in sim and "timing_run" not in own
    assert (own["run"], own["group"], own["seeds"], own["simulator"]) == ("rollouts/spider-method-sim", "method-sim", [0], "method")
    condition = condition_metadata({}, own)
    assert (condition["evaluation_mode"], condition["backend_implementation"], condition["dr_config_sha256"],
            condition["disturbance"]) == ("method-sim", "method", None, {"enabled": False})
    # The scoring clock and the initial-pose rule are the evaluation's.
    assert own["dt_s"] == sim["dt_s"] and own["initialization"] == sim["initialization"]
    with pytest.raises(ValueError, match="no bench backend"):
        condition_metadata({}, {**own, "dr_config_sha256": "abc"})


def test_suite_times_serially_before_main_and_backfills_finished_cases(batch, monkeypatch):
    from threading import current_thread
    from types import SimpleNamespace
    from h2r_bench.evaluation import suite_run

    cases = [SimpleNamespace(case_id=c) for c in ("a", "b")]
    monkeypatch.setattr(suite_run, "suite_cases", lambda *_: cases)
    calls = []
    caller = current_thread()

    def run_case(case, run, socket, *, server_args, **kwargs):
        calls.append((run, next(arg for arg in server_args if arg.startswith("seeds=")), current_thread() == caller))
        path = batch / "rollouts" / run
        path.mkdir()
        write_json(path / "run.json", {"status": "finished"})
        return "done", True

    monkeypatch.setattr(suite_run, "_run_case", run_case)
    for case in cases:
        declare(batch, method="m", case_id=case.case_id, task="inputs/tasks/demo", spec="inputs/metric-specs/demo",
                run_prefix=f"m-{case.case_id}", backend="mujoco", modes=["sim"], seeds=[8, 0])
    options = dict(method="m", resume=True, timing=True, jobs=2, summarize=False)
    suite_run.evaluate_suite(batch, "suite", **options)
    assert calls[:2] == [("m-a-sim-timing", "seeds=[8]", True), ("m-b-sim-timing", "seeds=[8]", True)]
    assert sorted(calls[2:]) == [("m-a-sim", "seeds=[8,0]", False), ("m-b-sim", "seeds=[8,0]", False)]
    assert [e["timing_run"] for e in json.loads((batch / "evaluation_set.json").read_text())["entries"]] == [
        "rollouts/m-a-sim-timing", "rollouts/m-b-sim-timing"]
    calls.clear()
    (batch / "rollouts/m-b-sim-timing/run.json").unlink()
    suite_run.evaluate_suite(batch, "suite", **options)
    assert calls == [("m-b-sim-timing", "seeds=[8]", True)]
