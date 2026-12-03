import json
import os

import numpy as np
import pytest

import h2r_io.demo
import h2r_io.suite
import h2r_io.task
from h2r_bench.evaluation.conditions import method_sim_condition
from h2r_bench.evaluation.release import (add_to_release, derive_release, freeze_release, load_efficiency, load_release,
                                          progress, relative_path, status_lines, target_cells, targeted, task_difference)
from h2r_bench.evaluation.visualization.results_server import ResultsStore
import test_comparison

CONDITION, report_factory = test_comparison.CONDITION, test_comparison.report_factory  # A shared fixture.
OWN = method_sim_condition(CONDITION["dt_s"], CONDITION["initialization"], CONDITION["termination"])


def make_release(root, name="paper", methods=("method-a", "method-b"), conditions=(CONDITION,)):
    path = root / name
    path.mkdir(parents=True)
    spec = {"format": "h2r-release-v1", "name": name, "title": name.title(), "created_at": "2026-11-18T00:00:00-08:00",
            "derived_from": None, "suite": {"path": "suite", "suite_id": "suite", "name": "toy"},
            "robot_name": "fixture", "evaluation_simulator": "mujoco", "methods": list(methods),
            "training_seeds": [42], "evaluation_seeds": [0, 1], "overrides": [], "conditions": list(conditions),
            "cases": [{"case_id": c, "dataset": "fixture", "label": c, "task_id": c} for c in ("box", "cup")]}
    (path / "release.json").write_text(json.dumps(spec))
    (path / "selections.jsonl").touch()
    return path


def test_cells_fill_from_matching_reports_and_reject_other_conditions(report_factory, tmp_path):
    release = make_release(tmp_path / "results")
    a = report_factory("a")
    added, skipped, rejected = add_to_release(release, a.parent)
    assert len(added) == 1 and not rejected
    # The same selection again changes nothing; another method fills its own column.
    assert add_to_release(release, a)[1] == ["g (final) · box: already selected"]
    b = report_factory("b", method="method-b", cases={"box": [(0, True, 90.), (1, True, 80.)],
                                                      "cup": [(0, False, 10.), (1, True, 60.)]}, run_prefix="b")
    assert len(add_to_release(release, b)[0]) == 2
    _, spec, current = load_release(release)
    assert [(p["method"], p["filled"]) for p in progress(spec, current)] == [("method-a", 1), ("method-b", 2)]
    record = current[("sim", "box", "method-b", 42)]
    assert record["report"] == "../../b/reports/scored/summary.json" and record["action"] == "add"

    other = report_factory("c", method="method-c", run_prefix="c")
    assert "method method-c is not in the release" in add_to_release(release, other)[1][0]
    stored = json.loads(a.read_text())
    stored["groups"][0]["disturbance"] = {"enabled": True, "hold_s": .1, "linear_acceleration_std_m_s2": .1,
                                          "angular_acceleration_std_rad_s2": .3}
    a.write_text(json.dumps(stored))
    assert add_to_release(release, a)[2] == ["g (final): differs from the release in disturbance"]


@pytest.mark.parametrize("change, match", [
    (lambda d: d["inputs"][0].update(task_id="other"), "task_id differs"),
    (lambda d: d["episodes"].pop(), "evaluation seeds differ"),
])
def test_tasks_and_evaluation_seeds_must_match(report_factory, tmp_path, change, match):
    release = make_release(tmp_path / "results")
    path = report_factory("a")
    data = json.loads(path.read_text())
    change(data)
    path.write_text(json.dumps(data))
    added, _, rejected = add_to_release(release, path)
    assert not added and match in rejected[0]


def test_replacement_needs_a_reason_and_frozen_releases_refuse_changes(report_factory, tmp_path):
    release = make_release(tmp_path / "results")
    add_to_release(release, report_factory("a"))
    newer = report_factory("b", cases={"box": [(0, False, 10.), (1, False, 10.)]}, run_prefix="b")
    assert "already filled" in add_to_release(release, newer)[1][0]
    with pytest.raises(ValueError, match="--reason"):
        add_to_release(release, newer, replace=True)
    add_to_release(release, newer, replace=True, reason="re-run after a fix")
    _, _, current = load_release(release)
    record = current[("sim", "box", "method-a", 42)]
    assert record["action"] == "replace" and record["reason"] == "re-run after a fix"
    assert record["previous"]["report"] == "../../a/reports/scored/summary.json"
    assert len((release / "selections.jsonl").read_text().splitlines()) == 2  # Append-only history.

    with pytest.raises(ValueError, match="target cells are empty"):
        freeze_release(release)
    frozen = freeze_release(release, allow_incomplete=True)
    report = json.loads((frozen / "summary.json").read_text())
    assert report["groups"][0]["n_success"] == 0  # The replacement, not the first selection.
    assert len(report["comparison"]["release"]["missing_cells"]) == 3
    with pytest.raises(ValueError, match="frozen"):
        add_to_release(release, report_factory("c", run_prefix="c"))
    draft = derive_release(release, "paper-v2")
    _, spec, current = load_release(draft)
    assert spec["derived_from"] == "paper" and list(current) == [("sim", "box", "method-a", 42)]


def test_release_compares_variants_of_the_same_method(report_factory, tmp_path):
    columns = ["method-a · weight 0", "method-a · weight 1"]
    release = make_release(tmp_path / "results", methods=columns)
    for i in range(2):
        path = report_factory(f"batch-{i}", run_prefix=f"weight-{i}")
        data = json.loads(path.read_text())
        for row in (*data["groups"], *data["inputs"], *data["evaluation_set"]["entries"]):
            row["variant"] = f"weight {i}"
        path.write_text(json.dumps(data))
        added, _, rejected = add_to_release(release, path)
        assert len(added) == 1 and not rejected
    _, _, current = load_release(release)
    assert {key[2] for key in current} == set(columns)
    report = json.loads((freeze_release(release, allow_incomplete=True) / "summary.json").read_text())
    assert len(report["groups"]) == 2
    assert {group["method"] for group in report["groups"]} == {"method-a"}


def as_method_sim(path, artifact=None):
    """Rewrite a factory report as the method's own-simulator rollout of the same cases."""
    data = json.loads(path.read_text())
    for record in (*data["groups"], *data["inputs"]):
        record.update(OWN, evaluation_simulator="method")
    for source in data["inputs"]:
        source["checkpoint"]["sha256"] = artifact or source["checkpoint"]["sha256"]
    path.write_text(json.dumps(data))
    return path


def test_both_modes_of_a_retrained_artifact_replace_together(report_factory, tmp_path):
    release = make_release(tmp_path / "results", methods=("method-a",), conditions=(CONDITION, OWN))
    add_to_release(release, report_factory("a"))
    add_to_release(release, as_method_sim(report_factory("own-a", run_prefix="own-a")))
    # One mode alone of a retrained artifact would leave the case's two cells on different artifacts.
    alone = report_factory("b", run_prefix="b")
    data = json.loads(alone.read_text())
    data["inputs"][0]["checkpoint"]["sha256"] = "retrained"
    alone.write_text(json.dumps(data))
    assert "different artifacts" in add_to_release(release, alone, replace=True, reason="retrained")[2][0]
    # Both modes from one report replace together.
    own = json.loads(as_method_sim(report_factory("own-b", run_prefix="own-b"), "retrained").read_text())
    offset = len(data["episodes"])
    for source in own["inputs"]:
        source.update(id="own-" + source["id"], group_id="own")
    for row in own["episodes"]:
        row.update(id=row["id"] + offset, input_id="own-" + row["input_id"])
    for group in own["groups"]:
        group["id"] = "own"
        for sequence in group["sequences"]:
            sequence["input_ids"] = ["own-" + i for i in sequence["input_ids"]]
    for key in ("groups", "inputs", "episodes"):
        data[key] += own[key]
    alone.write_text(json.dumps(data))
    added, _, rejected = add_to_release(release, alone, replace=True, reason="retrained")
    assert len(added) == 2 and not rejected
    _, _, current = load_release(release)
    assert {c["checkpoint"]["sha256"] for c in current.values()} == {"retrained"}


def test_method_sim_column_holds_own_simulator_rollouts_of_the_evaluated_artifact(report_factory, tmp_path):
    release = make_release(tmp_path / "results", conditions=(CONDITION, OWN))
    add_to_release(release, report_factory("a"))
    # As many trajectories as evaluation seeds, or one for a deterministic simulator; nothing else.
    added, _, rejected = add_to_release(release, as_method_sim(report_factory("own-a", run_prefix="own-a")))
    assert len(added) == 1 and not rejected
    single = as_method_sim(report_factory("own-b", method="method-b", cases={"cup": [(0, True, 90.)]}, run_prefix="own-b"))
    assert len(add_to_release(release, single)[0]) == 1
    three = as_method_sim(report_factory("own-c", method="method-b", run_prefix="own-c",
                                         cases={"box": [(0, True, 90.), (1, True, 90.), (2, True, 90.)]}))
    assert "1 or 2 trajectories" in add_to_release(release, three)[2][0]
    # The physical result of method-b must then be of the artifact its method-sim cell shows.
    other = report_factory("b", method="method-b", cases={"cup": [(0, True, 90.), (1, True, 80.)]}, run_prefix="b")
    data = json.loads(other.read_text())
    data["inputs"][0]["checkpoint"]["sha256"] = "retrained"
    other.write_text(json.dumps(data))
    assert "different artifacts" in add_to_release(release, other)[2][0]
    _, spec, current = load_release(release)
    assert sorted(key[0] for key in current) == ["method-sim", "method-sim", "sim"]
    assert [(p["evaluation_mode"], p["method"], p["filled"]) for p in progress(spec, current)] == [
        ("sim", "method-a", 1), ("sim", "method-b", 0), ("method-sim", "method-a", 1), ("method-sim", "method-b", 1)]
    # The dashboard shows the release's method-sim condition as its own column.
    index = ResultsStore(tmp_path, releases=tmp_path / "results").index({})
    conditions = {c["evaluation_mode"]: c["id"] for c in index["release"]["conditions"]}
    assert set(conditions) == {"sim", "method-sim"} and not index["release"]["issues"]
    assert sorted(r["condition"] == conditions["method-sim"] for r in index["results"]) == [False, True, True]


def test_scoring_code_is_fixed_by_the_first_selection(report_factory, tmp_path):
    release = make_release(tmp_path / "results")
    add_to_release(release, report_factory("a"))
    path = report_factory("b", method="method-b", run_prefix="b")
    data = json.loads(path.read_text())
    data["code_hashes"]["scoring.py"] = "changed"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="different code"):
        add_to_release(release, path)


def test_relative_path_prefers_the_release_side_of_another_mount(tmp_path):
    data = tmp_path / "data"
    (data / "evaluation/batch").mkdir(parents=True)
    (data / "results/paper").mkdir(parents=True)
    (tmp_path / "outputs").symlink_to(data)
    assert relative_path(tmp_path / "outputs/evaluation/batch", data / "results/paper") == "../../evaluation/batch"


def test_store_shows_release_cells_under_method_columns_and_pools_them(report_factory, tmp_path):
    release = make_release(tmp_path / "results")
    a = report_factory("a", cases={"box": [(0, True, 100.), (1, False, 20.)], "cup": [(0, True, 90.), (1, True, 80.)]})
    add_to_release(release, a)
    store = ResultsStore(tmp_path, releases=tmp_path / "results")
    index = store.index({})
    assert index["release"]["name"] == "paper" and index["releases"][0]["n_filled"] == 2
    assert len(index["release"]["cases"]) == 2 and not index["release"]["issues"]
    assert {r["column"] for r in index["results"]} == {"method-a"} and index["results"][0]["release"]["action"] == "add"
    assert len(store.index({"release": "all"})["results"]) == 2 and store.index({"release": "all"})["release"] is None
    ids = [r["id"] for r in index["results"]]
    pooled = store.aggregate({"sets": {"all": ids}, "release": "paper"})["all"]
    assert pooled["n_cases"] == 2 and pooled["n_success"] == 3
    other = report_factory("b", run_prefix="b")
    outside = store.index({"release": "all"})
    stray = next(r["id"] for r in outside["results"] if r["batch_id"] == "b")
    assert "not selected" in store.aggregate({"sets": {"x": [stray]}, "release": "paper"})["x"]["error"]
    # A changed source report is listed instead of shown.
    a.write_text(a.read_text().replace('"label": "box"', '"label": "box2"'))
    index = store.index({"release": "paper"})
    assert len(index["results"]) == 0 and "changed" in index["release"]["issues"][0]
    assert other.exists()


@pytest.mark.parametrize("unit, expected", [("iterations", 250), ("environment_steps", None)])
def test_release_iteration_efficiency_uses_checkpoint_progress(report_factory, tmp_path, unit, expected):
    release = make_release(tmp_path / "results")
    spec = release / "release.json"
    spec.write_text(json.dumps({**json.loads(spec.read_text()), "efficiency_metric": "training_iterations"}))
    path = report_factory("source", cases={"box": [(0, False, 20.), (1, False, 30.)],
                                         "cup": [(0, True, 90.), (1, True, 80.)]})
    data = json.loads(path.read_text())
    data["inputs"][1]["checkpoint"]["progress"] = {"unit": unit, "value": 400}
    path.write_text(json.dumps(data))
    assert len(add_to_release(release, path)[0]) == 2
    store = ResultsStore(tmp_path, releases=release.parent)
    index = store.index({"release": "paper"})
    assert list(index["metric_groups"]["Efficiency"]) == ["training_iterations"]
    values = {r["case_id"]: r["metrics"]["training_iterations"]["mean"] for r in index["results"]}
    assert values == {"box": 100, "cup": 400 if unit == "iterations" else None}
    ids = [r["id"] for r in index["results"]]
    metric = store.aggregate({"sets": {"both": ids}, "release": "paper"})["both"]["metrics"]["training_iterations"]
    assert metric["mean"] == expected and metric["n_sequences"] == 2
    assert list(store.index({"release": "all"})["metric_groups"]["Efficiency"]) == ["synthesis_time_ratio"]


def test_efficiency_checkpoints_are_selected_apart_from_the_results(report_factory, tmp_path):
    release = make_release(tmp_path / "results")
    cases = {"box": [(0, True, 95.), (1, True, 90.)], "cup": [(0, True, 90.), (1, False, 80.)]}
    best = report_factory("best", cases=cases)
    with pytest.raises(ValueError, match="training_iterations"):
        add_to_release(release, best, efficiency=True)
    spec = release / "release.json"
    spec.write_text(json.dumps({**json.loads(spec.read_text()), "efficiency_metric": "training_iterations"}))
    assert len(add_to_release(release, best)[0]) == 2 and load_efficiency(release) is None
    early = report_factory("early", cases={"box": [(0, True, 60.), (1, True, 70.)], "cup": [(0, True, 50.), (1, True, 40.)]},
                           run_prefix="early")
    data = json.loads(early.read_text())
    data["inputs"][0]["checkpoint"]["progress"] = {"unit": "iterations", "value": 30}
    data["inputs"][1]["checkpoint"]["progress"] = {"unit": "environment_steps", "value": 40}
    early.write_text(json.dumps(data))
    added, _, rejected = add_to_release(release, early, efficiency=True)
    assert added == ["g (final) · box: add"] and rejected == ["g (final) · cup: the checkpoint records no training iterations"]
    # The cells keep their results; the efficiency log is separate and follows a derived draft.
    assert {r["report"] for r in load_release(release)[2].values()} == {"../../best/reports/scored/summary.json"}
    assert load_efficiency(release)[("sim", "box", "method-a", 42)]["report"] == "../../early/reports/scored/summary.json"
    assert "  efficiency checkpoints: 1/4 cells" in status_lines(release)
    assert load_efficiency(derive_release(release, "next")) == {
        key: {**record, "copied_from": "paper"} for key, record in load_efficiency(release).items()}

    store = ResultsStore(tmp_path, releases=release.parent)
    index = store.index({"release": "paper"})
    assert index["release"]["efficiency_checkpoints"] and not index["release"]["issues"]
    rows = {r["case_id"]: r for r in index["results"]}
    # Efficiency counts the efficiency checkpoint, the other metrics the cell's result; no checkpoint, no efficiency.
    assert rows["box"]["metrics"]["training_iterations"]["mean"] == 30 and rows["box"]["checkpoint"]["progress"]["value"] == 100
    assert rows["box"]["metrics"]["add_auc_10_all_pct"]["mean"] == 92.5 and rows["box"]["release"]["efficiency"]["n_success"] == 2
    assert rows["cup"]["metrics"]["training_iterations"]["status"] == "unrecorded" and rows["cup"]["release"]["efficiency"] is None
    pooled = store.aggregate({"sets": {"box": [rows["box"]["id"]], "both": [r["id"] for r in rows.values()]}, "release": "paper"})
    assert pooled["box"]["metrics"]["training_iterations"]["mean"] == 30
    assert pooled["both"]["metrics"]["training_iterations"]["n_recorded"] == 1
    # A changed efficiency report is listed and no longer counted.
    early.write_text(early.read_text() + "\n")
    index = store.index({"release": "paper"})
    assert "efficiency checkpoint" in index["release"]["issues"][0]
    assert {r["metrics"]["training_iterations"]["status"] for r in index["results"]} == {"unrecorded"}


def test_legacy_build_provenance_alone_does_not_separate_tasks(report_factory, synthetic_task, tmp_path):
    def task(path, **scene):
        """A standalone task whose demo scene.json carries `scene` beside its content."""
        synthetic_task(path, scene="<mujoco/>", part_order=["part"], timestep_s=1 / 300, sides=["left"],
                       objects={"cube": {"root": {"part": "part", "body": "object_part", "joint": "object_part_free",
                                                  "motion": "free"}, "parts": {"part": "object_part"}, "joints": {}}},
                       arrays=dict(time_s=np.arange(3) / 30, part_pos_m=np.zeros((3, 1, 3)),
                                   part_quat_wxyz=np.tile([1., 0, 0, 0], (3, 1, 1))),
                       semantics={"joint_names": [], "joint_units": [], "body_names": [], "hands": {"left": {}}})
        data = json.loads((path / "demo/scene.json").read_text())
        (path / "demo/scene.json").write_text(json.dumps({**data, **scene}))
        h2r_io.demo.seal_demo(path / "demo", input_key="synthetic")
        return path, h2r_io.task.seal_task(path, "demo", "robot")["task_id"]

    # Older demo packages recorded how they were built inside scene.json.
    build = {"implementation": {"pipeline.py": "a" * 64}, "versions": {"numpy": "1"},
             "history": {"config_files": [{"file": "config.yaml", "sha256": "a" * 64}]}}
    current, current_id = task(tmp_path / "suite/tasks/clip", recipe={"history": {}})
    legacy, legacy_id = task(tmp_path / "old/clip", recipe=build)
    other, _ = task(tmp_path / "old/other", recipe=build, settings={"timestep_s": 1 / 300, "friction": .5})
    assert legacy_id != current_id
    assert task_difference(legacy, current) is None
    assert task_difference(other, current) == "demo scene.json"

    h2r_io.suite.seal_suite(tmp_path / "suite", "toy", ["tasks/clip"], provenance={})
    release = make_release(tmp_path / "results")
    spec = json.loads((release / "release.json").read_text())
    spec["suite"]["path"] = "../../suite"
    case = "synthetic/clip/test_hand"
    spec["cases"] = [{"case_id": case, "dataset": "fixture", "label": "clip", "task_id": current_id}]
    (release / "release.json").write_text(json.dumps(spec))
    report = report_factory("a", cases={case: [(0, True, 100.), (1, False, 20.)]})
    data = json.loads(report.read_text())
    for task, label in ((other, "rejected"), (legacy, "accepted")):
        data["inputs"][0].update(task_id="legacy", task=os.path.relpath(task, report.parent))
        report.write_text(json.dumps(data))
        added, _, rejected = add_to_release(release, report)
        if label == "rejected":
            assert not added and "task differs from the suite in demo scene.json" in rejected[0]
    assert added and "legacy build provenance" in added[0]
    record = load_release(release)[2][("sim", case, "method-a", 42)]
    assert record["task_equivalence"]["task_id"] == "legacy"
    # The release view compares rows by the suite task and keeps the evaluated one as provenance.
    shown, = ResultsStore(tmp_path, releases=tmp_path / "results").index({})["results"]
    assert shown["task_ids"] == [current_id] and shown["task_equivalence"]["task_id"] == "legacy"
    assert ResultsStore(tmp_path).index({"release": "all"})["results"][0]["task_ids"] == ["legacy"]


def test_a_mode_may_target_only_some_methods(report_factory, tmp_path):
    """sim-dr for the method under study only: other methods have no cells there, and earlier ones are hidden."""
    release = make_release(tmp_path / "results", conditions=({**CONDITION, "methods": ["method-a"]},))
    b = report_factory("b", method="method-b", run_prefix="b")
    added, skipped, rejected = add_to_release(release, b)
    assert not added and not rejected and "has no sim cells for method method-b" in skipped[0]
    a = report_factory("a")
    assert len(add_to_release(release, a)[0]) == 1
    path, spec, current = load_release(release)
    assert [(p["method"], p["target"]) for p in progress(spec, current)] == [("method-a", 2)]
    # A selection made before the mode was restricted no longer counts or shows.
    spec["conditions"][0]["methods"] = ["method-b"]
    assert targeted(spec, current) == {} and {key[2] for key in target_cells(spec)} == {"method-b"}
