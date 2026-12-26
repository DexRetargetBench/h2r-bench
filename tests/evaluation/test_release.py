import json
import sys

import pytest

from h2r_bench import cli
from h2r_bench.evaluation import release as releases
from h2r_bench.evaluation.conditions import method_sim_condition
from h2r_bench.evaluation.release import (add_to_release, derive_release, freeze_release, load_release, progress,
                                          relative_path, status_lines, target_cells, targeted)
from h2r_bench.evaluation.visualization.results_server import ResultsStore
from h2r_bench.evaluation.reporting import read_report
import test_comparison

CONDITION, report_factory = test_comparison.CONDITION, test_comparison.report_factory  # A shared fixture.
RELEASED = {"v9": {"suite_id": "suite", "cases": {"box": "box", "cup": "cup"}}}
OWN = method_sim_condition(CONDITION["dt_s"], CONDITION["initialization"], CONDITION["termination"])


def make_release(root, name="paper", methods=("method-a", "method-b"), conditions=(CONDITION,), training_seeds=(42,),
                 splits=None):
    path = root / name
    path.mkdir(parents=True)
    spec = {"format": "h2r-release-v1", "name": name, "title": name.title(), "created_at": "2026-11-18T00:00:00+00:00",
            "derived_from": None, "suite": {"path": "suite", "suite_id": "suite", "name": "toy"},
            "robot_name": "fixture", "evaluation_simulator": "mujoco", "methods": list(methods),
            "training_seeds": list(training_seeds), "evaluation_seeds": [0, 1], "overrides": [],
            "conditions": list(conditions),
            "cases": [{"case_id": c, "dataset": "fixture", "label": c, "task_id": c,
                       **({"split": splits[c]} if splits else {})} for c in ("box", "cup")]}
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
    report = read_report(frozen / "summary.json")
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
    report = read_report(freeze_release(release, allow_incomplete=True) / "summary.json")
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


def test_methods_without_training_fill_a_release_end_to_end(report_factory, tmp_path):
    """`training_seed: null` (no training) is a release training seed of its own, shown as none."""
    release = make_release(tmp_path / "results", training_seeds=(None,))
    trained = report_factory("trained", run_prefix="trained")
    assert "training seed 42 is not in the release" in add_to_release(release, trained)[1][0]
    untrained = report_factory("untrained", training_seed=None, run_prefix="untrained")
    added, _, rejected = add_to_release(release, untrained)
    assert len(added) == 1 and not rejected
    assert ("sim", "box", "method-a", None) in load_release(release)[2]
    assert "training seeds none" in status_lines(release)[1]
    store = ResultsStore(tmp_path, releases=release.parent)
    index = store.index({"release": "paper"})
    shown, = index["results"]
    assert shown["training_seed"] is None and not index["release"]["issues"]
    assert store.aggregate({"sets": {"all": [shown["id"]]}, "release": "paper"})["all"]["n_success"] == 1
    frozen = read_report(freeze_release(release, allow_incomplete=True) / "summary.json")
    assert frozen["groups"][0]["training_seed"] is None
    assert "training seed none" in (release / "frozen/results.md").read_text()


def test_create_release_cli_parses_untrained_seeds_and_from_refuses_grid_options(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(releases, "create_release", lambda root, name, **options: calls.append((root, options)))
    monkeypatch.setattr(sys, "argv", ["h2r-bench", "create-release", "--name", "x", "--suite", "s", "--method", "m",
                                      "--training-seeds", "none", "7"])
    cli.main()
    (root, options), = calls
    assert options["training_seeds"] == [None, 7] and "seeds" not in options and str(root) == "runs/results"
    for extra in (["--seeds", "0"], ["--root", "elsewhere"], ["--backend", "mjwarp"], ["--modes", "sim"],
                  ["--training-seeds", "1"], ["--suite", "s"]):
        monkeypatch.setattr(sys, "argv", ["h2r-bench", "create-release", "--name", "x", "--from", "y", *extra])
        with pytest.raises(SystemExit):
            cli.main()
        assert "takes only --name, --title and added --method" in capsys.readouterr().err
    derived = []
    monkeypatch.setattr(releases, "derive_release", lambda source, name, **options: derived.append(options))
    monkeypatch.setattr(sys, "argv", ["h2r-bench", "create-release", "--name", "x", "--from", "y", "--method", "n"])
    cli.main()
    assert derived == [{"title": None, "methods": ["n"]}]


def test_dashboard_shows_all_reports_while_the_newest_release_is_empty(report_factory, tmp_path):
    filled = make_release(tmp_path / "results", name="filled")
    add_to_release(filled, report_factory("a"))
    store = ResultsStore(tmp_path, releases=filled.parent)
    assert store.index({})["release"]["name"] == "filled"
    empty = make_release(tmp_path / "results", name="empty")
    spec = json.loads((empty / "release.json").read_text())
    (empty / "release.json").write_text(json.dumps({**spec, "created_at": "2026-12-01T00:00:00+00:00"}))
    assert store.index({})["release"]["name"] == "filled"
    (filled / "selections.jsonl").write_text("")
    index = store.index({})
    assert index["release"] is None and len(index["results"]) == 1
    assert store.index({"release": "empty"})["release"]["name"] == "empty"


def test_leaderboard_exports_only_complete_frozen_releases_of_released_suites(report_factory, tmp_path, monkeypatch):
    from h2r_bench.evaluation.leaderboard import export_leaderboard

    cases = {"box": [(0, True, 90.), (1, False, 20.)], "cup": [(0, True, 60.), (1, True, 80.)]}
    incomplete = make_release(tmp_path / "results", name="incomplete")
    add_to_release(incomplete, report_factory("a", cases=cases))
    with pytest.raises(ValueError, match="not frozen"):
        export_leaderboard(incomplete)
    freeze_release(incomplete, allow_incomplete=True)
    with pytest.raises(ValueError, match="2 empty cells"):
        export_leaderboard(incomplete)
    monkeypatch.setattr("h2r_bench.suite.released_versions", lambda: RELEASED)
    complete, = export_leaderboard(incomplete, allow_incomplete=True)["groups"][0]["entries"]
    assert (complete["method"], complete["n_cases"], complete["ranked"]) == ("method-a", 2, True)
    half = make_release(tmp_path / "results", name="half", methods=("method-a",))
    add_to_release(half, report_factory("h", cases={"box": cases["box"]}, run_prefix="h"))
    freeze_release(half, allow_incomplete=True)
    data = export_leaderboard(half, allow_incomplete=True)
    partial, = data["groups"][0]["entries"]
    assert (data["n_cases"], partial["n_cases"], partial["ranked"]) == (2, 1, False)

    release = make_release(tmp_path / "results", methods=("method-a",))
    add_to_release(release, report_factory("b", cases=cases, run_prefix="b"))
    freeze_release(release)
    monkeypatch.setattr("h2r_bench.suite.released_versions", lambda: {})
    with pytest.raises(ValueError, match="not a released suite version"):
        export_leaderboard(release)
    monkeypatch.setattr("h2r_bench.suite.released_versions", lambda: RELEASED)
    data = export_leaderboard(release)
    group, = data["groups"]
    entry, = group["entries"]
    assert data["suite"]["version"] == "v9" and group["condition"] == "sim" and entry["n_cases"] == 2 and entry["ranked"]
    assert data["format"] == "h2r-leaderboard-v2" and group["split"] is None and group["n_cases"] == 2
    # Pooled seed first: seed 0 succeeds on both cases, seed 1 on one of two.
    assert entry["results"]["all"]["success_rate_pct"]["mean"] == pytest.approx(75)
    assert entry["results"]["all"] == entry["results"]["fixture"]
    assert entry["results"]["all"]["synthesis_time_ratio"] == {"mean": None, "sd": None, "note": "No build record"}
    assert entry["online"]["n_timed"] == 0
    assert entry["results"]["all"]["online_control_time_ratio"]["mean"] is None
    assert entry["build"] == {"reported_by": "authors", "gpus": [], "n_cases": 2, "n_recorded": 0,
                              "n_checkpoint_verified": 0}


def test_leaderboard_build_provenance_counts_records_and_checkpoint_matches():
    from h2r_bench.evaluation.leaderboard import build_provenance

    def build(verification, *gpus):
        return {"build": {"verification": verification, "visible_gpus": list(gpus)}}
    resources = [build("checkpoint_sha256", "NVIDIA L40S"), build("unverified", "NVIDIA A800", "NVIDIA L40S"),
                 {"build": None}]
    assert build_provenance(resources) == {"reported_by": "authors", "gpus": ["NVIDIA A800", "NVIDIA L40S"],
                                           "n_cases": 3, "n_recorded": 2, "n_checkpoint_verified": 1}


def test_leaderboard_reports_the_train_and_test_cases_of_a_split_suite_as_separate_groups(
        report_factory, tmp_path, monkeypatch):
    from h2r_bench.evaluation.leaderboard import export_leaderboard

    monkeypatch.setattr("h2r_bench.suite.released_versions", lambda: RELEASED)
    release = make_release(tmp_path / "results", methods=("method-a",), splits={"box": "train", "cup": "test"})
    add_to_release(release, report_factory("a", cases={"box": [(0, True, 90.), (1, True, 80.)],
                                                       "cup": [(0, False, 10.), (1, True, 60.)]}))
    freeze_release(release)
    groups = export_leaderboard(release)["groups"]
    assert [(g["condition"], g["split"], g["n_cases"]) for g in groups] == [("sim", "train", 1), ("sim", "test", 1)]
    train, test = (g["entries"][0] for g in groups)
    assert train["n_cases"] == test["n_cases"] == 1 and train["ranked"] and test["ranked"]
    assert train["results"]["all"]["success_rate_pct"]["mean"] == pytest.approx(100)
    assert test["results"]["all"]["success_rate_pct"]["mean"] == pytest.approx(50)


def test_online_provenance_keeps_gpu_counts_and_missing_coverage():
    from h2r_bench.evaluation.leaderboard import online_provenance

    timed = {"online_control_time": {"host": {"cpu": "cpu", "cpu_count": 16, "gpus": ["A100", "A100"]}}}
    assert online_provenance([timed, timed, {}]) == {
        "cpu": "cpu", "cpu_count": 16, "gpus": ["2 × A100"], "n_cases": 3, "n_timed": 2}
