"""Suite generation on the synthetic ARCTIC sequence; ordering over many cases is checked on real data."""

from datetime import datetime, timedelta
import json
from pathlib import Path
import sys

from omegaconf import OmegaConf
import pytest

import h2r_io
from h2r_io.files import read_json, write_json
from h2r_bench.config import suite_version_sha256


@pytest.fixture
def suite_config(demo_config, tmp_path, monkeypatch):
    pytest.importorskip("mujoco")
    from h2r_bench.preprocess import config

    def profile_config(version, dataset, profile, overrides):
        assert (dataset, profile) == ("arctic", demo_config["profile"])
        return OmegaConf.merge(OmegaConf.create({**demo_config, "suite_version": version}),
                               OmegaConf.from_dotlist(list(overrides)))

    monkeypatch.setattr(config, "profile_config", profile_config)
    return {"suite_version": demo_config["suite_version"], "suite": {"name": "toy", "robots": ["vw_free_sharpa_wave"], "datasets": {"arctic": [demo_config["profile"]]}},
            "output_root": str(tmp_path / "suites"), "work_root": str(tmp_path / "work"), "overrides": [], "workers": 1}


def test_suite_shares_packages_is_reproducible_and_declares_each_case(suite_config, tmp_path, monkeypatch):
    from h2r_bench import suite as suite_module
    from h2r_bench.evaluation.declaration import declare_suite
    from h2r_bench.evaluation.layout import create_batch
    from h2r_bench.suite import prepare_suite

    suite_config["workers"] = None  # The default: the CPU count, at most 8, here one sequence in this process.
    path = prepare_suite(suite_config)
    suite = h2r_io.load_suite(path)
    # Named by the UTC minute it was first generated, which the provenance records in full.
    created = datetime.fromisoformat(suite.provenance["created_at"])
    assert created.utcoffset() == timedelta(0)
    assert path.name == f"{created:%y%m%d-%H%M}-toy"
    assert suite.provenance["suite"] == suite_config["suite"]
    assert suite.provenance["suite_version"] == suite_config["suite_version"]
    assert suite.provenance["suite_version_sha256"] == suite_version_sha256(suite_config["suite_version"])
    case, = suite.cases
    assert case.case_id == "arctic/s01-box_use_01/vw_free_sharpa_wave" and case.hand_sides == ("left", "right")
    # The task references the suite's shared packages instead of holding copies.
    task = case.load()
    assert task.demo.path == path / "demos/arctic/s01-box_use_01"
    assert task.robot.path == path / "robots/vw_free_sharpa_wave-left-right"
    assert sorted(p.name for p in case.task.iterdir()) == ["compiled.json", "scene.xml", "task.json"]
    # The same configuration and data give the same suite, found again in its first directory.
    assert prepare_suite(suite_config) == path
    assert [p.name for p in (tmp_path / "suites").iterdir()] == [path.name]
    # Generated again from other sources (e.g. once committed), the suite records them; created_at names the directory.
    generated = suite_module._provenance
    monkeypatch.setattr(suite_module, "_provenance", lambda *arguments: {
        **generated(*arguments), "bench_commit": "0" * 40, "bench_dirty": False})
    assert prepare_suite(suite_config) == path
    again = h2r_io.load_suite(path)
    assert (again.provenance["bench_commit"], again.provenance["bench_dirty"]) == ("0" * 40, False)
    assert again.provenance["created_at"] == suite.provenance["created_at"] and again.suite_id == suite.suite_id
    assert sorted(p.name for p in path.iterdir()) == ["demos", "robots", "suite.json", "tasks"]
    # Each method is declared on every case in the default modes; a second method reuses the task and metric spec.
    batch = create_batch("suite", tmp_path / "evaluation")
    entries = declare_suite(batch, path, method="method-a", backend="mujoco")
    assert [(e["case_id"], e["evaluation_mode"]) for e in entries] == [
        (case.case_id, "method-sim"), (case.case_id, "sim")]
    more = declare_suite(batch, path, method="method-b", backend="mujoco")
    assert {(e["task"], e["spec"]) for e in more} == {(e["task"], e["spec"]) for e in entries}


@pytest.mark.parametrize("change", [
    lambda c: c["suite"].update(robots=[]), lambda c: c["suite"].update(extra=1),
    lambda c: c.update(workers=0), lambda c: c.update(workers=True), lambda c: c.update(workers=2.0),
])
def test_invalid_suite_configuration_is_rejected(suite_config, change):
    from h2r_bench.suite import prepare_suite

    change(suite_config)
    with pytest.raises(ValueError):
        prepare_suite(suite_config)


def test_freezing_records_the_release_and_versions_with_the_same_content_share_tasks(
        suite_config, tmp_path, monkeypatch):
    import shutil

    from h2r_bench import config, suite as suite_module

    # Two versions with the same content, outside the repository; the meshes stay shared.
    version = suite_config["suite_version"]
    root = tmp_path / "versions"
    root.mkdir()
    (root / "_meshes").symlink_to(config.suites_directory() / "_meshes")
    for name in (version, "v9.9"):  # A new version starts as a copy without the release record.
        shutil.copytree(config.suite_version_directory(version), root / name)
        (root / name / "release.json").unlink(missing_ok=True)
    default = root / "v9.9/suite/default.yaml"
    default.write_text(default.read_text().replace(f"name: h2r_suite_{version}", "name: h2r_suite_v9.9"))
    monkeypatch.setattr(config, "suites_directory", lambda: root)
    generated = suite_module._provenance
    monkeypatch.setattr(suite_module, "_provenance", lambda *arguments: {
        **generated(*arguments), "bench_commit": "0" * 40, "bench_dirty": False})

    def generate(name):  # Separate work roots: each version builds its own packages instead of reusing the cache.
        suite_config.update(suite_version=name, output_root=str(tmp_path / "suites" / name),
                            work_root=str(tmp_path / "work" / name))
        suite_config["suite"]["name"] = f"h2r_suite_{name}"
        return suite_module.prepare_suite(suite_config)

    first = generate(version)
    with pytest.raises(ValueError, match="not the formal suite"):
        suite_module.freeze_suite_version("v9.9", first)
    path, report = suite_module.freeze_suite_version(version, first)
    release = read_json(path)
    suite = h2r_io.load_suite(first)
    case, = suite.cases
    assert path == root / version / "release.json" and report == {}
    assert release["suite_id"] == suite.suite_id and release["cases"] == {case.case_id: case.task_id}
    assert release["robots"] == {"vw_free_sharpa_wave-left-right": case.load().robot.robot_id}
    assert release["suite_version_sha256"] == config.suite_version_sha256(version)
    with pytest.raises(FileExistsError):
        suite_module.freeze_suite_version(version, first)
    # A locally built suite is checked against the release record case by case.
    check = suite_module.check_suite(first)
    assert check["matching"] == [case.case_id] and check["identical"] and not check["different"] + check["unknown"]
    assert check["same_code"] and check["same_libraries"] and check["bit_identical"] == [case.case_id]
    # Ids name recipes: a build with other code or other files has the same ids and is told apart beside them.
    write_json(path, dict(release, code_sha256="0" * 64, content={case.case_id: "0" * 64}))
    check = suite_module.check_suite(first)
    assert check["identical"] and check["same_code"] is False and check["same_libraries"] and check["bit_identical"] == []
    write_json(path, {key: value for key, value in release.items() if key not in ("code_sha256", "libraries", "content")})
    check = suite_module.check_suite(first)  # A record of an earlier release holds none of the three.
    assert check["identical"] and check["same_code"] is check["same_libraries"] is check["bit_identical"] is None
    changed = dict(release, cases={case.case_id: "0" * 64}, suite_id="0" * 64)
    write_json(path, changed)
    check = suite_module.check_suite(first)
    assert check["different"] == [case.case_id] and not check["identical"]
    write_json(path, release)
    # The same task in another version keeps its task_id; only the suite (its name) differs. This version adds
    # a train/test split by object, recorded beside the task list and in the release.
    obj = sorted(suite_module.scored_objects(case))[0]  # ARCTIC scores both parts of an articulated object
    (root / "v9.9/suite/split.yaml").write_text("test_objects: [unused]\n")
    with pytest.raises(ValueError, match="no case scores"):
        generate("v9.9")
    (root / "v9.9/suite/split.yaml").write_text(f"test_objects: [{obj}]\n")
    second = generate("v9.9")
    split = suite_module.suite_split(h2r_io.load_suite(second))
    assert split["cases"] == {case.case_id: "test"} and split["test_objects"] == [obj]
    assert suite_module.suite_split(suite) is None
    _, report = suite_module.freeze_suite_version("v9.9", second)
    assert report == {version: {"shared_tasks": 1, "new_tasks": 0, "shared_robots": 1, "new_robots": 0,
                                "changed_tasks": 0}}
    assert suite_module.check_suite(second)["same_split"] and suite_module.check_suite(first)["same_split"] is None
    write_json(second / "split.json", dict(split, cases={case.case_id: "train"}))
    assert suite_module.check_suite(second)["same_split"] is False
    write_json(second / "split.json", split)
    # Summarized with the split, the declared group is reported as its test part; a suite without a split is refused.
    from h2r_bench.evaluation.aggregate import summarize_set
    from h2r_bench.evaluation.layout import create_batch
    from h2r_bench.evaluation.reporting import read_report
    from h2r_bench.evaluation.suite_run import evaluate_suite

    batch = create_batch("split", tmp_path / "evaluation")
    client = Path(__file__).parents[1] / "examples/clients/hold_pose.py"
    output = evaluate_suite(batch, second, method="hold-pose", seeds=[0], log=lambda line: None,
                            controller_command=f"{sys.executable} {client} --socket {{socket}} --method {{method}}")
    summary = read_report(output / "summary.json")
    assert [g["group"] for g in summary["groups"]] == ["test-sim"]
    assert summary["split"]["suite_id"] == h2r_io.load_suite(second).suite_id
    assert "train/test split" in (output / "results.md").read_text()
    with pytest.raises(ValueError, match="no train/test split"):
        summarize_set(batch / "evaluation_set.json", tmp_path / "unsplit", split_suite=first)
    # Content changed after generation is refused.
    (root / version / "release.json").unlink()
    (root / version / "suite/examples.yaml").write_text("changed\n")
    with pytest.raises(ValueError, match="changed after"):
        suite_module.freeze_suite_version(version, first)


def test_a_result_release_covers_all_tasks_of_one_robot_of_a_released_version(monkeypatch):
    from h2r_bench import suite as suite_module

    def cases(*robots):
        return {f"taco/{sequence}/{robot}": f"{sequence}-{robot}" for sequence in ("cut", "pour") for robot in robots}

    monkeypatch.setattr(suite_module, "released_versions", lambda: {
        "v1": {"suite_id": "one", "cases": cases("a")}, "v2": {"suite_id": "two", "cases": cases("a", "b")}})
    released = suite_module.released_version
    assert released("one", cases("a")) == "v1"
    assert released("two", cases("a")) == released("two", cases("b")) == "v2"
    with pytest.raises(ValueError, match="not a released suite version"):
        released("three", cases("a"))
    with pytest.raises(ValueError, match="one robot, not a, b"):
        released("two", cases("a", "b"))
    with pytest.raises(ValueError, match="1 cases of suite version v2 are left out .e.g. taco/pour/b"):
        released("two", {"taco/cut/b": "cut-b"})
    for wrong in ({**cases("b"), "taco/cut/b": "another task"}, {**cases("b"), "taco/stir/b": "stir-b"}):
        with pytest.raises(ValueError, match="1 cases are not tasks of suite version v2"):
            released("two", wrong)


def test_one_robot_of_a_suite_with_several_is_declared_and_released(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from h2r_bench.evaluation import task as task_module
    from h2r_bench.evaluation.declaration import suite_cases
    from h2r_bench.evaluation.release import create_release, load_release

    cases = tuple(SimpleNamespace(case_id=f"taco/{sequence}/{robot}", dataset="taco", profile=sequence, robot=robot,
                                  task_id=f"{sequence}-{robot}", task=tmp_path / robot)
                  for sequence in ("cut", "pour") for robot in ("a", "b"))
    monkeypatch.setattr(h2r_io, "load_suite", lambda path: SimpleNamespace(
        path=tmp_path, suite_id="two", name="toy", cases=cases))
    monkeypatch.setattr(task_module, "load_task", lambda task, physics_hz: (
        None, {"dt_s": 1 / 300, "robot_name": Path(task).name}))
    assert [c.case_id for c in suite_cases("s", robot="b")] == ["taco/cut/b", "taco/pour/b"]
    assert suite_cases("s") == cases
    with pytest.raises(ValueError, match="no robot c, only a, b"):
        suite_cases("s", robot="c")
    with pytest.raises(ValueError, match="with robot b"):
        suite_cases("s", ["taco/cut/a"], robot="b")
    with pytest.raises(ValueError, match="select one of the suite's: a, b"):
        create_release(tmp_path / "results", "both", suite="s", methods=["m"])
    _, spec, _ = load_release(create_release(tmp_path / "results", "only-b", suite="s", methods=["m"], robot="b"))
    # The release names the whole suite, which a released version is recognised by, and holds one robot's cases.
    assert (spec["suite"]["suite_id"], spec["robot_name"]) == ("two", "b")
    assert {c["case_id"]: c["task_id"] for c in spec["cases"]} == {"taco/cut/b": "cut-b", "taco/pour/b": "pour-b"}


def test_parallel_steps_keep_the_input_order_and_raise_the_first_failure():
    import math
    from h2r_bench.suite import _run

    reported = []
    assert _run(math.sqrt, [16, 4, 9], 2, reported.append) == [4.0, 2.0, 3.0]
    assert sorted(reported) == [4, 9, 16]
    with pytest.raises(ValueError, match="math domain error"):
        _run(math.sqrt, [4, -1], 2, reported.append)


def test_evaluate_suite_runs_every_declared_case_with_a_controller_command(suite_config, tmp_path):
    from h2r_bench.evaluation.layout import create_batch
    from h2r_bench.evaluation.suite_run import evaluate_suite
    from h2r_bench.suite import prepare_suite

    path = prepare_suite(suite_config)
    batch = create_batch("suite-run", tmp_path / "evaluation")
    client = Path(__file__).parents[1] / "examples/clients/hold_pose.py"
    lines = []
    report = evaluate_suite(batch, path, method="hold-pose", seeds=[0], jobs=2, training_backend="none",
                            controller_command=f"{sys.executable} {client} --socket {{socket}} --method {{method}}",
                            log=lines.append)
    case, = h2r_io.load_suite(path).cases
    run = batch / "rollouts" / f"hold-pose-{case.case_id.replace('/', '-')}-sim"
    assert (run / "seed-0/result.json").is_file() and (report / "summary.json").is_file()
    assert json.loads((run / "run.json").read_text())["training_backend"] == "none"
    assert any(case.case_id in line and "finished: 1 seeds" in line for line in lines)
    # Resuming finds the case done and runs nothing.
    lines.clear()
    evaluate_suite(batch, path, method="hold-pose", seeds=[0], resume=True, summarize=False, log=lines.append,
                   socket_dir=tmp_path / "sockets", controller_command="true {socket}")
    assert any("1 of 1 cases have a finished rollout" in line for line in lines)
    # Only a declared evaluation resumes.
    other = create_batch("suite-run-2", tmp_path / "evaluation")
    with pytest.raises(ValueError, match="not declared"):
        evaluate_suite(other, path, method="hold-pose", seeds=[0], resume=True, log=lines.append)
    # A case that takes too long is ended with its controller command, and reported.
    lines.clear()
    evaluate_suite(other, path, method="hold-pose", seeds=[0], summarize=False, log=lines.append,
                   controller_command="sleep 600 # {socket}", case_timeout_s=3, server_options=["timeout_s=600"])
    assert any("timed out after 3 s" in line for line in lines) and "1 cases" in lines[-1]
    # The run that was ended is no result: resuming removes what it left and runs the case again.
    unfinished = other / "rollouts" / run.name
    unfinished.mkdir(exist_ok=True)
    (unfinished / "run.json").write_text('{"status": "running"}')
    lines.clear()
    evaluate_suite(other, path, method="hold-pose", seeds=[0], resume=True, summarize=False, log=lines.append,
                   controller_command=f"{sys.executable} {client} --socket {{socket}} --method {{method}}")
    assert "removed 1 unfinished rollouts" in lines[0] and "finished: 1 seeds (target_end 1)" in lines[-1]
    assert json.loads((unfinished / "run.json").read_text())["status"] == "finished"
