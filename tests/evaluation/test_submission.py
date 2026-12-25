import json
import os
import tarfile

import pytest

from h2r_bench.evaluation.release import add_to_release, derive_release, freeze_release, load_release
from h2r_bench.evaluation.submission import MANIFEST, cell_sources, pack_submission, sha256, unpack
import test_comparison
from test_release import make_release

report_factory = test_comparison.report_factory  # A shared fixture.


def submitted_release(report_factory, tmp_path):
    """A frozen one-method release whose run holds every kind of file a rollout writes, and a build record."""
    release = make_release(tmp_path / "results", methods=("method-a",))
    report = report_factory("a", cases={"box": [(0, True, 90.), (1, True, 80.)], "cup": [(0, True, 60.), (1, True, 70.)]})
    batch = report.parents[2]
    record = tmp_path / "builds/box/build.jsonl"
    record.parent.mkdir(parents=True)
    record.write_text(json.dumps({"format": "h2r-build-stage-v1", "stage": "train", "command": ["train", "--secret"],
                                  "cwd": "/home/someone", "host": {"hostname": "lab-7", "cpu_count": 64},
                                  "cuda_visible_devices": "3", "visible_gpus": [{"index": 3, "uuid": "GPU-1", "name": "A100"}],
                                  "wall_s": 10.0, "status": "succeeded", "returncode": 0,
                                  "artifact": {"path": "/home/someone/policy.pt", "sha256": "method-a"}}) + "\n")
    manifest = json.loads((batch / "evaluation_set.json").read_text())
    manifest["entries"][0]["build_record"] = "../builds/box/build.jsonl"
    for entry in manifest["entries"]:  # Declared sets name runs relative to the set, as declare-evaluation writes them.
        entry["run"] = os.path.relpath(entry["run"], batch)
    (batch / "evaluation_set.json").write_text(json.dumps(manifest))
    summary = json.loads(report.read_text())
    summary["source_manifest"] = {"path": "../../evaluation_set.json"}
    report.write_text(json.dumps(summary))
    episode = tmp_path / "rollouts/shared/box/seed_0"
    episode.mkdir()
    for name in ("physical.npz", "physical.jsonl", "events.jsonl", "contact_observations.jsonl",
                 "controller_observations.jsonl", "recording.mp4"):
        (episode / name).write_text(name)
    (tmp_path / "rollouts/shared/cup/physical.jsonl").write_text("frames without an npz")
    add_to_release(release, report)
    freeze_release(release)
    return release


def test_package_keeps_scored_files_strips_build_records_and_keeps_relative_paths(report_factory, tmp_path):
    release = submitted_release(report_factory, tmp_path)
    package = tmp_path / "out/submission.tar.gz"
    package.parent.mkdir()
    manifest = pack_submission(release, package)
    with tarfile.open(package) as archive:
        names = set(archive.getnames())
    assert names == {*manifest["files"], MANIFEST}
    assert manifest["release"] == "results/paper"
    assert {"results/paper/frozen/summary.json", "results/paper/frozen/episodes.jsonl.gz"} <= names
    assert {"rollouts/shared/box/seed_0/physical.npz", "rollouts/shared/box/seed_0/events.jsonl",
            "rollouts/shared/cup/physical.jsonl", "a/evaluation_set.json", "a/reports/scored/summary.json"} <= names
    assert not any(n.endswith(("observations.jsonl", ".mp4", "seed_0/physical.jsonl")) for n in names)
    with pytest.raises(FileExistsError):
        pack_submission(release, package)

    unpacked = tmp_path / "unpacked"
    assert unpack(package, unpacked)["files"] == manifest["files"]
    assert all(sha256(unpacked / name) == digest for name, digest in manifest["files"].items())
    record, = (json.loads(line) for line in (unpacked / "builds/box/build.jsonl").read_text().splitlines())
    assert record == {"format": "h2r-build-stage-v1", "stage": "train", "status": "succeeded", "wall_s": 10.0,
                      "returncode": 0, "host": {"cpu_count": 64}, "visible_gpus": [{"name": "A100"}],
                      "artifact": {"path": "policy.pt", "sha256": "method-a"}}
    # The release's relative references resolve inside the unpacked package.
    _, _, cells = cell_sources(unpacked / manifest["release"])
    assert {cell["run"] for cell in cells} == {unpacked / "rollouts/shared/box", unpacked / "rollouts/shared/cup"}


def test_only_frozen_releases_are_packed(report_factory, tmp_path):
    release = make_release(tmp_path / "results")
    with pytest.raises(ValueError, match="not frozen"):
        pack_submission(release, tmp_path / "x.tar.gz")


def test_a_derived_release_adds_method_columns(tmp_path):
    source = make_release(tmp_path / "results", methods=("method-a",), conditions=(
        {**test_comparison.CONDITION, "methods": ["method-a"]},))
    path = derive_release(source, "next", methods=["method-b"])
    _, spec, _ = load_release(path)
    assert spec["methods"] == ["method-a", "method-b"] and spec["conditions"][0]["methods"] == ["method-a", "method-b"]
    with pytest.raises(ValueError, match="not already in"):
        derive_release(source, "again", methods=["method-a"])


def test_replayed_states_must_match_bit_for_bit(tmp_path):
    import numpy as np

    from h2r_bench.evaluation.submission import same_arrays

    states = np.array([[0.1, np.nan], [0.3, 0.4]])
    np.savez(tmp_path / "a.npz", q=states, tick=np.arange(2))
    np.savez(tmp_path / "b.npz", q=states.copy(), tick=np.arange(2))
    np.savez(tmp_path / "c.npz", q=np.nextafter(states, 1), tick=np.arange(2))
    np.savez(tmp_path / "d.npz", q=states)
    assert same_arrays(tmp_path / "a.npz", tmp_path / "b.npz")
    assert not same_arrays(tmp_path / "a.npz", tmp_path / "c.npz")
    assert not same_arrays(tmp_path / "a.npz", tmp_path / "d.npz")


def test_replays_on_another_compiled_model_only_warn():
    from h2r_bench.evaluation.submission import replay_check

    assert replay_check([("a", None, True), ("b", None, False)])[0] == "pass"
    status, detail = replay_check([("a", None, True), ("b", "states differ on seed-3", False)])
    assert status == "warn" and detail.startswith("1 of 2 rollouts") and "(e.g. b)" in detail
    assert replay_check([("a", "states differ on seed-0", True), ("b", "x", False)])[0] == "fail"
    # Without a recorded model (e.g. the replay server did not start) a difference still fails.
    assert replay_check([("a", "the server stopped", None)])[0] == "fail"


def test_specs_are_compared_by_recipe_not_bytes():
    from h2r_bench.evaluation.submission import spec_recipe_check

    cells = [{"record": {"method": "m", "evaluation_mode": "sim", "case_id": c, "training_seed": 0}} for c in "ab"]
    specs = {c: {"task_id": f"task-{c}", "protocol_id": "p", "dt_s": 0.005, "spec_id": f"here-{c}"} for c in "ab"}
    sources = {("m", "sim", c, 0): {"task_id": f"task-{c}", "protocol_id": "p", "dt_s": 0.005, "spec_id": f"there-{c}"}
               for c in "ab"}
    sources["m", "sim", "a", 0]["spec_id"] = "here-a"
    status, detail = spec_recipe_check(cells, sources, specs)
    assert status == "pass" and "1 specs byte-identical" in detail
    for field, value in (("protocol_id", "q"), ("task_id", "task-x"), ("dt_s", 0.004)):
        changed = {**sources, ("m", "sim", "b", 0): {**sources["m", "sim", "b", 0], field: value}}
        status, detail = spec_recipe_check(cells, changed, specs)
        assert status == "fail" and detail.startswith("1 cases") and detail.endswith(": b")
    assert spec_recipe_check(cells, {}, specs)[0] == "fail"


def test_rescored_episodes_differing_only_warn():
    from h2r_bench.evaluation.submission import RESCORE_RTOL, compare_episodes, rescoring_check

    def episode(auc, success=0.0, status="valid"):
        return {"add_auc_10_pct": {"value": auc, "status": status, "n_valid": 1},
                "success_rate_pct": {"value": success, "status": "valid", "n_valid": 1}}

    original = {("m", "sim", c, s): episode(50.0) for c in "ab" for s in (0, 1)}
    same = compare_episodes(original, dict(original))
    assert (same["identical"], same["within"], same["beyond"]) == (4, 0, 0)
    assert rescoring_check(same, True, "r")[0] == "pass"

    close = {**original, ("m", "sim", "a", 0): episode(50.0 * (1 + RESCORE_RTOL / 10))}
    result = compare_episodes(original, close)
    assert (result["identical"], result["within"], result["beyond"]) == (3, 1, 0)
    assert rescoring_check(result, True, "r")[0] == "pass"

    surface = {**original, ("m", "sim", "a", 0): episode(51.0), ("m", "sim", "b", 1): episode(50.0, status="invalid")}
    result = compare_episodes(original, surface)
    assert (result["beyond"], result["success_changed"]) == (2, 0)
    assert result["largest"]["add_auc_10_pct"] == pytest.approx(0.02)
    status, detail = rescoring_check(result, False, "r")
    assert status == "warn" and "add_auc_10_pct 0.02" in detail and "other scoring code" in detail

    flipped = compare_episodes(original, {**original, ("m", "sim", "a", 1): episode(50.0, success=100.0)})
    assert flipped["success_changed"] == 1 and rescoring_check(flipped, True, "r")[0] == "warn"

    missing = compare_episodes(original, {k: v for k, v in original.items() if k[3] == 0})
    assert len(missing["missing"]) == 2 and rescoring_check(missing, True, "r")[0] == "fail"


def test_only_the_release_cells_of_a_shared_report_are_compared():
    from h2r_bench.evaluation.submission import cell_key_of, episode_metrics

    sources = [{"id": i, "method": "m", "evaluation_mode": "sim", "case_id": case, "training_seed": 42}
               for i, case in enumerate(("pour/a", "pour/b"))]
    report = {"inputs": sources, "episodes": [{"input_id": i, "seed": s, "metrics": {"case": i}}
                                              for i in (0, 1) for s in (0, 1)]}
    assert len(episode_metrics(report)) == 4
    assert episode_metrics(report, {cell_key_of(sources[1])}) == {
        ("m", "sim", "pour/b", 0): {"case": 1}, ("m", "sim", "pour/b", 1): {"case": 1}}


def test_timing_package_and_validation(report_factory, tmp_path):
    import numpy as np
    from h2r_bench.evaluation.resources import online_control_time
    from h2r_bench.evaluation.submission import timing_check

    release = submitted_release(report_factory, tmp_path)
    manifest = tmp_path / "a/evaluation_set.json"
    declaration = json.loads(manifest.read_text())
    entry = declaration["entries"][0]
    entry["timing_run"] = entry["run"] + "-timing"
    manifest.write_text(json.dumps(declaration))
    main = (manifest.parent / entry["run"]).resolve()
    timing = (manifest.parent / entry["timing_run"]).resolve()
    record = {**test_comparison.CONDITION, "mode": "sim", "simulator": "mujoco", "training_seed": 42,
              "task_id": "box", "binding": {"method": "method-a", "controller": {"checkpoint_sha256": "abc"}},
              "end_tick": 300, "control_ticks": 10, "seeds": [0, 1], "num_trajectories": 2}
    measured = {**record, "status": "finished", "seeds": [0], "num_trajectories": 1,
                "host": {"cpu": "test", "cpu_count": 4, "gpus": []}, "control_steps": 2, "physics_ticks": 15,
                "controller_step_wait_s": 3.02, "controller_step_wait_max_s": 3.,
                "episodes": {"seed-0": {"seed": 0, "ended_tick": 15, "reason": "object_deviation"}}}
    trace = tmp_path / "controller_wait.npz"
    np.savez(trace, wait_s=np.array([3., .02], dtype=np.float32))
    data = online_control_time(measured, record, trace, main_path=main)
    assert data["first_step_wait_s"] == 3.
    assert data["control_steps"] == 1
    assert data["wait_s"] == data["step_max_s"] == pytest.approx(.02)
    assert data["simulated_s"] == pytest.approx(5 / 300)
    first = {**measured, "control_steps": 1, "physics_ticks": 4, "controller_step_wait_s": 3.,
             "episodes": {"seed-0": {"seed": 0, "ended_tick": 4, "reason": "object_deviation"}}}
    np.savez(trace, wait_s=np.array([3.], dtype=np.float32))
    data = online_control_time(first, record, trace, main_path=main)
    assert data["first_step_wait_s"] == 3.
    assert data["wait_s"] == data["simulated_s"] == data["control_steps"] == 0
    rejected = {**measured, "control_steps": 0, "physics_ticks": 0, "controller_step_wait_s": 0.,
                "controller_step_wait_max_s": 0., "episodes": {"seed-0": {"seed": 0, "ended_tick": 0,
                                                                          "reason": "initial_collision"}}}
    np.savez(trace, wait_s=np.array([], dtype=np.float32))
    data = online_control_time(rejected, record, trace, main_path=main)
    assert data["simulated_s"] == 0 and data["first_step_wait_s"] is None
    np.savez(trace, wait_s=np.array([3., .02], dtype=np.float32))
    for change in (dict(seeds=[1]), dict(num_trajectories=2), dict(status="running"), dict(task_id="other"),
                   dict(dt_s=.01), dict(dr_samples={"0": "different"}), dict(binding={"method": "x"}), dict(control_ticks=5),
                   dict(binding={"method": "method-a", "controller": {"checkpoint_sha256": "xyz"}})):
        with pytest.raises(ValueError):
            online_control_time({**measured, **change}, record, trace, main_path=main)
    (timing / "seed-0").mkdir(parents=True)
    (main / "seed-0").mkdir(exist_ok=True)
    (main / "run.json").write_text(json.dumps(record))
    (timing / "run.json").write_text(json.dumps(measured))
    (timing / "seed-0/physical.npz").write_text("excluded")
    trace.rename(timing / "controller_wait.npz")
    for folder in (main, timing):
        np.savez(folder / "seed-0/controls.npz", targets=[1., 2.])
    files = pack_submission(release, tmp_path / "timed.tar.gz")["files"]
    assert {k.split("box-timing/")[1] for k in files if "box-timing/" in k} == {
        "controller_wait.npz", "run.json", "seed-0/controls.npz"}
    check = {**entry, "evaluation_mode": "sim", "run": str(main), "timing_run": str(timing)}
    assert timing_check([{**check, "timing_run": None}], tmp_path)[0] == "warn"
    status, detail = timing_check([check], tmp_path)
    assert status == "pass" and "1 of 1 compared controls identical" in detail
    # A v2 run records the request in events.jsonl, including the observation requirements.
    (main / "run.json").write_text(json.dumps({**record, "format": "h2r-rollout-v2"}))
    requirements = {"bodies": ["box"], "contacts": True, "control_dt_s": 1 / 30}
    start = {"type": "start", "task_id": "box", "binding": record["binding"], "requirements": requirements}
    (timing / "run.json").write_text(json.dumps({**measured, "requirements": requirements}))
    assert timing_check([dict(check)], tmp_path)[0] == "fail"
    (main / "events.jsonl").write_text(json.dumps(start) + '\n{"type":"step"}\n')
    assert timing_check([dict(check)], tmp_path)[0] == "pass"
    for change in ({"task_id": "other"}, {"binding": {}}, {"requirements": {**requirements, "contacts": False}}):
        (main / "events.jsonl").write_text(json.dumps({**start, **change}))
        assert timing_check([dict(check)], tmp_path)[0] == "fail"
    (main / "run.json").write_text(json.dumps(record))
    (timing / "run.json").write_text(json.dumps(measured))
    np.savez(timing / "seed-0/controls.npz", targets=[0., 2.])
    status, detail = timing_check([check], tmp_path)
    assert status == "pass" and "0 of 1 compared controls identical" in detail
    np.savez(timing / "controller_wait.npz", wait_s=np.array([2., .02], dtype=np.float32))
    assert timing_check([dict(check)], tmp_path)[0] == "fail"
    np.savez(timing / "controller_wait.npz", wait_s=np.array([.01], dtype=np.float32))
    assert timing_check([dict(check)], tmp_path)[0] == "fail"
    (timing / "run.json").write_text(json.dumps({**measured, "task_id": "other"}))
    assert timing_check([check], tmp_path)[0] == "fail" and "timing_run" not in check
