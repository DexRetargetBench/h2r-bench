"""Build stages are timed outside the method; the evaluator separates controller setup from control steps."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import socket
import sys
import time

import numpy as np
import pytest

from h2r_bench.evaluation import episode, server
from h2r_bench.evaluation.protocol import receive, send
from h2r_bench.evaluation.submission import stripped_build_record
from h2r_bench.evaluation.resources import (build_resources, cut_build_record, efficiency, group_resources, main,
                                            online_resources, read_build_record, run_stage, sequence_resources,
                                            visible_gpus)
from h2r_io.files import sha256

GPUS = "0, GPU-aaa1, NVIDIA A800\n1, GPU-bbb2, NVIDIA A800\n2, GPU-ccc3, NVIDIA H100\n"


@pytest.fixture
def gpus(tmp_path, monkeypatch):
    """An nvidia-smi on PATH that lists three GPUs."""
    tool = tmp_path / "bin/nvidia-smi"
    tool.parent.mkdir()
    tool.write_text(f"#!/bin/sh\nprintf '{GPUS}'\n")
    tool.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tool.parent}:{Path(sys.executable).parent}:/usr/bin:/bin")


def python(code):
    return [sys.executable, "-c", code]


def test_visible_gpus_follow_cuda_visible_devices(gpus, monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert [g["index"] for g in visible_gpus()] == [0, 1, 2]
    # CUDA order, UUID prefixes, and nothing after an entry CUDA cannot resolve.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,GPU-aaa,7,1")
    assert [(g["index"], g["name"]) for g in visible_gpus()] == [(2, "NVIDIA H100"), (0, "NVIDIA A800")]
    monkeypatch.setenv("PATH", "/nonexistent")
    assert visible_gpus() is None


def test_stage_records_status_time_and_the_produced_artifact(tmp_path, gpus, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    record, checkpoint = tmp_path / "run/build.jsonl", tmp_path / "policy.safetensors"
    prepared = tmp_path / "binding.json"
    prepared.write_text("{}")
    assert run_stage(record, "prepare", python("pass"), artifact=prepared) == 0
    assert run_stage(record, "train", python("import sys; sys.exit(3)"), artifact=checkpoint) == 3
    assert run_stage(record, "train", python("pass"), artifact=checkpoint) == 1  # success without its product
    assert run_stage(record, "train", python("import os, signal; os.kill(os.getpid(), signal.SIGTERM)")) == 143
    assert run_stage(record, "train", python(f"open({str(checkpoint)!r}, 'w').write('weights')"),
                     artifact=checkpoint) == 0
    stages = read_build_record(record)
    assert [(r["stage"], r["status"], r["returncode"]) for r in stages] == [
        ("prepare", "succeeded", 0), ("train", "failed", 3), ("train", "missing_artifact", 0),
        ("train", "failed", -15), ("train", "succeeded", 0)]
    assert stages[1]["artifact"] == {"path": str(checkpoint), "sha256": None}
    assert stages[-1]["artifact"] == {"path": str(checkpoint), "sha256": sha256(checkpoint)}
    assert stages[0]["visible_gpus"] == [{"index": 1, "uuid": "GPU-bbb2", "name": "NVIDIA A800"}]

    build = build_resources(record, sha256(checkpoint))
    assert (build["verification"], build["status"], build["visible_gpus"]) == (
        "checkpoint_sha256", "complete", ["NVIDIA A800"])
    train = build["stages"]["train"]
    assert (train["n_runs"], train["n_failed"]) == (4, 3)
    assert train["wall_s"] == pytest.approx(stages[-1]["wall_s"])
    assert train["failed_wall_s"] == pytest.approx(sum(r["wall_s"] for r in stages[1:4]))
    assert build["wall_s"] == pytest.approx(stages[0]["wall_s"] + stages[-1]["wall_s"])
    # A later preparation is provenance, not the evaluated product.
    assert run_stage(record, "prepare", python("pass"), artifact=prepared) == 0
    assert build_resources(record, sha256(checkpoint))["verification"] == "checkpoint_sha256"
    # Without the evaluated hash the record still counts, but is not tied to the checkpoint.
    assert build_resources(record)["verification"] == "unverified"
    with pytest.raises(ValueError, match="not the evaluated checkpoint"):
        build_resources(record, "another checkpoint")


def test_failed_build_is_incomplete_and_records_are_validated(tmp_path):
    record = tmp_path / "build.jsonl"
    assert run_stage(record, "prepare", python("raise SystemExit(1)")) == 1
    build = build_resources(record)
    assert build["status"] == "incomplete" and build["wall_s"] is None and build["stages"]["prepare"]["wall_s"] is None
    other = tmp_path / "notes.jsonl"
    other.write_text('{"format": "something else"}\n')
    with pytest.raises(ValueError, match="not an h2r-build-stage-v1 record"):
        run_stage(other, "prepare", python("pass"))
    assert other.read_text() == '{"format": "something else"}\n'


def test_a_resumed_run_counts_the_interrupted_runs_it_continues(tmp_path):
    record, checkpoint = tmp_path / "build.jsonl", tmp_path / "policy.pt"
    fail, make = python("raise SystemExit(1)"), python(f"open({str(checkpoint)!r}, 'w').write('weights')")
    assert run_stage(record, "train", fail) == 1  # a discarded attempt
    assert run_stage(record, "train", fail) == 1  # interrupted, then resumed twice
    assert run_stage(record, "train", fail, continues=True) == 1
    main(["--record", str(record), "--stage", "train", "--artifact", str(checkpoint), "--continues", "--", *make])
    runs = read_build_record(record)
    assert [r.get("continues", False) for r in runs] == [False, False, True, True]
    train = build_resources(record, sha256(checkpoint))["stages"]["train"]
    assert (train["n_runs"], train["n_failed"], train["n_continued"]) == (4, 1, 2)
    assert train["wall_s"] == pytest.approx(sum(r["wall_s"] for r in runs[1:]))
    assert train["failed_wall_s"] == pytest.approx(runs[0]["wall_s"])
    # A resumed run that fails continues nothing; a later fresh success does not take over the failures.
    other = tmp_path / "other.jsonl"
    assert run_stage(other, "train", fail) == 1
    assert run_stage(other, "train", fail, continues=True) == 1
    assert run_stage(other, "train", python("pass")) == 0
    train = build_resources(other)["stages"]["train"]
    assert (train["n_failed"], train["n_continued"]) == (2, 0)
    # The packed record keeps the mark.
    assert [json.loads(line).get("continues", False) for line in stripped_build_record(record).splitlines()] == [
        False, False, True, True]


def training(directory, *steps, tail=0., code=0):
    """A command that writes and reports one checkpoint per step, then finishes up for `tail` seconds."""
    return python(f"""
import json, os, sys, time
def report(line):
    with open(os.environ["H2R_BUILD_EVENTS"], "a") as stream:
        stream.write(line + "\\n")
for step in {steps!r}:
    time.sleep(.3)
    path = os.path.join({str(directory)!r}, f"model_{{step}}.pt")
    open(path, "w").write(f"weights {{step}} {{time.time()}}")
    report(json.dumps({{"name": f"iter-{{step}}", "artifact": path}}))
    report("not json")
    report(json.dumps({{"name": f"iter-{{step}}", "artifact": path}}))
    report(json.dumps({{"name": "missing", "artifact": path + ".none"}}))
time.sleep({tail})
sys.exit({code})
""")


def test_milestones_are_stamped_by_the_clock_and_cut_into_shorter_builds(tmp_path, capfd):
    record = tmp_path / "build.jsonl"
    assert run_stage(record, "prepare", python("pass")) == 0
    assert run_stage(record, "train", training(tmp_path, 1, 2, 3, tail=.5), artifact=tmp_path / "model_3.pt") == 0
    prepare, train = read_build_record(record)
    # Malformed, repeated and missing products cost a warning, not the record.
    assert "milestones" not in prepare and [m["name"] for m in train["milestones"]] == ["iter-1", "iter-2", "iter-3"]
    assert capfd.readouterr().err.count("ignored build event") == 9
    assert [p.name for p in tmp_path.glob("*events*")] == []
    walls = [m["wall_s"] for m in train["milestones"]]
    assert walls == sorted(walls) and walls[0] >= .3 and walls[-1] <= train["wall_s"] - .2
    hashes = [m["artifact"]["sha256"] for m in train["milestones"]]
    assert hashes == [sha256(tmp_path / f"model_{i}.pt") for i in (1, 2, 3)]
    # Milestones alone change no reported value.
    assert build_resources(record, hashes[2])["stages"]["train"] == {
        "wall_s": train["wall_s"], "n_runs": 1, "n_failed": 0, "failed_wall_s": 0., "n_continued": 0}

    # Stop at 2, deliver 1: the time runs to the stop and includes finishing up.
    output = tmp_path / "fast/build.jsonl"
    cut_build_record(record, output, stop_at="iter-2", artifact="iter-1")
    kept, cut = read_build_record(output)
    assert kept == prepare and "milestones" not in cut
    assert cut["wall_s"] == pytest.approx(walls[1] + train["wall_s"] - walls[2])
    assert cut["cut"] == {"stop_at": "iter-2", "artifact": "iter-1", "run_wall_s": train["wall_s"],
                          "record_sha256": sha256(record)}
    build = build_resources(output, hashes[0])
    assert build["verification"] == "checkpoint_sha256" and build["stages"]["train"]["cut"] == cut["cut"]
    assert build["wall_s"] == pytest.approx(prepare["wall_s"] + cut["wall_s"])
    packed = json.loads(stripped_build_record(output).splitlines()[1])
    assert packed["cut"] == cut["cut"] and packed["artifact"] == {"path": "model_1.pt", "sha256": hashes[0]}
    assert "milestones" not in json.loads(stripped_build_record(record).splitlines()[1])
    # At the last milestone the cut is the whole run.
    assert cut_build_record(record, tmp_path / "whole.jsonl", stop_at="iter-3", artifact="iter-3")[
        "wall_s"] == pytest.approx(train["wall_s"])
    for stop, artifact, message in (("iter-1", "iter-2", "after the stop"), ("iter-9", "iter-1", "no training milestone"),
                                    ("iter-1", "iter-9", "no milestone")):
        with pytest.raises(ValueError, match=message):
            cut_build_record(record, tmp_path / "bad.jsonl", stop_at=stop, artifact=artifact)
    with pytest.raises(FileExistsError):
        cut_build_record(record, output, stop_at="iter-2", artifact="iter-1")


def test_a_cut_counts_the_continued_runs_and_survives_a_later_crash(tmp_path):
    record = tmp_path / "build.jsonl"
    assert run_stage(record, "train", python("raise SystemExit(1)")) == 1  # a discarded attempt
    assert run_stage(record, "train", training(tmp_path, 1, 2, code=1)) == 1
    before = [m["artifact"]["sha256"] for m in read_build_record(record)[1]["milestones"]]
    assert run_stage(record, "train", training(tmp_path, 2, 3, 4, code=1), continues=True) == 1  # resumed at 1
    _, first, second = read_build_record(record)
    assert build_resources(record)["status"] == "incomplete"
    # The resumed run repeated 2; its own product and time count.
    cut_build_record(record, tmp_path / "a.jsonl", stop_at="iter-3", artifact="iter-2")
    train = build_resources(tmp_path / "a.jsonl", second["milestones"][0]["artifact"]["sha256"])["stages"]["train"]
    assert (train["n_runs"], train["n_failed"], train["n_continued"]) == (3, 1, 1)
    tail = second["wall_s"] - second["milestones"][-1]["wall_s"]
    assert train["wall_s"] == pytest.approx(first["wall_s"] + second["milestones"][1]["wall_s"] + tail)
    # The product may come from the continued run; a stop there leaves out the runs after it.
    assert cut_build_record(record, tmp_path / "b.jsonl", stop_at="iter-3", artifact="iter-1")[
        "artifact"]["sha256"] == before[0]
    cut_build_record(record, tmp_path / "c.jsonl", stop_at="iter-1", artifact="iter-1")
    assert len(read_build_record(tmp_path / "c.jsonl")) == 2
    shared = tmp_path / "shared.jsonl"
    assert run_stage(shared, "train", training(tmp_path, 1), cases=["a", "b"]) == 0
    with pytest.raises(ValueError, match="shared"):
        cut_build_record(shared, tmp_path / "d.jsonl", stop_at="iter-1", artifact="iter-1")


def test_cli_separates_the_timed_command_and_returns_its_status(tmp_path):
    record = tmp_path / "build.jsonl"
    with pytest.raises(SystemExit) as exit_status:
        main(["--record", str(record), "--stage", "train", "--", *python("raise SystemExit(5)")])
    assert exit_status.value.code == 5
    main(["--record", str(record), "--stage", "prepare", "--", *python("pass")])
    assert [r["status"] for r in read_build_record(record)] == ["failed", "succeeded"]
    for arguments in (["--stage", "train"], ["--stage", "x", "--", "true"]):
        with pytest.raises(SystemExit) as exit_status:
            main(["--record", str(record), *arguments])
        assert exit_status.value.code == 2


def test_sequence_and_group_statistics_count_unrecorded_cases():
    def build(prepare, train):
        return {"record_sha256": f"{prepare}", "verification": "checkpoint_sha256", "status": "complete",
                "stages": {"prepare": {"wall_s": prepare, "n_runs": 1, "n_failed": 0, "failed_wall_s": 0.},
                           "train": {"wall_s": train, "n_runs": 1, "n_failed": 0, "failed_wall_s": 0.}},
                "wall_s": prepare + train, "visible_gpus": ["A800"], "hosts": ["node"]}

    run = {"dt_s": .01, "num_trajectories": 2, "controller_start_wait_s": 3., "controller_step_wait_s": 1.,
           "control_steps": 10, "physics_ticks": 50}
    online = online_resources(run)
    assert online["controller_step_ms"] == 100. and online["controller_s_per_simulated_s"] == 2.
    assert online_resources({k: v for k, v in run.items() if k != "control_steps"}) is None
    sim, dr = {"resources": {"build": build(10., 100.), "online": online}}, {"resources": {"build": build(10., 100.),
                                                                                        "online": online}}
    # Two runs of one case (e.g. split seeds) share their build and pool their controller time.
    combined = sequence_resources([sim, dr])
    assert combined["build"] == build(10., 100.) and combined["online"]["control_steps"] == 20
    with pytest.raises(ValueError, match="Different build records"):
        sequence_resources([sim, {"resources": {"build": build(20., 100.), "online": None}}])
    sequences = [{"resources": combined}, {"resources": sequence_resources([{"resources": {
        "build": build(30., 300.), "online": None}}])}, {"resources": sequence_resources([{}])}]
    summary = group_resources(sequences)
    assert (summary["n_sequences"], summary["build"]["n_recorded"], summary["online"]["n_recorded"]) == (3, 2, 1)
    assert summary["build"]["stages"]["train"] == {"total": 400., "mean": 200., "median": 200., "min": 100.,
                                                   "max": 300., "n_sequences": 2}
    assert summary["build"]["wall_s"]["total"] == 440.
    assert summary["online"]["controller_step_ms"] == {"mean": 100., "median": 100., "min": 100., "max": 100.,
                                                       "n_sequences": 1}


def test_a_shared_build_joins_each_case_it_serves_and_counts_once(tmp_path, gpus):
    shared, checkpoint = tmp_path / "group/build.jsonl", tmp_path / "group/policy.pt"
    with pytest.raises(ValueError, match="distinct case ids"):
        run_stage(shared, "train", python("pass"), cases=["a", "a"])
    # A group-level step of the preparation and the training, both serving cases a and b.
    assert run_stage(shared, "prepare", python("pass"), cases=["a", "b"]) == 0
    assert main(["--record", str(shared), "--stage", "train", "--artifact", str(checkpoint), "--cases", "a", "b",
                 "--", *python(f"open({str(checkpoint)!r}, 'w').write('weights')")]) is None
    pack, train = read_build_record(shared)
    assert train["cases"] == ["a", "b"] and train["status"] == "succeeded"
    prepare = {}
    for case in ("a", "b"):
        prepare[case] = tmp_path / f"{case}/build.jsonl"
        assert run_stage(prepare[case], "prepare", python("pass")) == 0
    builds = [build_resources(prepare[c], sha256(checkpoint), shared=shared, case_id=c) for c in ("a", "b")]
    first = builds[0]["stages"]
    assert first["train"]["shared"] == {"record_sha256": sha256(shared), "n_cases": 2, "wall_s": train["wall_s"],
                                        "n_runs": 1, "n_failed": 0}
    own_prepare = read_build_record(prepare["a"])[0]["wall_s"]
    # A stage with runs in both records sums them; the shared part is flagged.
    assert first["prepare"]["wall_s"] == pytest.approx(own_prepare + pack["wall_s"])
    assert first["prepare"]["n_runs"] == 2 and first["prepare"]["shared"]["wall_s"] == pack["wall_s"]
    assert builds[0]["verification"] == "checkpoint_sha256" and builds[0]["status"] == "complete"
    # Shared stages only: no per-case record.
    assert build_resources(None, None, shared=shared, case_id="b")["record_sha256"] is None
    with pytest.raises(ValueError, match="lists no stage for c"):
        build_resources(prepare["a"], shared=shared, case_id="c")
    with pytest.raises(ValueError, match="link it as the shared build record"):
        build_resources(shared)
    summary = group_resources([{"resources": sequence_resources([{"resources": {"build": b, "online": None}}])}
                               for b in builds])
    stages = summary["build"]["stages"]
    assert stages["train"]["total"] == pytest.approx(train["wall_s"]) and stages["train"]["n_sequences"] == 2
    assert (stages["train"]["n_shared_sequences"], stages["train"]["n_shared_builds"]) == (2, 1)
    owns = sum(read_build_record(prepare[c])[0]["wall_s"] for c in ("a", "b"))
    assert stages["prepare"]["total"] == pytest.approx(owns + pack["wall_s"])
    assert summary["build"]["wall_s"]["total"] == pytest.approx(owns + pack["wall_s"] + train["wall_s"])
    # Without the human durations of the served cases, the shared part cannot be split.
    assert builds[0]["processing_s"] is None
    with pytest.raises(ValueError, match="No human duration"):
        build_resources(prepare["a"], shared=shared, case_id="a", durations={"a": 1.})
    # Efficiency: each shared run is split by human duration; the pooled ratio counts it once.
    durations = {"a": 1., "b": 3.}
    split = {c: build_resources(prepare[c], shared=shared, case_id=c, durations=durations) for c in ("a", "b")}
    own = {c: read_build_record(prepare[c])[0]["wall_s"] for c in ("a", "b")}
    common = pack["wall_s"] + train["wall_s"]
    assert split["a"]["processing_s"] == pytest.approx(own["a"] + common / 4)
    assert split["a"]["stages"]["train"]["shared"]["allocated_wall_s"] == pytest.approx(train["wall_s"] / 4)
    assert split["b"]["processing_s"] == pytest.approx(own["b"] + 3 * common / 4)
    sequences = [sequence_resources([{"resources": {"build": split[c], "online": None, "human_s": durations[c]}}])
                 for c in ("a", "b")]
    ratio = efficiency(sequences)
    assert ratio["status"] == "valid"
    assert ratio["mean"] == pytest.approx((own["a"] + own["b"] + common) / 4)
    assert ratio["mean"] == pytest.approx(sum(efficiency([s])["mean"] * durations[c]
                                              for s, c in zip(sequences, "ab")) / 4)
    # Unrecorded cases leave the value empty; a stage that never succeeded leaves the build incomplete.
    assert efficiency([{"build": None, "human_s": 2.}])["status"] == "unrecorded"
    partial = efficiency([sequences[0], {"build": None, "human_s": 2.}])
    assert (partial["mean"], partial["status"], partial["n_recorded"]) == (None, "incomplete_coverage", 1)
    assert run_stage(prepare["a"], "train", python("raise SystemExit(3)")) == 3
    failed = build_resources(prepare["a"], shared=shared, case_id="a", durations=durations)
    assert failed["processing_s"] is None
    assert efficiency([{"build": failed, "human_s": 1.}])["status"] == "incomplete_build"
    # Cases with no deployable product, or whose product never ran, leave both sums; the rest pool as before.
    idle = {**sequences[1], "executed": False}
    pooled = efficiency([sequences[0], {"build": failed, "human_s": 1.}, idle])
    assert pooled["mean"] == pytest.approx(efficiency([sequences[0]])["mean"]) and pooled["status"] == "valid"
    assert (pooled["n_sequences"], pooled["n_counted"], pooled["n_excluded_incomplete_build"],
            pooled["n_excluded_not_executed"]) == (3, 1, 1, 1)
    assert pooled["human_s"] == pytest.approx(durations["a"])
    assert efficiency([idle])["status"] == "not_executed" and efficiency([idle])["mean"] is None
    # An unrecorded case that did run still leaves the coverage incomplete.
    gap = efficiency([sequences[0], {"build": None, "human_s": 2., "executed": True}])
    assert (gap["mean"], gap["status"]) == (None, "incomplete_coverage")


def test_a_case_ran_unless_every_trajectory_was_rejected_at_initialization():
    from h2r_bench.evaluation.aggregate import executed

    assert executed([{"failure_reason": "initial_collision"}, {"failure_reason": None}])
    assert executed([{"failure_reason": "object_deviation"}])
    assert not executed([{"failure_reason": "initial_collision"}] * 3)


def test_controller_setup_and_control_steps_are_timed_separately(tmp_path, monkeypatch, physics_backend, task_view,
                                                                 start_request):
    monkeypatch.setattr(episode, "PhysicsBatch", physics_backend)
    task = task_view()  # 8 ticks at 120 Hz; 4 ticks per 30 Hz control step
    monkeypatch.setattr(server, "load_task", lambda path, **_: (Path(path), task))
    sock, output = tmp_path / "s", tmp_path / "run"

    def controller():
        deadline = time.monotonic() + 5
        while not sock.exists():
            if time.monotonic() > deadline:
                raise TimeoutError("Evaluator did not start")
            time.sleep(.01)
        with socket.socket(socket.AF_UNIX) as client:
            client.settimeout(5)
            client.connect(str(sock))
            receive(client)
            time.sleep(.3)  # setup, e.g. loading a checkpoint
            send(client, start_request(task, ["seed-0"]))
            frames = receive(client)
            while not frames["done"]:
                time.sleep(.05)
                send(client, {"type": "step", "commands": {"seed-0": {
                    "tick": frames["episodes"][0]["tick"], "joint_targets": {"wrist": 0, "finger": 0}}}})
                frames = receive(client)

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(controller)
        server.serve(tmp_path, "mujoco", [0], output, sock, video_config={"enabled": False})
        future.result(timeout=5)
    run = json.loads((output / "run.json").read_text())
    assert (run["control_steps"], run["physics_ticks"]) == (2, 8)
    assert set(run["host"]) == {"cpu", "cpu_count", "gpus"}
    with np.load(output / "controller_wait.npz") as trace:
        waits = trace["wait_s"]
        assert waits.dtype == np.float32 and waits.shape == (2,)
        assert waits.sum() == pytest.approx(run["controller_step_wait_s"])
        assert waits.max() == pytest.approx(run["controller_step_wait_max_s"])
    assert .3 <= run["controller_start_wait_s"] < .3 + 1
    assert .1 <= run["controller_step_wait_s"] < run["controller_start_wait_s"]
    assert run["controller_wait_s"] == pytest.approx(run["controller_start_wait_s"] + run["controller_step_wait_s"])


def test_online_control_time_pools_executed_seconds_and_requires_coverage():
    from h2r_bench.evaluation.aggregate import with_efficiency

    def ratio(*values):
        return with_efficiency({"metrics": {}}, [{"online_control_time": v} for v in values])["metrics"][
            "online_control_time_ratio"]

    a = dict(first_step_wait_s=5., wait_s=2., simulated_s=1., control_steps=10)
    b = dict(first_step_wait_s=1., wait_s=1., simulated_s=5., control_steps=50)
    rejected = dict(first_step_wait_s=None, wait_s=0., simulated_s=0., control_steps=0)
    first = {**rejected, "first_step_wait_s": 3.}
    assert ratio(first)["status"] == "first_step_only"
    assert ratio(first, a)["mean"] == 2.
    assert ratio(first, a)["n_excluded_first_step_only"] == 1
    with pytest.raises(ValueError, match="Recompute"):
        ratio(a, dict(wait_s=1., simulated_s=5., control_steps=50))
    pooled = ratio(a, rejected, b)
    assert (pooled["mean"], pooled["n_timed"], pooled["n_excluded_not_executed"]) == (.5, 3, 1)
    assert ratio(rejected)["status"] == "not_executed"
    assert ratio(None)["status"] == "not_timed"
    gap = ratio(a, None)
    assert (gap["status"], gap["mean"], gap["n_timed"]) == ("incomplete_coverage", None, 1)
