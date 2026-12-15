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
