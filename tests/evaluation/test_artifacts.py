import hashlib
import io
import json
import tarfile

import pytest

from h2r_bench.evaluation.artifacts import check_artifacts, index_archive
from h2r_bench.evaluation.submission import pack_submission, sha256
import test_comparison
from test_submission import submitted_release

report_factory = test_comparison.report_factory  # A shared fixture.

POLICY, REFERENCE = b"shared policy", b"box reference"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def stage(name, artifact, data):
    return json.dumps({"format": "h2r-build-stage-v1", "stage": name, "status": "succeeded", "wall_s": 1.0,
                       "started_at": f"2026-12-20T00:00:0{len(name) % 10}+00:00", "host": {"cpu_count": 8},
                       "artifact": {"path": f"/work/box/{artifact}", "sha256": digest(data)}}) + "\n"


@pytest.fixture
def package(report_factory, tmp_path):
    """A package of two cells sharing one checkpoint; the box cell also deploys a reference and has a build record."""
    release = submitted_release(report_factory, tmp_path)
    for case, controller in (("box", {"checkpoint": "/work/policy.pt", "sha256": digest(POLICY),
                                      "reference_sha256": digest(REFERENCE), "settings_sha256": "not a file"}),
                             ("cup", {"checkpoint": "/work/policy.pt", "sha256": digest(POLICY)})):
        (tmp_path / f"rollouts/shared/{case}/run.json").write_text(json.dumps(
            {"task_id": case, "binding": {"method": "method-a", "controller": controller}}))
    (tmp_path / "builds/box/build.jsonl").write_text(
        stage("prepare", "reference.npz", REFERENCE) + stage("train", "policy.pt", POLICY))
    path = tmp_path / "method-a.tar.gz"
    pack_submission(release, path)
    return path


def archive(path, files, *, links=()):
    with tarfile.open(path, "w:gz") as tar:
        root = tarfile.TarInfo("./")  # as `tar -C <dir> .` writes it
        root.type = tarfile.DIRTYPE
        tar.addfile(root)
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        for name, target in links:
            info = tarfile.TarInfo(name)
            info.type, info.linkname = tarfile.SYMTYPE, target
            tar.addfile(info)
    return path


def statuses(output):
    report = json.loads((output / "artifacts.json").read_text())
    return {c["case_id"]: {f["role"]: f["status"] for f in c["files"]} for c in report["cases"]}, report


def by_check(results):
    return {r["check"]: r["status"] for r in results}


def test_a_shared_checkpoint_and_a_reference_cover_both_cells(package, tmp_path):
    files = archive(tmp_path / "a.tar.gz", {"policy.pt": POLICY, "box/reference.npz": REFERENCE, "README.md": b"x"})
    results = check_artifacts(files, package, tmp_path / "check", submission_sha256=sha256(package),
                              artifacts_sha256=sha256(files))
    assert by_check(results) == {"submission": "pass", "archive": "pass", "coverage": "pass"}
    cases, report = statuses(tmp_path / "check")
    assert cases == {"box": {"checkpoint": "verified", "reference": "verified"}, "cup": {"checkpoint": "verified"}}
    assert report["unmatched"] == ["README.md"] and report["submission"]["sha256"] == sha256(package)
    box = next(c for c in report["cases"] if c["case_id"] == "box")
    assert box["files"][0]["name"] == "policy.pt" and box["files"][0]["paths"] == ["policy.pt"]


def test_missing_and_changed_files_are_reported_per_cell(package, tmp_path):
    missing = archive(tmp_path / "m.tar.gz", {"policy.pt": POLICY})
    assert by_check(check_artifacts(missing, package, tmp_path / "m"))["coverage"] == "warn"
    assert statuses(tmp_path / "m")[0]["box"] == {"checkpoint": "verified", "reference": "missing"}

    changed = archive(tmp_path / "c.tar.gz", {"policy.pt": POLICY, "box/reference.npz": b"another plan"})
    results = check_artifacts(changed, package, tmp_path / "c")
    assert by_check(results)["coverage"] == "fail" and "1 mismatched" in results[-1]["detail"]
    cases, report = statuses(tmp_path / "c")
    assert cases["box"]["reference"] == "mismatched" and cases["cup"] == {"checkpoint": "verified"}
    assert report["unmatched"] == ["box/reference.npz"]


def test_a_wrong_digest_or_an_unsafe_archive_is_rejected_before_matching(package, tmp_path):
    files = archive(tmp_path / "a.tar.gz", {"policy.pt": POLICY})
    results = check_artifacts(files, package, tmp_path / "d", submission_sha256="0" * 64)
    assert by_check(results)["submission"] == "fail"
    assert "cases" not in json.loads((tmp_path / "d/artifacts.json").read_text())

    unsafe = archive(tmp_path / "u.tar.gz", {"policy.pt": POLICY, "../escape": b"x", "/abs": b"x", "dup": b"1",
                                             "dup/inner": b"2"}, links=[("box/reference.npz", "/etc/passwd")])
    results = check_artifacts(unsafe, package, tmp_path / "u")
    assert by_check(results) == {"submission": "pass", "archive": "fail"}
    _, problems = index_archive(unsafe)
    assert [p.split(":")[0] for p in problems] == ["../escape", "/abs", "box/reference.npz", "dup/inner"]

    import zipfile
    with zipfile.ZipFile(tmp_path / "a.zip", "w") as packed:
        packed.writestr("policy.pt", POLICY)
    results = check_artifacts(tmp_path / "a.zip", package, tmp_path / "z")
    assert by_check(results) == {"submission": "pass", "archive": "fail"} and "tar czf" in results[-1]["detail"]

    duplicate = tmp_path / "dup.tar"
    with tarfile.open(duplicate, "w") as tar:
        for data in (b"1", b"2"):
            info = tarfile.TarInfo("./policy.pt")
            info.size = 1
            tar.addfile(info, io.BytesIO(data))
    assert index_archive(duplicate)[1] == ["policy.pt: appears more than once"]


def test_a_submission_without_hashes_leaves_files_unverifiable(report_factory, tmp_path):
    release = submitted_release(report_factory, tmp_path)  # box: a build record without a real hash; cup: nothing
    package = tmp_path / "plain.tar.gz"
    pack_submission(release, package)
    files = archive(tmp_path / "a.tar.gz", {"policy.pt": POLICY})
    assert by_check(check_artifacts(files, package, tmp_path / "check"))["coverage"] == "warn"
    cases, report = statuses(tmp_path / "check")
    assert cases == {"box": {"checkpoint": "missing"}, "cup": {"checkpoint": "unverifiable"}}

    (tmp_path / "rollouts/shared/box/run.json").write_text(json.dumps(
        {"task_id": "box", "binding": {"controller": {"sha256": digest(POLICY)}}}))
    conflicting = tmp_path / "conflicting.tar.gz"
    pack_submission(release, conflicting)
    assert by_check(check_artifacts(files, conflicting, tmp_path / "conflict"))["coverage"] == "fail"
    assert statuses(tmp_path / "conflict")[0]["box"] == {"checkpoint": "mismatched"}
