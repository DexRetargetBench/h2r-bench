"""Deployment artifacts of a leaderboard submission: the files its controller loads, checked against its records.

An artifact archive is a tar file whose root is the controller's `/artifacts` directory; the method chooses the
layout inside. `check_artifacts` ties it to one submission package, identified by its sha256, without executing or
extracting the archive: it hashes every regular file and rejects absolute or parent paths, links, special files and
duplicate paths. Files are matched by digest, so one file may serve many cases.

For each evaluated cell of the package, the expected files are the deployed product (the controller binding's
`sha256` and the latest successful `train` artifact of its build records) and the reference (the binding's
`reference_sha256` and the latest successful `prepare` artifact). A file is verified when the archive holds its
digest, missing when it does not, mismatched when the binding and the build record disagree or the archive holds a
file of the recorded name under `<case_id>/` with another digest, and unverifiable when nothing recorded its hash.
Only the package's metadata is unpacked; the controller re-run, not this check, shows whether the files deploy.
"""

import hashlib
import json
from pathlib import Path, PurePosixPath
import tarfile

from h2r_io.files import write_json

from .conditions import METHOD_SIM
from .layout import bench_source, utc_now
from .resources import read_build_record
from .submission import FORMAT, MANIFEST, cell_sources, fetch, sha256

REPORT = "artifacts.json"
METADATA_SUFFIXES = (".npz", ".gz", ".mp4")  # rollout frames, episode files and videos: not read here
ORDER = ("mismatched", "missing", "unverifiable", "verified")


def index_archive(path):
    """(digest -> archive paths, unsafe entries) of a tar file, hashing its regular files without extracting them."""
    index, unsafe, seen, files = {}, [], {}, set()
    with tarfile.open(path, "r:*") as archive:
        for member in archive:
            name = member.name[2:] if member.name.startswith("./") else member.name
            parts = PurePosixPath(name).parts
            if not parts and member.isdir():  # the root itself, as `tar -C <dir> .` writes it
                continue
            if not parts or PurePosixPath(name).is_absolute() or ".." in parts or "\\" in name:
                unsafe.append(f"{member.name}: not a relative path inside the archive")
                continue
            name = PurePosixPath(*parts).as_posix()
            if not (member.isfile() or member.isdir()):
                unsafe.append(f"{name}: a link or special file")
                continue
            if name in seen and not (member.isdir() and seen[name] == "dir"):
                unsafe.append(f"{name}: appears more than once")
                continue
            seen[name] = "dir" if member.isdir() else "file"
            if member.isfile():
                files.add(name)
                digest = hashlib.sha256()
                source = archive.extractfile(member)
                for block in iter(lambda: source.read(1 << 20), b""):
                    digest.update(block)
                index.setdefault(digest.hexdigest(), []).append(name)
    for name in files:  # a file that is also a parent of another entry
        if any(parent.as_posix() in files for parent in PurePosixPath(name).parents):
            unsafe.append(f"{name}: below a path that is a file")
    return index, sorted(unsafe)


def unpack_metadata(package, output):
    """Unpack the files of a package that name its cells, runs and build records; return the manifest and the
    unpacked files whose sha256 differs from it."""
    with tarfile.open(package, "r:gz") as archive:
        members = [m for m in archive.getmembers() if not m.name.endswith(METADATA_SUFFIXES)]
        archive.extractall(output, members=members, filter="data")
    manifest = json.loads((output / MANIFEST).read_text())
    if manifest.get("format") != FORMAT:
        raise ValueError(f"Not an {FORMAT} package")
    listed = manifest["files"]
    unpacked = [p.relative_to(output).as_posix() for p in output.rglob("*") if p.is_file()]
    wrong = sorted(n for n in unpacked if n != MANIFEST and (n not in listed or sha256(output / n) != listed[n]))
    return manifest, wrong


def latest_artifact(records, stage):
    """The artifact of the latest successful run of a stage, as build_resources orders them; None without one."""
    runs = sorted((r for r in records if r["stage"] == stage and r["status"] == "succeeded" and r.get("artifact")),
                  key=lambda r: str(r.get("started_at")))
    return runs[-1]["artifact"] if runs else None


def cell_records(cell):
    """The build record stages of one cell: its own record and the stages of a shared record listing its case."""
    records = []
    for key in ("build_record", "shared_build_record"):
        if cell["entry"].get(key):
            path = (cell["manifest"].parent / cell["entry"][key]).resolve()
            records += [r for r in read_build_record(path) if key == "build_record" or cell["record"]["case_id"]
                        in r.get("cases", ())]
    return records


def expected_files(cell):
    """The files one cell's controller deployed, by role: the binding's hash, the build record's hash and a name."""
    run = json.loads((cell["run"] / "run.json").read_text())
    controller = (run.get("binding") or {}).get("controller")
    controller = controller if isinstance(controller, dict) else {}
    records = cell_records(cell)
    roles = []
    for role, key, stage in (("checkpoint", "sha256", "train"), ("reference", "reference_sha256", "prepare")):
        artifact = latest_artifact(records, stage)
        name = (artifact or {}).get("path") or (Path(str(controller["checkpoint"])).name
                                                 if role == "checkpoint" and controller.get("checkpoint") else None)
        binding, record = controller.get(key), (artifact or {}).get("sha256")
        if role == "checkpoint" or binding or artifact:
            roles.append({"role": role, "name": name, "binding_sha256": binding, "record_sha256": record})
    return roles


def match(case_id, expected, index, names):
    """The status of one expected file against the archive index (`names`: archive path -> digest)."""
    hashes = {h for h in (expected["binding_sha256"], expected["record_sha256"]) if h}
    paths = sorted(p for h in hashes for p in index.get(h, []))
    if not hashes:
        return {"status": "unverifiable", "paths": [], "detail": "no recorded sha256"}
    if len(hashes) > 1:
        return {"status": "mismatched", "paths": paths,
                "detail": "the controller binding and the build record name different files"}
    if paths:
        return {"status": "verified", "paths": paths, "detail": None}
    named = sorted(p for p in names if expected["name"] and p.startswith(case_id + "/")
                   and PurePosixPath(p).name == expected["name"])
    if named:
        return {"status": "mismatched", "paths": named, "detail": "another sha256 than recorded"}
    return {"status": "missing", "paths": [], "detail": None}


def check_artifacts(artifacts, submission, output, *, submission_sha256=None, artifacts_sha256=None):
    """Check an artifact archive against a submission package; write `<output>/artifacts.json` and return the
    list of check results. The expected digests, when given, must match the files."""
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"{output} exists; choose a new --output")
    output.mkdir(parents=True)
    results = []

    def note(check, status, detail):
        results.append({"check": check, "status": status, "detail": detail})

    def finish(**fields):
        write_json(output / REPORT, {"format": "h2r-artifact-check-v1", "checked_at": utc_now().isoformat(),
                                     "bench": bench_source(), **fields, "results": results})
        return results

    package = fetch(submission)
    package_digest = sha256(package)
    manifest, wrong = unpack_metadata(package, output / "submission")
    if submission_sha256 and submission_sha256 != package_digest:
        note("submission", "fail", f"the package's sha256 {package_digest} is not the given {submission_sha256}")
    elif wrong:
        note("submission", "fail", f"{len(wrong)} files differ from {MANIFEST} (e.g. {wrong[0]})")
    else:
        note("submission", "pass", f"package sha256 {package_digest}")

    archive = fetch(artifacts)
    archive_digest = sha256(archive)
    sources = {"submission": {"source": str(submission), "sha256": package_digest},
               "artifacts": {"source": str(artifacts), "sha256": archive_digest}}
    try:
        index, unsafe = index_archive(archive)
    except tarfile.TarError:
        note("archive", "fail", "not a tar file; pack the directory with `tar czf <archive> -C <directory> .`")
        return finish(**sources)
    n_files = sum(len(paths) for paths in index.values())
    if artifacts_sha256 and artifacts_sha256 != archive_digest:
        note("archive", "fail", f"the archive's sha256 {archive_digest} is not the given {artifacts_sha256}")
    elif unsafe:
        note("archive", "fail", f"{len(unsafe)} unsafe entries: " + "; ".join(unsafe[:3]))
    else:
        note("archive", "pass", f"{n_files} files, sha256 {archive_digest}")
    if any(r["status"] == "fail" for r in results):
        return finish(**sources, unsafe=unsafe)

    _, _, cells = cell_sources(output / "submission" / manifest["release"])
    names = {p: h for h, paths in index.items() for p in paths}
    cases, used = [], set()
    for cell in cells:
        if cell["record"]["evaluation_mode"] == METHOD_SIM:
            continue
        case_id = cell["record"]["case_id"]
        files = []
        for expected in expected_files(cell):
            files.append({**expected, **match(case_id, expected, index, names)})
            used.update(h for h in (expected["binding_sha256"], expected["record_sha256"]) if h)
        status = min((f["status"] for f in files), key=ORDER.index)
        cases.append({"case_id": case_id, "evaluation_mode": cell["record"]["evaluation_mode"],
                      "training_seed": cell["record"]["training_seed"], "status": status, "files": files})
    unmatched = sorted(p for p, h in names.items() if h not in used)

    counts = {s: sum(f["status"] == s for c in cases for f in c["files"]) for s in ORDER}
    covered = sum(c["status"] == "verified" for c in cases)
    detail = (f"{covered} of {len(cases)} cells covered; files: " + ", ".join(f"{n} {s}" for s, n in counts.items())
              + f"; {len(unmatched)} archive files match no recorded hash")
    problems = [c for c in cases if c["status"] != "verified"]
    if problems:
        detail += "; e.g. " + ", ".join(f"{c['case_id']} {c['status']}" for c in problems[:3])
    note("coverage", "fail" if counts["mismatched"] else "warn" if problems else "pass", detail)
    return finish(**sources, cases=cases, unmatched=unmatched)
