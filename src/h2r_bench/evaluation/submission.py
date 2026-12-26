"""Leaderboard submission packages: one file holding a frozen release and the data its cells come from.

`pack_submission` collects the release directory, the reports its cells were taken from, the evaluation sets of their
batches, the rollouts of the cells and the build records of their entries. Rollouts leave out what scoring does not
read: observation logs, `physical.jsonl` once `physical.npz` holds the same frames, and rendered videos. Build records
keep only timing, GPU names and the artifact hash, not commands, paths or host names. Every file keeps its path
relative to the deepest directory common to all of them, so the release's relative references hold wherever the
package is unpacked. Metric specs and tasks are not packed: the checker rebuilds them from its own suite.
`submission.json` lists every file with its sha256.

`check_submission` unpacks a package and reports one result per check: the file list, the bench commit of every run,
completeness against the release and its suite version, the metric specs rebuilt from the local suite, the cells
re-scored from the rollouts, optionally a replay of every MuJoCo rollout from its recorded controller requests, and
the checkpoint verification of the build records. Re-scoring writes an ordinary report, which can fill a
leaderboard release.

A suite built on another machine has the same ids (they hash the recipe) but not the same bytes, so a metric spec
rebuilt here may differ from the submitter's in its last digits and, for some meshes, in its surface samples. The
specs are therefore compared by recipe (task, protocol, physics step), and re-scored episodes by tolerance; a
difference is reported, not failed: the leaderboard lists the re-scored report.
"""

from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tarfile
import tempfile

from h2r_io.files import write_json

from .conditions import METHOD_SIM
from .layout import bench_source, directory_name, utc_now
from .release import is_frozen, load_release, report_of, target_cells
from .reporting import EPISODES_FILE, SCORING_FILES, read_report
from .resources import online_control_time

FORMAT = "h2r-submission-v1"
MANIFEST = "submission.json"
OBSERVATION_LOGS = {"contact_observations.jsonl", "controller_observations.jsonl"}
BUILD_FIELDS = ("format", "stage", "status", "wall_s", "started_at", "finished_at", "returncode", "cases", "continues",
                "cut")
CHECK = "check"
RESCORE_RTOL = 1e-6  # as the demo and robot builders compare a rebuild with an earlier build (equivalence.py)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def run_files(run):
    """The files of a rollout that scoring, replay and the summary read."""
    run = Path(run)
    for path in sorted(p for p in run.rglob("*") if p.is_file()):
        relative = path.relative_to(run)
        if path.name in OBSERVATION_LOGS or path.suffix == ".mp4" or "video" in relative.parts[:-1] \
                or path.name == "video.json":
            continue
        if path.name == "physical.jsonl" and (path.parent / "physical.npz").is_file():
            continue
        yield path


def stripped_build_record(path):
    """A build record reduced to what the summary reads: no command, working directory or host name."""
    lines = []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        kept = {key: record[key] for key in BUILD_FIELDS if key in record}
        kept["host"] = {"cpu_count": (record.get("host") or {}).get("cpu_count")}
        kept["visible_gpus"] = [{"name": gpu["name"]} for gpu in record.get("visible_gpus") or []]
        if record.get("artifact"):
            kept["artifact"] = {"path": Path(record["artifact"]["path"]).name, "sha256": record["artifact"]["sha256"]}
        lines.append(json.dumps(kept) + "\n")
    return "".join(lines)


def cell_sources(release):
    """The release's cells with the report, batch and evaluation set entry each comes from."""
    path, spec, current = load_release(release)
    if not is_frozen(path):
        raise ValueError(f"Release {spec['name']} is not frozen")
    cells, manifests = [], {}
    for record in current.values():
        report = report_of(record, path).parent  # selections name the report's summary.json
        if report not in manifests:
            summary = json.loads((report / "summary.json").read_text())
            manifests[report] = (report / summary["source_manifest"]["path"]).resolve()
        manifest = manifests[report]
        if manifest not in manifests:  # the entries of an evaluation set by the run they declare
            by_run = {}
            for e in json.loads(manifest.read_text())["entries"]:
                by_run.setdefault((manifest.parent / e["run"]).resolve(), []).append(e)
            manifests[manifest] = by_run
        run = (path / record["run"]).resolve()
        entries = manifests[manifest].get(run, [])
        if len(entries) != 1:
            raise ValueError(f"The evaluation set {manifest} does not declare the run {run} exactly once")
        cells.append({"record": record, "report": report, "manifest": manifest, "run": run, "entry": entries[0]})
    return path, spec, cells


def _rebuild_spec(job):
    """The metric spec of one case from the suite, at the step its run was evaluated at: the task's nominal one
    unless the batch overrode physics_hz."""
    from .specification import prepare_spec
    from .task import load_task

    task, spec, metrics, dt = job
    nominal = load_task(task)[1]["dt_s"]
    prepare_spec(task, spec, metrics, physics_hz=None if abs(nominal - dt) < 1e-12 else 1 / dt)


def pack_submission(release, output):
    """Write the package of a frozen release to `output` (.tar.gz) and return its manifest."""
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    if not output.name.endswith(".tar.gz"):
        raise ValueError("The package is a .tar.gz file")
    path, spec, cells = cell_sources(release)
    files, generated = {}, {}  # packed path -> source file, or -> generated text
    for item in path.rglob("*"):
        if item.is_file():
            files[item] = item
    for cell in cells:
        files[cell["manifest"]] = cell["manifest"]
        for name in ("summary.json", EPISODES_FILE, "results.md"):
            if (cell["report"] / name).is_file():
                files[cell["report"] / name] = cell["report"] / name
        for item in run_files(cell["run"]):
            files[item] = item
        if cell["entry"].get("timing_run"):
            timing = (cell["manifest"].parent / cell["entry"]["timing_run"]).resolve()
            seed = cell["entry"]["seeds"][0]
            for item in (timing / "run.json", timing / "controller_wait.npz", timing / f"seed-{seed}/controls.npz"):
                if item.is_file():
                    files[item] = item
        for key in ("build_record", "shared_build_record"):
            if cell["entry"].get(key):
                record = (cell["manifest"].parent / cell["entry"][key]).resolve()
                if record not in generated:  # a shared record serves many cells
                    generated[record] = stripped_build_record(record)
    root = Path(os.path.commonpath([str(p.parent) for p in [*files, *generated]]))
    manifest = {"format": FORMAT, "created_at": utc_now().isoformat(), "bench": bench_source(),
                "release": os.path.relpath(path, root), "files": {}}
    with tempfile.TemporaryDirectory() as temporary:
        staged = Path(temporary)
        for target, text in generated.items():
            copy = staged / target.relative_to(root)
            copy.parent.mkdir(parents=True, exist_ok=True)
            copy.write_text(text)
            files[target] = copy
        with tarfile.open(output.with_name(output.name + ".partial"), "w:gz") as archive:
            for target in sorted(files):
                name = target.relative_to(root).as_posix()
                manifest["files"][name] = sha256(files[target])
                archive.add(files[target], arcname=name, recursive=False)
            text = staged / MANIFEST
            write_json(text, manifest)
            archive.add(text, arcname=MANIFEST)
    output.with_name(output.name + ".partial").replace(output)
    return manifest


def fetch(package):
    """A local package path; `hf://datasets/<owner>/<repo>[@<revision>]/<file>` is downloaded first."""
    text = str(package)
    if not text.startswith("hf://"):
        return Path(package)
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        raise ValueError("hf:// packages need huggingface_hub (install the bench's data extra), "
                         "or download the file first with `hf download`") from None
    kind, owner, repo, *rest = text[len("hf://"):].split("/")
    if kind != "datasets" or not rest:
        raise ValueError("Expected hf://datasets/<owner>/<repo>[@<revision>]/<file>")
    repo, _, revision = repo.partition("@")
    return Path(hf_hub_download(f"{owner}/{repo}", "/".join(rest), repo_type="dataset",
                                revision=revision.replace("%2F", "/") or None))


def unpack(package, output):
    with tarfile.open(package, "r:gz") as archive:
        archive.extractall(output, filter="data")
    manifest = json.loads((output / MANIFEST).read_text())
    if manifest.get("format") != FORMAT:
        raise ValueError(f"Not an {FORMAT} package")
    return manifest


def commit_status(commit):
    """Whether this bench checkout knows a commit and whether a remote branch contains it."""
    root = Path(__file__).resolve().parents[3]

    def git(*args):
        return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, check=False)

    if git("cat-file", "-e", f"{commit}^{{commit}}").returncode != 0:
        return "unknown"
    return "public" if git("branch", "-r", "--contains", commit).stdout.strip() else "local"


def episode_metrics(report, cells=None):
    """(method, mode, case, seed) -> metrics of every episode of a report, or only those of `cells` (`cell_key_of`)."""
    inputs = {source["id"]: source for source in report["inputs"]}
    result = {}
    for episode in report["episodes"]:
        source = inputs[episode["input_id"]]
        if cells is not None and cell_key_of(source) not in cells:
            continue
        key = (source["method"], source.get("evaluation_mode"), source["case_id"], episode["seed"])
        result[key] = episode["metrics"]
    return result


def spec_recipe_check(cells, sources, specs):
    """(status, detail) comparing the recipe of the spec each cell was scored with to the spec rebuilt here.

    `sources` maps (method, mode, case, training seed) to the submitted report's input; `specs` maps a case to the
    rebuilt metric_spec.json. Byte-identical specs are counted for information only.
    """
    other, identical = [], 0
    for cell in cells:
        record, spec = cell["record"], specs[cell["record"]["case_id"]]
        source = sources.get(cell_key_of(record)) or {}
        if (source.get("task_id") != spec["task_id"] or source.get("protocol_id") != spec["protocol_id"]
                or source.get("dt_s") is None or abs(source["dt_s"] - spec["dt_s"]) > 1e-12):
            other.append(record["case_id"])
        identical += source.get("spec_id") == spec["spec_id"]
    if other:
        return "fail", (f"{len(other)} cases scored with another task, protocol or physics step than the suite's: "
                        f"{', '.join(other[:3])}")
    return "pass", (f"{len(cells)} cells scored with the suite's task, protocol and physics step "
                    f"({identical} specs byte-identical with this machine's)")


def cell_key_of(source):
    return source["method"], source.get("evaluation_mode"), source["case_id"], source.get("training_seed")


def compare_episodes(original, new, rtol=RESCORE_RTOL):
    """Re-scored episodes against the submitted ones: counts, the largest relative difference per metric and the
    episodes whose success changed. A metric differs beyond tolerance when its status or any field other than the
    value differs, or the values differ by more than `rtol` relative to the submitted one."""
    import math

    result = {"missing": sorted(set(original) ^ set(new), key=str), "identical": 0, "within": 0, "beyond": 0,
              "largest": {}, "success_changed": 0}
    for key in (k for k in new if k in original):
        a, b = original[key], new[key]
        if a == b:
            result["identical"] += 1
            continue
        beyond = set(a) != set(b)
        for name in set(a) & set(b):
            x, y = a[name], b[name]
            if {k: v for k, v in x.items() if k != "value"} != {k: v for k, v in y.items() if k != "value"}:
                beyond = True
                continue
            u, v = x.get("value"), y.get("value")
            if u == v:
                continue
            if not all(isinstance(w, (int, float)) for w in (u, v)):
                beyond = True
                continue
            relative = abs(u - v) / max(abs(u), 1e-12)
            result["largest"][name] = max(result["largest"].get(name, 0.0), relative)
            beyond |= not math.isclose(u, v, rel_tol=rtol, abs_tol=1e-12)
        if any(a.get(n, {}).get("value") != b.get(n, {}).get("value") for n in set(a) | set(b) if "success_rate" in n):
            result["success_changed"] += 1
        result["beyond" if beyond else "within"] += 1
    return result


def rescoring_check(comparison, same_code, report):
    """(status, detail) of the re-scoring comparison."""
    c = comparison
    total = c["identical"] + c["within"] + c["beyond"]
    if c["missing"]:
        return "fail", (f"{len(c['missing'])} episodes are in only one of the submitted and re-scored reports "
                        f"(e.g. {c['missing'][0]}); report {report}")
    detail = (f"{total} episodes: {c['identical']} identical, {c['within']} more within {RESCORE_RTOL:g}, "
              f"{c['beyond']} beyond")
    if c["beyond"]:
        largest = sorted(c["largest"].items(), key=lambda item: -item[1])[:3]
        detail += " (largest relative differences: " + ", ".join(f"{n} {v:.2g}" for n, v in largest) + ")"
    detail += f"; {c['success_changed']} episodes with another success"
    if not same_code:
        detail += "; the submitted reports were scored with other scoring code than this bench"
    if c["beyond"] or c["success_changed"]:
        return "warn", detail + f"; the leaderboard lists the re-scored report {report}"
    return "pass", detail + f"; report {report}"


def same_arrays(a, b):
    """Whether two .npz files hold the same arrays, bit for bit."""
    import numpy as np

    with np.load(a) as x, np.load(b) as y:
        return set(x.files) == set(y.files) and all(
            x[k].dtype == y[k].dtype and x[k].shape == y[k].shape and np.array_equal(x[k], y[k], equal_nan=x[k].dtype.kind in "fc")
            for k in x.files)


def recorded_requests(run, semantics):
    """The controller requests of a run, in order: its start, then one step per control step.

    A run records the start's binding and requirements in run.json and each episode's initial pose and applied
    commands in `controls.npz`: no file for a rejected initial pose and NaN for a rejected command, both sent
    again as an invalid one. A run in the earlier format recorded the requests themselves in `events.jsonl`.
    `semantics` are the robot semantics of the run's task.
    """
    import h2r_io
    import numpy as np
    from h2r_io.arrays import read_arrays

    run = Path(run)
    if (run / "events.jsonl").is_file():
        with open(run / "events.jsonl") as events:
            yield from (json.loads(line) for line in events)
        return
    recorded = json.loads((run / "run.json").read_text())
    layout = h2r_io.joint_layout(semantics)

    def named(row):
        if not np.isfinite(row).all():
            return {}
        return {name: row[q].tolist() if q.stop - q.start > 1 else float(row[q.start]) for name, (q, _) in layout.items()}

    ids = [f"seed-{seed}" for seed in recorded["seeds"]]
    controls = {i: read_arrays(run / i / "controls.npz") for i in ids if (run / i / "controls.npz").is_file()}
    yield {"type": "start", "task_id": recorded["task_id"], "binding": recorded["binding"],
           "requirements": recorded["requirements"],
           "initial_robot": {i: named(controls[i]["initial"]) if i in controls else {} for i in ids}}
    commands = {i: dict(zip(c["tick"].tolist(), c["targets"])) for i, c in controls.items()}
    for tick in sorted({t for c in commands.values() for t in c}):
        yield {"type": "step", "commands": {i: {"tick": tick, "joint_targets": named(c[tick])}
                                            for i, c in commands.items() if tick in c}}


def replay_run(run, task, spec, output, *, timeout_s=600.0):
    """Re-run a MuJoCo rollout with the controller requests it recorded and compare its states.

    The server runs the bench's default condition on the run's seeds; the recorded requests
    (`recorded_requests`) are sent in order, each answered by the frames the recorded controller saw. Returns
    (difference, same_model): difference is None when every seed's `physical.npz` is identical, else what
    differs; same_model is whether the replay compiled the task to the model the run recorded
    (`compiled_sha256`), None when the replay did not record one.
    """
    difference = replay_difference(run, task, spec, output, timeout_s=timeout_s)
    replayed = Path(output) / "run.json"
    compiled = json.loads(replayed.read_text()).get("compiled_sha256") if replayed.is_file() else None
    recorded = json.loads((Path(run) / "run.json").read_text()).get("compiled_sha256")
    return difference, None if compiled is None or recorded is None else compiled == recorded


def replay_check(outcomes, skipped=0):
    """(status, detail) of the replays: `outcomes` are (case_id, difference, same_model) of `replay_run`.

    A rollout must replay bit for bit on the model it was made on. A suite built on another machine has the same
    task ids but may compile some tasks to a model that differs in the last digits, and contact makes such a
    difference grow; those rollouts are reported, not failed.
    """
    failures = [(case, why) for case, why, same in outcomes if why and same is not False]
    elsewhere = [case for case, why, same in outcomes if why and same is False]
    detail = (f"{len(outcomes) - len(failures) - len(elsewhere)} of {len(outcomes)} rollouts reproduced bit for bit "
              "from their recorded controller requests")
    if elsewhere:
        detail += (f"; {len(elsewhere)} differ on a task compiled to another model than the submitter's (a suite built "
                   f"on another machine differs in the last digits), not compared (e.g. {elsewhere[0]})")
    if failures:
        detail += "; " + "; ".join(f"{case}: {why}" for case, why in failures[:5])
    if skipped:
        detail += f"; {skipped} MJWarp rollouts not replayed"
    return ("fail" if failures else "warn" if elsewhere else "pass"), detail


def replay_difference(run, task, spec, output, *, timeout_s=600.0):
    """What differs when `run` is replayed into `output` (see `replay_run`), or None."""
    import sys
    import time

    from h2r_io.client import receive, send

    from .conditions import CONDITION_FIELDS
    from .task import load_task

    recorded = json.loads((run / "run.json").read_text())
    view = load_task(task)[1]
    nominal = view["dt_s"]
    overrides = [f"task={task}", f"spec={spec}", "mode=sim", "backend=mujoco", f"output={output}",
                 f"seeds=[{','.join(str(s) for s in recorded['seeds'])}]", "video.enabled=false",
                 f"training_seed={'null' if recorded.get('training_seed') is None else recorded['training_seed']}",
                 f"timeout_s={timeout_s}"]
    if abs(nominal - recorded["dt_s"]) > 1e-12:
        overrides.append(f"physics_hz={1 / recorded['dt_s']!r}")
    with tempfile.TemporaryDirectory(prefix="h2r-replay-") as sockets:
        socket_path = Path(sockets) / "replay.sock"
        server = subprocess.Popen([sys.executable, "-c", "from h2r_bench.cli import main; main()", "evaluate-server",
                                   *overrides, f"socket={socket_path}"],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        try:
            while not socket_path.exists():
                if server.poll() is not None:
                    return f"the server stopped: {server.stderr.read().strip().splitlines()[-1:]}"
                time.sleep(0.2)
            import socket
            with socket.socket(socket.AF_UNIX) as stream:
                stream.connect(str(socket_path))
                receive(stream)  # hello
                frames = None
                for request in recorded_requests(run, view["semantics"]):
                    if frames is not None and frames.get("done"):
                        return "the replay ended before the recorded requests"
                    send(stream, request)
                    frames = receive(stream)
                if frames is None or not frames.get("done"):
                    return "the recorded requests ended before the episodes"
        except (OSError, EOFError, ValueError) as error:
            return f"{type(error).__name__}: {error}"
        finally:
            try:
                server.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
    replayed = json.loads((output / "run.json").read_text())
    differing = [k for k in CONDITION_FIELDS if replayed.get(k) != recorded.get(k)]
    if differing:
        return f"the run was made under another condition ({', '.join(differing)})"
    seeds = [f"seed-{seed}" for seed in recorded["seeds"]
             if (run / f"seed-{seed}" / "physical.npz").is_file() or (output / f"seed-{seed}" / "physical.npz").is_file()]
    changed = [s for s in seeds if not ((run / s / "physical.npz").is_file() and (output / s / "physical.npz").is_file()
                                         and same_arrays(run / s / "physical.npz", output / s / "physical.npz"))]
    return f"states differ on {', '.join(changed)}" if changed else None


def timing_check(entries, root):
    """Check optional timing evidence, dropping invalid links from the entries before re-scoring."""
    from zipfile import BadZipFile
    from zlib import error as ZlibError

    checked = compared = identical = total = 0
    problems = []
    for entry in entries:
        path = entry.pop("timing_run", None)
        if entry.get("evaluation_mode") == METHOD_SIM:
            continue
        total += 1
        if not path:
            continue
        timing = Path(path)
        main = Path(entry["run"])
        seed = entry["seeds"][0]
        try:
            if not timing.is_relative_to(root) or timing == main:
                raise ValueError("Expected a separate timing run inside the package")
            if not timing.exists():
                continue
            data = online_control_time(json.loads((timing / "run.json").read_text()),
                                       json.loads((main / "run.json").read_text()),
                                       timing / "controller_wait.npz", main_path=main, seed=seed)
            controls = Path(f"seed-{seed}/controls.npz")
            if data["first_step_wait_s"] is not None and not (timing / controls).is_file():
                raise ValueError("Missing timing controls")
            if (timing / controls).is_file() and (main / controls).is_file():
                identical += same_arrays(timing / controls, main / controls)
                compared += 1
        except (OSError, ValueError, TypeError, KeyError, AttributeError, BadZipFile, ZlibError, EOFError) as error:
            problems.append(f"{entry['case_id']}: {error}")
            continue
        entry["timing_run"] = path
        checked += 1
    detail = f"{checked} of {total} cells timed, {identical} of {compared} compared controls identical"
    if problems:
        return "fail", f"{detail}, {len(problems)} invalid (e.g. {problems[0]})"
    return ("pass" if checked == total else "warn"), detail


def check_submission(package, suite, output, *, replay=False, workers=4):
    """Unpack `package` into `output` and check it against `suite`; return the list of check results.

    `replay` also re-runs every MuJoCo rollout from its recorded controller requests (`workers` at a time).
    """
    import h2r_io

    from .aggregate import summarize_set
    from .scoring import code_hashes
    from .specification import compose_config
    from ..suite import released_version
    from omegaconf import OmegaConf

    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    results = []

    def note(check, status, detail):
        results.append({"check": check, "status": status, "detail": detail})

    local = fetch(package)
    manifest = unpack(local, output)
    listed = set(manifest["files"])
    present = {p.relative_to(output).as_posix() for p in output.rglob("*") if p.is_file()} - {MANIFEST}
    wrong = sorted(name for name in listed & present if sha256(output / name) != manifest["files"][name])
    if listed != present or wrong:
        note("files", "fail", f"{len(listed - present)} missing, {len(present - listed)} unlisted, "
                              f"{len(wrong)} with another sha256")
    else:
        note("files", "pass", f"{len(listed)} files match {MANIFEST}")

    path, spec, cells = cell_sources(output / manifest["release"])
    work = output / CHECK
    work.mkdir()

    # Bench commit of every run.
    commits, problems = {}, {}
    for cell in cells:
        bench = json.loads((cell["run"] / "run.json").read_text()).get("bench")
        problem = ("no bench commit recorded" if not bench or not bench.get("commit") else
                   "the bench working tree had changes" if bench.get("dirty") is not False else None)
        if problem:
            problems.setdefault(problem, []).append(cell["record"]["case_id"])
        else:
            commits[bench["commit"]] = commits.get(bench["commit"], 0) + 1
    states = {commit: commit_status(commit) for commit in commits}
    if problems:
        note("bench commit", "fail", "; ".join(f"{len(cases)} runs: {problem} (e.g. {cases[0]})"
                                               for problem, cases in problems.items()))
    else:
        detail = ", ".join(f"{c[:12]} ({n} runs, {states[c]})" for c, n in commits.items())
        note("bench commit", "pass" if all(s == "public" for s in states.values()) else "warn",
             detail + ("" if all(s == "public" for s in states.values())
                       else "; 'local' or 'unknown' commits are not on a remote branch of this checkout"))

    # Completeness against the release and its suite version.
    loaded = h2r_io.load_suite(suite)
    try:
        version, problem = released_version(spec["suite"]["suite_id"],
                                            {case["case_id"]: case["task_id"] for case in spec["cases"]}), None
    except ValueError as error:
        problem = str(error)
    if problem:
        note("suite", "fail", problem)
    elif loaded.suite_id != spec["suite"]["suite_id"]:
        note("suite", "fail", f"The local suite {loaded.suite_id[:12]} is not the release's {spec['suite']['suite_id'][:12]}")
    else:
        note("suite", "pass", f"suite version {version}, robot {spec['robot_name']}")
    targets = [key for key in target_cells(spec) if key[0] != METHOD_SIM]
    filled = {(c["record"]["evaluation_mode"], c["record"]["case_id"], c["record"]["method"],
               c["record"]["training_seed"]) for c in cells}
    missing = [key for key in targets if key not in filled]
    seeds = {tuple(sorted(c["entry"]["seeds"])) for c in cells if c["record"]["evaluation_mode"] != METHOD_SIM}
    if seeds and seeds != {tuple(spec["evaluation_seeds"])}:
        note("cells", "fail", f"evaluation seeds {sorted(seeds)} differ from the release's {spec['evaluation_seeds']}")
    elif missing:
        note("cells", "warn", f"{len(missing)} of {len(targets)} evaluated cells are empty: listed, but not ranked")
    else:
        note("cells", "pass", f"all {len(targets)} evaluated cells filled, seeds {spec['evaluation_seeds']}")

    # Metric specs rebuilt from the local suite, and an evaluation set pointing at the unpacked runs.
    tasks = {case.case_id: case.task for case in loaded.cases}
    metrics = OmegaConf.to_container(compose_config().metrics, resolve=True)
    entries, specs = [], {}
    jobs = {}
    for cell in cells:
        case = cell["record"]["case_id"]
        if case not in specs:
            specs[case] = work / "metric-specs" / directory_name(case.replace("/", "-").replace("+", "_"))
            jobs[case] = (tasks[case], specs[case], metrics, cell["entry"]["dt_s"])
    # One spec per case, built in parallel: a suite may hold thousands of cases.
    with ProcessPoolExecutor(max_workers=max(1, min(os.cpu_count() or 1, len(jobs)))) as pool:
        list(pool.map(_rebuild_spec, jobs.values(), chunksize=8))
    for cell in cells:
        case = cell["record"]["case_id"]
        entry = {**cell["entry"], "task": str(tasks[case]), "spec": str(specs[case]), "run": str(cell["run"])}
        for key in ("build_record", "shared_build_record", "timing_run"):
            if entry.get(key):
                entry[key] = str((cell["manifest"].parent / cell["entry"][key]).resolve())
        entries.append(entry)
    note("timing", *timing_check(entries, output))
    # The submitted reports record what each cell was scored with.
    submitted = {cell["report"]: read_report(cell["report"] / "summary.json") for cell in cells}
    sources = {cell_key_of(source): source for summary in submitted.values() for source in summary["inputs"]}
    note("metric specs", *spec_recipe_check(
        cells, sources, {case: json.loads((d / "metric_spec.json").read_text()) for case, d in specs.items()}))
    evaluation_set = work / "evaluation_set.json"
    write_json(evaluation_set, {"format": "h2r-evaluation-set-v1", "created_at": utc_now().isoformat(),
                                "timezone": "UTC", "entries": entries, "excluded": []})

    # Re-score the cells and compare every episode with the reports the release took them from.
    rescored = summarize_set(evaluation_set, work / "report")
    report = read_report(rescored / "summary.json")
    # A report may hold more than the release, e.g. the other robot of its suite or another method of the batch.
    original, chosen = {}, {cell_key_of(cell["record"]) for cell in cells}
    scoring = set()
    for source in submitted.values():
        scoring.add(tuple((source.get("code_hashes") or {}).get(k) for k in SCORING_FILES))
        original.update(episode_metrics(source, chosen))
    current = tuple(code_hashes().get(k) for k in SCORING_FILES)
    note("re-scoring", *rescoring_check(compare_episodes(original, episode_metrics(report)), scoring == {current},
                                        rescored))

    if replay:
        from concurrent.futures import ThreadPoolExecutor

        runs = [(cell, entries[i]) for i, cell in enumerate(cells)]
        skipped = [cell for cell, _ in runs if cell["entry"]["simulator"] != "mujoco"]
        runs = [(cell, entry) for cell, entry in runs if cell["entry"]["simulator"] == "mujoco"]
        (work / "replay").mkdir()

        def one(item):
            cell, entry = item
            return (cell["record"]["case_id"], *replay_run(cell["run"], Path(entry["task"]), Path(entry["spec"]),
                                                           work / "replay" / cell["run"].name))

        with ThreadPoolExecutor(max(1, workers)) as pool:
            outcomes = list(pool.map(one, runs))
        note("replay", *replay_check(outcomes, len(skipped)))

    # Build records: the latest successful training artifact against the evaluated checkpoint.
    builds = [source["resources"]["build"] for source in report["inputs"] if source.get("evaluation_mode") != METHOD_SIM]
    verified = sum(1 for b in builds if b and b.get("verification") == "checkpoint_sha256")
    recorded = sum(1 for b in builds if b)
    cut = sum(1 for b in builds if b and any("cut" in stage for stage in b["stages"].values()))
    note("build records", "pass" if recorded == len(builds) else "warn",
         f"{recorded} of {len(builds)} cells have a build record; {verified} match the evaluated checkpoint"
         + (f"; {cut} take their time from a longer run, up to a milestone" if cut else ""))
    write_json(output / CHECK / "check.json", {"package": str(package), "package_sha256": sha256(local),
                                               "checked_at": utc_now().isoformat(), "bench": bench_source(),
                                               "results": results})
    return results
