"""Wall-clock resources: method build stages timed from outside, and the controller's share of each run.

`time-stage` runs one documented build command (a method's preparation or training) in the foreground
and appends one line to a per-case JSONL record. A build that serves several cases at once (one policy trained
on a group of tasks) is timed once into a shared record whose stages list those cases (`--cases`); each case
links it at declaration. The summary reads the records through the evaluation set, ties them to the evaluated
checkpoint by hash when both record one, and reports the per-sequence times beside the controller time the
evaluator measured; a shared part appears in every case it serves, flagged, and counts once in group totals.

The efficiency metric `synthesis_time_ratio` is the successful build time (preparation and training, CPU and
GPU stages; failed attempts and evaluation rollouts excluded) per second of human input. A shared stage is
split among the cases it serves in proportion to their human duration. A failed run that a successful run
resumed (`--continues`, e.g. training from the checkpoint an interrupted run saved) is part of the build, not a
failed attempt.

A command may report milestones: products it could have stopped at, such as each validated checkpoint. It appends
`{"name": ..., "artifact": path}` lines to the file named by `$H2R_BUILD_EVENTS`; `time-stage` stamps them with its
own clock and hashes the artifacts. `cut-build-record` then writes the record of a build that stops at one of them,
so one long run can yield several entries without being repeated to time each.
"""

from functools import lru_cache
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np

from h2r_io.files import sha256
from .conditions import PHYSICAL_MODES, condition_metadata
from .layout import utc_now

RECORD_FORMAT = "h2r-build-stage-v1"
STAGES = ("prepare", "train")
STATUSES = ("succeeded", "failed", "missing_artifact")
EVENTS_VARIABLE = "H2R_BUILD_EVENTS"
EVENTS_POLL_S = 0.2
ONLINE_FIELDS = ("controller_start_wait_s", "controller_step_wait_s", "control_steps", "physics_ticks")


def visible_gpus():
    """The GPUs this process may use, as nvidia-smi names them; None when they cannot be queried."""
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,name", "--format=csv,noheader"],
                                capture_output=True, text=True, timeout=30, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    gpus = [dict(zip(("index", "uuid", "name"), (value.strip() for value in line.split(",", 2))))
            for line in result.stdout.splitlines() if line.count(",") >= 2]
    selection = os.environ.get("CUDA_VISIBLE_DEVICES")
    if selection is None:
        return [{**gpu, "index": int(gpu["index"])} for gpu in gpus]
    chosen = []
    for item in (value.strip() for value in selection.split(",")):
        # CUDA accepts an index or a (prefix of a) UUID and ignores everything after an entry it cannot resolve.
        gpu = next((g for g in gpus if item == g["index"] or (item.startswith("GPU-") and g["uuid"].startswith(item))),
                   None)
        if gpu is None:
            break
        chosen.append({**gpu, "index": int(gpu["index"])})
    return chosen


def timing_host():
    """Hardware visible to the server, without host names or device identifiers."""
    try:
        cpu = next((line.partition(":")[2].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                    if line.startswith("model name")), None)
    except OSError:
        cpu = None
    gpus = visible_gpus()
    return {"cpu": cpu, "cpu_count": os.cpu_count(),
            "gpus": [gpu["name"] for gpu in gpus] if gpus is not None else None}


class _Milestones:
    """Collects the milestones a running command appends to its events file, stamped on arrival.

    A thread polls the file, so hashing an artifact delays neither the command nor its measured end. A line that is
    not a valid new milestone is reported and ignored: it must not cost a finished training its record."""

    def __init__(self, path, started):
        self.path, self.started, self.found = Path(path), started, []
        self._offset, self._finished = 0, threading.Event()
        self._thread = threading.Thread(target=self._watch, daemon=True)
        self._thread.start()

    def _watch(self):
        while not self._finished.wait(EVENTS_POLL_S):
            self._read()

    def _read(self, final=False):
        try:
            with self.path.open("rb") as stream:
                stream.seek(self._offset)
                data = stream.read()
        except OSError as error:
            if final:
                print(f"time-stage: cannot read the build events: {error}", file=sys.stderr, flush=True)
            return
        wall = time.monotonic() - self.started
        if not final:
            data = data[:data.rfind(b"\n") + 1]  # a line still being written waits for the next poll
        self._offset += len(data)
        for line in data.splitlines():
            if line.strip():
                try:
                    self._add(json.loads(line), wall)
                except (OSError, ValueError) as error:
                    print(f"time-stage: ignored build event {line[:200]!r}: {error}", file=sys.stderr, flush=True)

    def _add(self, event, wall):
        name, artifact = (event.get("name"), event.get("artifact")) if isinstance(event, dict) else (None, None)
        if not isinstance(name, str) or not name or not isinstance(artifact, str) or not artifact:
            raise ValueError("a milestone needs a name and an artifact path")
        if any(m["name"] == name for m in self.found):
            raise ValueError("this run already reported a milestone of that name")
        path = Path(artifact).resolve()
        self.found.append({"name": name, "wall_s": wall, "artifact": {"path": str(path), "sha256": sha256(path)}})

    def finish(self, wall):
        """The milestones of the ended command, whose measured duration is `wall`."""
        self._finished.set()
        self._thread.join()
        self._read(final=True)
        return [{**m, "wall_s": min(m["wall_s"], wall)} for m in self.found]


def run_stage(record, stage, command, *, artifact=None, cases=None, continues=False):
    """Run one build command in the foreground, append its record and return the shell exit status.

    `cases`: the case ids a shared build serves (one training run for a group of tasks); None for a build of
    one case. `continues`: the command resumes the run of this stage recorded before it."""
    record = Path(record).resolve()
    if stage not in STAGES:
        raise ValueError(f"stage must be one of {STAGES}")
    if not command:
        raise ValueError("No command to time")
    if cases is not None:
        _check_cases(cases)
    if record.exists():
        read_build_record(record)  # append only to a build record
    record.parent.mkdir(parents=True, exist_ok=True)
    entry = {"format": RECORD_FORMAT, "stage": stage, "command": [str(part) for part in command],
             "cwd": os.getcwd(), "host": {"hostname": socket.gethostname(), "cpu_count": os.cpu_count()},
             "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "visible_gpus": visible_gpus(),
             "started_at": utc_now().isoformat()}
    if cases is not None:
        entry["cases"] = list(cases)
    if continues:
        entry["continues"] = True
    handle, events = tempfile.mkstemp(prefix=f"{record.name}.events-", dir=record.parent)
    os.close(handle)
    started = time.monotonic()
    try:
        process = subprocess.Popen(entry["command"], env={**os.environ, EVENTS_VARIABLE: events})
    except OSError:
        os.unlink(events)
        raise
    milestones = _Milestones(events, started)

    def forward(signum, frame):
        process.send_signal(signum)

    # A terminal interrupt already reaches the command; a termination of this process is passed on to it.
    handlers = {signal.SIGINT: signal.SIG_IGN, signal.SIGTERM: forward, signal.SIGHUP: forward}
    previous = {number: signal.signal(number, handler) for number, handler in handlers.items()}
    try:
        returncode = process.wait()
    finally:
        for number, handler in previous.items():
            signal.signal(number, handler)
    entry.update(finished_at=utc_now().isoformat(), wall_s=time.monotonic() - started, returncode=returncode,
                 status="succeeded" if returncode == 0 else "failed")
    if reported := milestones.finish(entry["wall_s"]):
        entry["milestones"] = reported
    os.unlink(events)
    if artifact is not None:
        path = Path(artifact).resolve()
        digest = sha256(path) if returncode == 0 and path.is_file() else None
        entry["artifact"] = {"path": str(path), "sha256": digest}
        if returncode == 0 and digest is None:
            entry["status"] = "missing_artifact"
            print(f"time-stage: the command succeeded but did not produce {path}", file=sys.stderr, flush=True)
    with record.open("a") as stream:
        stream.write(json.dumps(entry, allow_nan=False) + "\n")
    if entry["status"] == "missing_artifact":
        return 1
    return 128 - returncode if returncode < 0 else returncode


def cut_build_record(record, output, *, stop_at, artifact):
    """Write to `output` the record of the build that stops training at milestone `stop_at` and delivers the
    artifact of milestone `artifact`, reported no later. Returns the cut training stage.

    Its time is the run's time up to the stop plus what the run spent after its last milestone (finishing up, which
    the shorter build also does). Runs of the stage before it are kept, so the failed runs it continued still count;
    later ones would not have happened. A run that failed after the stop yields a valid cut. Of a name reported by
    several runs, the latest counts: a resumed run replaces what it repeats."""
    record, output = Path(record).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    records = read_build_record(record)
    if any("cases" in r for r in records):
        raise ValueError(f"{record} holds shared stages, which cannot be cut")
    runs = [r for r in records if r["stage"] == "train"]

    def position(run, name):
        return next((i for i, m in enumerate(run.get("milestones", ())) if m["name"] == name), None)

    stop = next((i for i in reversed(range(len(runs))) if position(runs[i], stop_at) is not None), None)
    if stop is None:
        raise ValueError(f"{record} has no training milestone {stop_at!r}")
    run = runs[stop]
    milestones, end = run["milestones"], position(run, stop_at)
    delivered = position(run, artifact)
    if delivered is not None and delivered > end:
        raise ValueError(f"Milestone {artifact!r} was reported after the stop {stop_at!r}")
    if delivered is not None:
        product = milestones[delivered]["artifact"]
    else:
        product = next((runs[i]["milestones"][at]["artifact"] for i in _continued(runs, stop)
                        if (at := position(runs[i], artifact)) is not None), None)
        if product is None:
            raise ValueError(f"{record} has no milestone {artifact!r} up to the stop {stop_at!r}")
    entry = {key: value for key, value in run.items() if key != "milestones"}
    # started_at, finished_at and returncode still describe the whole run.
    entry.update(status="succeeded", artifact=product,
                 wall_s=milestones[end]["wall_s"] + run["wall_s"] - milestones[-1]["wall_s"],
                 cut={"stop_at": stop_at, "artifact": artifact, "run_wall_s": run["wall_s"],
                      "record_sha256": record_sha256(record)})
    kept = [entry if r is run else r for r in records
            if r["stage"] != "train" or any(r is earlier for earlier in runs[:stop + 1])]
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as stream:
        stream.writelines(json.dumps(r, allow_nan=False) + "\n" for r in kept)
    return entry


def _check_cases(cases):
    if (not isinstance(cases, (list, tuple)) or not cases or len(set(cases)) != len(cases)
            or not all(isinstance(c, str) and c for c in cases)):
        raise ValueError("cases must be a nonempty list of distinct case ids")


class _Cases(list):
    """The case ids of a shared stage, with set membership: one build may serve thousands of cases.

    Cached records share it; it is not to be modified."""

    def __init__(self, cases):
        super().__init__(cases)
        self._set = frozenset(cases)

    def __contains__(self, case):
        return case in self._set


def read_build_record(path):
    """Every stage record of one build, in the order they were appended.

    A summary reads a shared record once per case it serves; the parsed file is cached while it is unchanged.
    """
    path = Path(path)
    stat = path.stat()
    return [dict(record) for record in _parsed_build_record(str(path.resolve()), stat.st_mtime_ns, stat.st_size)]


def record_sha256(path):
    """sha256 of a build record file, cached while it is unchanged."""
    path = Path(path)
    stat = path.stat()
    return _record_sha256(str(path.resolve()), stat.st_mtime_ns, stat.st_size)


@lru_cache(maxsize=64)
def _record_sha256(path, mtime_ns, size):
    return sha256(path)


@lru_cache(maxsize=64)
def _parsed_build_record(path, mtime_ns, size):
    path = Path(path)
    records = []
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"{path}:{number} is not JSON") from error
        wall = value.get("wall_s") if isinstance(value, dict) else None
        artifact = value.get("artifact") if isinstance(value, dict) else None
        gpus = value.get("visible_gpus") if isinstance(value, dict) else None
        if (not isinstance(value, dict) or value.get("format") != RECORD_FORMAT or value.get("stage") not in STAGES
                or value.get("status") not in STATUSES or type(wall) not in (int, float) or not math.isfinite(wall)
                or wall < 0 or not isinstance(value.get("host"), dict)
                or not (artifact is None or isinstance(artifact, dict) and set(artifact) == {"path", "sha256"})
                or value.get("continues", False) not in (True, False)
                or not (gpus is None or isinstance(gpus, list) and all(isinstance(g, dict) and "name" in g
                                                                       for g in gpus))):
            raise ValueError(f"{path}:{number} is not an {RECORD_FORMAT} record")
        if "cases" in value:
            try:
                _check_cases(value["cases"])
            except ValueError as error:
                raise ValueError(f"{path}:{number}: {error}") from None
            value["cases"] = _Cases(value["cases"])
        if not _valid_milestones(value.get("milestones", [])) or not isinstance(value.get("cut", {}), dict):
            raise ValueError(f"{path}:{number} has invalid milestones or cut")
        records.append(value)
    return tuple(records)


def _valid_milestones(milestones):
    return isinstance(milestones, list) and all(
        isinstance(m, dict) and isinstance(m.get("name"), str) and type(m.get("wall_s")) in (int, float)
        and 0 <= m["wall_s"] < math.inf and isinstance(m.get("artifact"), dict)
        and set(m["artifact"]) == {"path", "sha256"} for m in milestones)


def _continued(runs, index):
    """The failed runs that run `index` of a stage continues, latest first: back along a chain of runs each
    resuming the one before it."""
    chain = []
    while runs[index].get("continues") and index > 0 and runs[index - 1]["status"] == "failed":
        index -= 1
        chain.append(index)
    return chain


def _counted(runs):
    """The runs of one stage in one record whose time is build time: the successful ones and the failed runs a
    successful run continued."""
    counted = set()
    for index, run in enumerate(runs):
        if run["status"] == "succeeded":
            counted.update((index, *_continued(runs, index)))
    return [run for index, run in enumerate(runs) if index in counted]


def build_resources(path, checkpoint_sha256=None, *, shared=None, case_id=None, durations=None):
    """Per-stage wall time of one case's build, tied to the evaluated checkpoint when both record its hash.

    `shared`: a record of builds serving several cases; its stages listing `case_id` join this case's build.
    A stage may have runs in both records (e.g. a per-task preparation and a group-level packing step): its
    time is the sum, and `shared` gives that record's hash, case count and its part of the time.
    `durations`: human seconds of every case the shared record lists; each successful shared run is then split
    among its cases by duration, giving this case's `allocated_wall_s` and the build's `processing_s`."""
    own = read_build_record(path) if path is not None else []
    if path is not None and not own:
        raise ValueError(f"Build record has no stages: {path}")
    if any("cases" in r for r in own):
        raise ValueError(f"Build record {path} holds shared stages; link it as the shared build record")
    common, shared_info = [], {}
    if shared is not None:
        if case_id is None:
            raise ValueError("A shared build record needs the case id")
        common = [r for r in read_build_record(shared) if case_id in r.get("cases", ())]
        if not common:
            raise ValueError(f"Shared build record {shared} lists no stage for {case_id}")
        shared_info = {"record_sha256": record_sha256(shared), "n_cases": max(len(r["cases"]) for r in common)}
    records = own + common
    if not records:
        raise ValueError("No build record")

    if shared is not None and durations is not None:
        missing = sorted({c for r in common for c in r["cases"]} - set(durations))
        if missing:
            raise ValueError(f"No human duration for cases of shared build record {shared}: {', '.join(missing)}")

    def part(selected):
        """Summed build time of one record's runs of a stage (None if none succeeded), the failed attempts and the
        failed runs a successful run continued."""
        counted = _counted(selected)
        time = float(sum(r["wall_s"] for r in counted))
        return (time if counted else None, len(selected), len(selected) - len(counted),
                float(sum(r["wall_s"] for r in selected)) - time, sum(r["status"] != "succeeded" for r in counted))

    def allocated(selected):
        """This case's share of the counted shared runs, each split among its cases by human duration."""
        if durations is None:
            return None
        return float(sum(r["wall_s"] * durations[case_id] / sum(durations[c] for c in r["cases"])
                         for r in _counted(selected)))

    stages = {}
    for stage in STAGES:
        parts = [part(s) for s in ([r for r in own if r["stage"] == stage], [r for r in common if r["stage"] == stage])]
        present = [x for x in parts if x[1]]
        if not present:
            continue
        walls = [x[0] for x in present]
        stages[stage] = {"wall_s": None if None in walls else float(sum(walls)),
                         "n_runs": sum(x[1] for x in present), "n_failed": sum(x[2] for x in present),
                         "failed_wall_s": float(sum(x[3] for x in present)),
                         "n_continued": sum(x[4] for x in present)}
        cuts = [r["cut"] for r in own if r["stage"] == stage and "cut" in r]
        if cuts:  # The time is that of a longer run up to one of its milestones.
            stages[stage]["cut"] = cuts[-1]
        if parts[1][1]:
            stages[stage]["shared"] = {**shared_info, "wall_s": parts[1][0], "n_runs": parts[1][1],
                                       "n_failed": parts[1][2]}
            if durations is not None:
                stages[stage]["shared"]["allocated_wall_s"] = allocated(
                    [r for r in common if r["stage"] == stage])
    # Training produces the evaluated checkpoint; a preparation artifact is provenance only.
    trained = sorted((r for r in records if r["stage"] == "train" and r["status"] == "succeeded"
                      and r.get("artifact") and r["artifact"]["sha256"]), key=lambda r: str(r.get("started_at")))
    artifacts = [r["artifact"]["sha256"] for r in trained]
    verification = "unverified"
    if checkpoint_sha256 and artifacts:
        # Resumed training appends further stages; the latest product must be what was evaluated.
        if artifacts[-1] != checkpoint_sha256:
            raise ValueError(f"The latest training artifact in build record {path or shared} is not the evaluated "
                             "checkpoint")
        verification = "checkpoint_sha256"
    complete = all(stage["wall_s"] is not None for stage in stages.values())
    wall = float(sum(stage["wall_s"] for stage in stages.values())) if complete else None
    processing = None
    if complete and (shared is None or durations is not None):
        # This case's own runs in full; of a shared run, only its duration share.
        processing = wall + sum(stage["shared"]["allocated_wall_s"] - stage["shared"]["wall_s"]
                                for stage in stages.values() if "shared" in stage)
    return {"record_sha256": record_sha256(path) if path is not None else None, "verification": verification,
            "status": "complete" if complete else "incomplete", "stages": stages,
            "wall_s": wall, "processing_s": processing,
            "visible_gpus": sorted({gpu["name"] for r in records for gpu in r.get("visible_gpus") or []}),
            "hosts": sorted({str(r["host"].get("hostname")) for r in records})}


def artifact_hashes(run):
    """The hashes a controller reported for what it deployed (checkpoint, plan, archive)."""
    controller = (run.get("binding") or {}).get("controller")
    return {k: v for k, v in controller.items() if k.endswith("sha256")} if isinstance(controller, dict) else {}


def online_control_time(run, main_run, trace_path, *, main_path, seed=None):
    """Validate all waits, then exclude the first command and the ticks it actually drove."""
    if not isinstance(run, dict) or run.get("status") != "finished":
        raise ValueError("Timing run is unfinished")
    if seed is None:
        seed = main_run["seeds"][0]
    if (type(run.get("num_trajectories")) is not int or run["num_trajectories"] != 1
            or run.get("seeds") != [seed] or seed not in main_run["seeds"]):
        raise ValueError("Timing requires only the first declared seed")
    if run.get("mode") not in PHYSICAL_MODES or condition_metadata(run) != condition_metadata(main_run):
        raise ValueError("Timing run has a different evaluation condition")
    if run.get("dr_samples", {}).get(str(seed)) != main_run.get("dr_samples", {}).get(str(seed)):
        raise ValueError("Timing run has a different randomization sample")
    # v2 kept the controller's observation requirements in its first request.
    if main_run.get("format") == "h2r-rollout-v2":
        with (main_path / "events.jsonl").open() as events:
            start = json.loads(events.readline())
        if (start.get("type") != "start" or start.get("task_id") != main_run["task_id"]
                or start.get("binding") != main_run["binding"] or not isinstance(start.get("requirements"), dict)):
            raise ValueError("Invalid start request in the scored rollout")
        main_run = {**main_run, "requirements": start["requirements"]}
    for field in ("task_id", "simulator", "training_seed", "control_ticks", "requirements"):
        if run.get(field) != main_run.get(field):
            raise ValueError(f"Timing run differs in {field}")
    binding = run.get("binding") or {}
    main = main_run.get("binding") or {}
    if not binding.get("method") or binding["method"] != main.get("method"):
        raise ValueError("Timing run has a different method")
    hashes = artifact_hashes(run)
    if hashes != artifact_hashes(main_run) or (not hashes and binding.get("controller") != main.get("controller")):
        raise ValueError("Timing run has a different controller artifact")
    episodes = run.get("episodes") or {}
    key = f"seed-{seed}"
    if set(episodes) != {key} or not episodes[key] or episodes[key].get("seed") != seed:
        raise ValueError("Timing run needs one finished episode")
    result = episodes[key]
    steps, ticks = run.get("control_steps"), run.get("physics_ticks")
    wait, maximum = run.get("controller_step_wait_s"), run.get("controller_step_wait_max_s")
    if (any(type(n) is not int or n < 0 for n in (steps, ticks))
            or ticks != result.get("ended_tick") or ticks > main_run["end_tick"]
            or any(type(v) not in (int, float) or not 0 <= v < math.inf for v in (wait, maximum))
            or maximum > wait):
        raise ValueError("Invalid timing counters")
    if result.get("reason") in ("initial_collision", "invalid_initialization"):
        if steps or ticks or wait:
            raise ValueError("Rejected initialization cannot have control steps")
    elif not steps or not ticks or not wait or not maximum:
        raise ValueError("Timing episode did not execute")
    elif ticks > steps * run["control_ticks"]:
        raise ValueError("Executed duration exceeds the timing commands")
    host = run.get("host")
    if (not isinstance(host, dict) or set(host) != {"cpu", "cpu_count", "gpus"}
            or host["cpu"] is not None and not isinstance(host["cpu"], str)
            or host["cpu_count"] is not None and (type(host["cpu_count"]) is not int or host["cpu_count"] < 1)
            or host["gpus"] is not None and (not isinstance(host["gpus"], list)
                                             or not all(isinstance(gpu, str) for gpu in host["gpus"]))):
        raise ValueError("Invalid timing hardware")
    with np.load(trace_path) as trace:
        waits = trace["wait_s"]
    if (waits.shape != (steps,) or waits.dtype != np.float32 or (waits < 0).any()
            or not np.isclose(waits.sum(dtype=float), wait, atol=0, rtol=1e-6)
            or not np.isclose(waits.max(initial=0), maximum, atol=0, rtol=1e-6)):
        raise ValueError("Wait trace differs from run.json")
    remaining = waits[1:]
    first_ticks = min(ticks, run["control_ticks"])
    return {"first_step_wait_s": float(waits[0]) if steps else None,
            "wait_s": float(remaining.sum(dtype=float)), "simulated_s": (ticks - first_ticks) * run["dt_s"],
            "control_steps": len(remaining), "step_max_s": float(remaining.max(initial=0)), "host": host}


def online_efficiency(resources):
    """Pool waits and executed seconds only with complete timing coverage."""
    timed = [r["online_control_time"] for r in resources if r.get("online_control_time")]
    if any("first_step_wait_s" not in t for t in timed):
        raise ValueError("Recompute timing summaries from raw waits to exclude the first command")
    executed = [t for t in timed if t["simulated_s"] > 0]
    first_only = sum(t["first_step_wait_s"] is not None and not t["simulated_s"] for t in timed)
    wait = sum(t["wait_s"] for t in executed)
    simulated = sum(t["simulated_s"] for t in executed)
    if not timed:
        status = "not_timed"
    elif len(timed) != len(resources):
        status = "incomplete_coverage"
    elif simulated:
        status = "valid"
    else:
        status = "first_step_only" if first_only else "not_executed"
    return {"mean": wait / simulated if status == "valid" else None, "std": None,
            "unit": "s/s", "direction": "lower", "population": "executed", "status": status,
            "wait_s": wait, "simulated_s": simulated, "n_sequences": len(resources),
            "n_timed": len(timed), "n_excluded_first_step_only": first_only,
            "n_excluded_not_executed": len(timed) - len(executed) - first_only}


def online_resources(run):
    """The controller's share of one evaluation run; None when the run did not record it."""
    if not run or any(type(run.get(key)) not in (int, float) for key in ONLINE_FIELDS):
        return None
    steps, simulated = run["control_steps"], run["physics_ticks"] * run["dt_s"]
    wait = run["controller_step_wait_s"]
    return {"controller_start_wait_s": run["controller_start_wait_s"], "controller_step_wait_s": wait,
            "control_steps": steps, "simulated_s": simulated, "n_episodes": run.get("num_trajectories"),
            "controller_step_ms": 1000 * wait / steps if steps else None,
            "controller_s_per_simulated_s": wait / simulated if simulated else None}


def sequence_resources(sources):
    """One case of one group: its build once, and the controller time of all its runs together."""
    builds = {json.dumps(b, sort_keys=True): b for b in ((s.get("resources") or {}).get("build") for s in sources) if b}
    if len(builds) > 1:
        raise ValueError("Different build records for one case require separate comparison groups")
    humans = {(s.get("resources") or {}).get("human_s") for s in sources}
    if len(humans) > 1:
        raise ValueError("Runs of one case record different human durations")
    online = [o for o in ((s.get("resources") or {}).get("online") for s in sources) if o]
    combined = None
    if online:
        wait, steps = sum(o["controller_step_wait_s"] for o in online), sum(o["control_steps"] for o in online)
        simulated = sum(o["simulated_s"] for o in online)
        combined = {"n_runs": len(online), "controller_start_wait_s": float(np.mean([o["controller_start_wait_s"]
                                                                                    for o in online])),
                    "controller_step_wait_s": wait, "control_steps": steps, "simulated_s": simulated,
                    "controller_step_ms": 1000 * wait / steps if steps else None,
                    "controller_s_per_simulated_s": wait / simulated if simulated else None}
    timings = [t for s in sources if (t := (s.get("resources") or {}).get("online_control_time"))]
    if len(timings) > 1:
        raise ValueError("Multiple timing runs for one case require separate comparison groups")
    return {"build": next(iter(builds.values()), None), "online": combined, "human_s": humans.pop() if humans else None,
            "online_control_time": timings[0] if timings else None}


def efficiency(resources):
    """`synthesis_time_ratio` over cases: their build time per second of their human input, pooled.

    `resources`: the sequence resources of every declared case. Two kinds of case are left out of both sums and
    counted apart, so the value is the cost of the cases the method actually deployed: an incomplete build (a
    stage that never succeeded, so no deployable product) and a case whose `executed` is False (every evaluated
    trajectory was rejected at initialization, so the product never ran). A counted case without a build record
    leaves the value unrecorded or its coverage incomplete."""
    resources = list(resources)
    builds = [r.get("build") for r in resources]
    recorded = sum(b is not None for b in builds)
    failed = [b is not None and b.get("status") != "complete" for b in builds]
    idle = [not f and r.get("executed") is False for r, f in zip(resources, failed)]
    counted = [r for r, f, i in zip(resources, failed, idle) if not f and not i]
    processing = [(r.get("build") or {}).get("processing_s") for r in counted]
    human = [r.get("human_s") for r in counted]
    valid = bool(counted) and all(p is not None and h for p, h in zip(processing, human))
    total, seconds = (float(sum(processing)), float(sum(human))) if valid else (None, None)
    if valid:
        status = "valid"
    elif not counted:
        status = "incomplete_build" if any(failed) else "not_executed" if any(idle) else "unrecorded"
    else:
        status = "incomplete_coverage" if any(r.get("build") for r in counted) else "unrecorded"
    return {"mean": total / seconds if valid else None, "std": None, "unit": "s/s", "direction": "lower",
            "population": "all_input", "status": status, "processing_s": total, "human_s": seconds,
            "n_sequences": len(resources), "n_recorded": recorded, "n_counted": len(counted),
            "n_excluded_incomplete_build": sum(failed), "n_excluded_not_executed": sum(idle),
            "n_valid": sum(p is not None and bool(h) for p, h in zip(processing, human))}


def describe(values, *, total=True, shared=None):
    """Statistics over sequences. shared[i]: (record hash, time) of the shared part of value i, or None; the
    total counts each shared part once (the statistics still describe what each case cost)."""
    values = list(values)
    shared = list(shared) if shared is not None else [None] * len(values)
    pairs = [(float(v), s) for v, s in zip(values, shared) if v is not None]
    if not pairs:
        return None
    values = [v for v, _ in pairs]
    result = {"mean": float(np.mean(values)), "median": float(np.median(values)), "min": min(values),
              "max": max(values), "n_sequences": len(values)}
    if not total:
        return result
    once = {s[0]: s[1] for _, s in pairs if s is not None}
    out = {"total": float(sum(v - (s[1] if s else 0.0) for v, s in pairs) + sum(once.values())), **result}
    if once:
        out["n_shared_sequences"] = sum(s is not None for _, s in pairs)
        out["n_shared_builds"] = len(once)
    return out


def _shared_part(build, stage):
    shared = build["stages"][stage].get("shared")
    return (shared["record_sha256"], shared["wall_s"] or 0.0) if shared else None


def group_resources(sequences):
    """Per-sequence statistics over the cases of one group; unrecorded cases only reduce the counts."""
    builds = [s["resources"]["build"] for s in sequences if s["resources"]["build"]]
    online = [s["resources"]["online"] for s in sequences if s["resources"]["online"]]
    stages = {stage: describe([b["stages"][stage]["wall_s"] for b in builds if stage in b["stages"]],
                              shared=[_shared_part(b, stage) for b in builds if stage in b["stages"]])
              for stage in STAGES}
    # Whole builds: per case its own time, plus every shared part once.
    complete = [b for b in builds if b["wall_s"] is not None]
    wall = describe(b["wall_s"] for b in builds)
    once = {(s[0], stage): s[1] for b in complete for stage in b["stages"] if (s := _shared_part(b, stage))}
    if once:
        wall["total"] = float(sum(b["wall_s"] - sum(s[1] for stage in b["stages"] if (s := _shared_part(b, stage)))
                                  for b in complete) + sum(once.values()))
    return {"n_sequences": len(sequences),
            "build": {"n_recorded": len(builds),
                      "n_verified": sum(b["verification"] == "checkpoint_sha256" for b in builds),
                      "n_complete": sum(b["status"] == "complete" for b in builds),
                      "stages": {stage: value for stage, value in stages.items() if value},
                      "wall_s": wall,
                      "visible_gpus": sorted({gpu for b in builds for gpu in b["visible_gpus"]})},
            "online": {"n_recorded": len(online),
                       "controller_step_ms": describe((o["controller_step_ms"] for o in online), total=False),
                       "controller_s_per_simulated_s": describe((o["controller_s_per_simulated_s"] for o in online),
                                                                total=False),
                       "controller_start_wait_s": describe((o["controller_start_wait_s"] for o in online),
                                                           total=False)}}


def main(arguments):
    import argparse

    parser = argparse.ArgumentParser(
        prog="h2r-bench time-stage",
        usage="%(prog)s --record PATH --stage {prepare,train} [--artifact PATH] [--continues] -- COMMAND ...",
        description="Run one method build command and append its wall-clock record. Exits with the command's status.")
    parser.add_argument("--record", type=Path, required=True, help="Per-case JSONL record, created or appended")
    parser.add_argument("--stage", choices=STAGES, required=True)
    parser.add_argument("--artifact", type=Path,
                        help="File the command must produce, hashed after success (the checkpoint for training)")
    parser.add_argument("--continues", action="store_true",
                        help="The command resumes the run of this stage recorded before it (e.g. training from the "
                        "checkpoint an interrupted run saved); if it succeeds, the interrupted run counts as build "
                        "time")
    parser.add_argument("--cases", nargs="+", help="Case ids one shared build serves (e.g. one policy for a group of "
                        "tasks); the record is then linked per case with declare-evaluation --shared-build-record")
    split = arguments.index("--") if "--" in arguments else len(arguments)
    args = parser.parse_args(arguments[:split])  # Prints the help for --help.
    if split == len(arguments):
        parser.error("separate the timed command with --")
    command = arguments[split + 1:]
    if not command:
        parser.error("no command after --")
    try:
        status = run_stage(args.record, args.stage, command, artifact=args.artifact, cases=args.cases,
                           continues=args.continues)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if status:
        raise SystemExit(status)
