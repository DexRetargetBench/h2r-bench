"""`evaluate-suite`: declare a method on every case of a suite, run the cases in parallel, summarize.

Each case runs as before: its own `evaluate-server` process, one socket, one rollout. This module only
starts the servers, `jobs` at a time, and for each one either a controller command or nothing: a
long-running controller may instead connect to every socket that appears in `socket_dir`.
"""

import itertools
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .cli import summary_line
from .declaration import case_name, declare_suite, resume_entries, suite_cases
from .layout import batch_path, resolve_output

# Library thread pools default to every core; with many servers at once that oversubscribes the machine.
# A server's CPU threads are UniSim's own (`workers`).
THREAD_POOLS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


def _kill(process):
    """End a process started in its own session, with everything it started."""
    if process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    process.wait()


def _recorded(run):
    """The run.json of a rollout; empty when the run did not get that far."""
    return json.loads((run / "run.json").read_text()) if (run / "run.json").is_file() else {}


def _run_case(case, run, socket_path, *, batch, server_args, controller_command, method, timeout_s, stop):
    """Run the server of one case and its controller command.

    The case ends when its processes exit, after `timeout_s`, or when `stop` is set; what still runs then is
    killed. Returns the status line of the run and whether every seed reached the task end.
    """
    spec = batch / "inputs/metric-specs" / case_name(case.case_id)
    command = [sys.executable, "-m", "h2r_bench.cli", "evaluate-server", f"task={case.task}", f"spec={spec}",
               f"socket={socket_path}", f"batch={batch}", f"name={run}", *server_args]
    deadline = None if timeout_s is None else time.monotonic() + timeout_s
    processes, problems = [], []

    def start(command, log, **options):
        with open(batch / "logs" / f"{run}-{log}.log", "w") as stream:
            processes.append(subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stream,
                                              stderr=subprocess.STDOUT, start_new_session=True, **options))
        return processes[-1]

    def cut_short():
        return stop.is_set() or (deadline is not None and time.monotonic() > deadline)

    def wait(process, name):
        while not cut_short():
            try:
                if process.wait(timeout=0.2):
                    problems.append(f"{name} exit {process.returncode}")
                return
            except subprocess.TimeoutExpired:
                pass

    socket_path.unlink(missing_ok=True)
    try:
        server = start(command, "server", env={**dict.fromkeys(THREAD_POOLS, "1"), **os.environ})
        if controller_command:
            while not socket_path.exists() and server.poll() is None and not cut_short():
                time.sleep(0.1)
            if socket_path.exists():
                for key, value in (("{socket}", socket_path), ("{case_id}", case.case_id), ("{method}", method),
                                   ("{task}", case.task)):
                    controller_command = controller_command.replace(key, shlex.quote(str(value)))
                wait(start(controller_command, "controller", shell=True), "controller")
        wait(server, "server")
        if any(process.poll() is None for process in processes):
            problems.append("stopped" if stop.is_set() else f"timed out after {timeout_s:g} s")
    finally:
        for process in processes:
            _kill(process)
        socket_path.unlink(missing_ok=True)
    recorded = _recorded(batch / "rollouts" / run)
    complete = bool(recorded) and not problems and all(r and r["complete"] for r in recorded["episodes"].values())
    return "; ".join([summary_line(recorded) if recorded else "no run", *problems]), complete


def evaluate_suite(batch, suite, *, method, backend="mujoco", mode="sim", seeds=tuple(range(10)), training_seed=None,
                   training_backend=None, overrides=(), server_options=(), jobs=1, workers=None, socket_dir=None,
                   controller_command=None, case_timeout_s=None, resume=False, timing=False, summarize=True, case_ids=None,
                   robot=None, log=print, **declaration):
    """Evaluate one method on every case of `suite` in `batch` and return the report directory (or None).

    The cases are declared first (all of them, so that a case that fails still counts); `declaration` holds
    further options of `declare_suite` (build records, variant, group prefix). `resume` instead continues a
    declared evaluation: every case must be declared already, a case whose rollout finished is skipped
    (whatever its result), and a rollout whose server did not finish (interrupted or killed) is removed and
    run again. With `timing`, run the first seed separately, one case at a time, before the scored cases.
    `server_options` are further evaluate-server settings that are not part of the condition
    (for example `timeout_s=300` or `contact_sensing.include_robot_robot=true`). `workers` caps the CPU
    threads of each server. `controller_command` is run once per rollout after its socket is ready, with
    {socket}, {case_id}, {method} and {task} replaced; without it the sockets wait in `socket_dir` for a
    controller that serves the directory. `case_timeout_s` ends a case, its server and controller command,
    that takes longer. `robot` evaluates only the cases of one robot of the suite, `case_ids` only those cases
    (a trial or a subset); the summary then covers only them.
    """
    batch = batch_path(batch)
    cases = suite_cases(suite, case_ids, robot)
    if controller_command is not None and "{socket}" not in controller_command:
        raise ValueError("The controller command must contain {socket}")
    runs = [f"{method}-{case_name(case.case_id)}-{mode}" for case in cases]
    if resume:
        entries = resume_entries(batch, runs, timing=timing)
    else:
        entries = declare_suite(batch, suite, case_ids=case_ids, robot=robot, method=method, backend=backend, modes=[mode],
                                seeds=list(seeds), timing=timing, training_seed=training_seed,
                                training_backend=training_backend, overrides=list(overrides), **declaration)
        log(f"Declared {len(cases)} cases of {suite} for {method} ({mode}, {backend}, seeds {list(seeds)})")

    def pending(timed):
        todo = []
        removed = 0
        for index, (case, run, entry) in enumerate(zip(cases, runs, entries)):
            if timed:
                run += "-timing"
            path = batch / "rollouts" / run
            if resume and path.exists() and _recorded(path).get("status") != "finished":
                shutil.rmtree(path)
                removed += 1
            if not path.exists():
                todo.append((index, case, run, entry["seeds"][:1] if timed else entry["seeds"]))
        if resume:
            phase = "timing" if timed else "main"
            log(f"Resuming {phase}: {len(cases) - len(todo)} of {len(cases)} cases have a finished rollout"
                + (f"; removed {removed} unfinished rollouts to run them again" if removed else ""))
        return todo

    timings = pending(True) if timing else []
    main = pending(False)
    total = len(timings) + len(main)
    created = None if socket_dir else tempfile.TemporaryDirectory(prefix="h2r-sockets-")
    socket_dir = Path(socket_dir or created.name)
    socket_dir.mkdir(parents=True, exist_ok=True)
    if len(str(socket_dir / "00000.sock")) > 100:
        raise ValueError(f"Socket directory path too long for a Unix socket: {socket_dir}")
    (batch / "logs").mkdir(exist_ok=True)
    server_args = [f"mode={mode}", f"backend={backend}",
                   "video.enabled=false", *overrides, *server_options]
    if workers:
        server_args.append(f"workers={workers}")
    if timings:
        log(f"Timing {len(timings)} cases one at a time before scored runs")
    log(f"Sockets in {socket_dir}; up to {jobs} scored cases at a time")
    lock, stop, progress, incomplete = threading.Lock(), threading.Event(), itertools.count(1), []
    started = time.monotonic()

    def one(item):
        index, case, run, run_seeds = item
        if stop.is_set():
            return
        args = [*server_args, "seeds=[" + ",".join(map(str, run_seeds)) + "]"]
        for key, option in (("training_seed", training_seed), ("training_backend", training_backend)):
            value = entries[index].get(key) if option is None else option
            if value is not None:
                args.append(f"{key}={value}")
        began = time.monotonic()
        status, complete = _run_case(case, run, socket_dir / f"{index:05d}.sock", batch=batch,
                                     server_args=args, controller_command=controller_command, method=method,
                                     timeout_s=case_timeout_s, stop=stop)
        with lock:
            if not complete:
                incomplete.append(case.case_id)
            phase = "timing " if run.endswith("-timing") else ""
            log(f"[{next(progress)}/{total}] {phase}{case.case_id}: {status} "
                f"({time.monotonic() - began:.1f} s, {time.monotonic() - started:.0f} s elapsed)")

    pool = ThreadPoolExecutor(max_workers=jobs)
    try:
        for item in timings:
            one(item)
        for _ in pool.map(one, main):
            pass
    except BaseException:
        stop.set()  # The running cases kill their processes; the queued ones do not start.
        raise
    finally:
        pool.shutdown(cancel_futures=True)
        if created is not None:
            created.cleanup()
    if incomplete:
        log(f"{len(set(incomplete))} cases have episodes that did not reach the task end (failures, or errors: "
            f"see {batch / 'logs'})")
    if not summarize:
        return None
    import h2r_io

    from ..suite import suite_split
    from .aggregate import summarize_set

    # A suite with a train/test split reports its train and test cases as separate groups.
    split_suite = suite if suite_split(h2r_io.load_suite(suite)) else None
    return summarize_set(batch / "evaluation_set.json", resolve_output(None, batch, "reports", None),
                         split_suite=split_suite)
