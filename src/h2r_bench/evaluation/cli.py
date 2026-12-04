"""Hydra configuration for one sequence/checkpoint's evaluation trajectories."""

import math
from pathlib import Path
import sys

from omegaconf import OmegaConf

from ..config import config_directory
from ..hydra_cli import run_hydra
from .conditions import BACKENDS, PHYSICAL_MODES, SERVER_MODES, SIM2SIM, SIM2SIM_BACKEND
from .execution_config import (resolve_initialization, resolve_physics_hz, resolve_termination,
                               validate_seeds, validate_training_seed)
from .layout import resolve_output
from .contacts import resolve_contact_sensing
from .randomization import resolve_disturbance, resolve_dr
from .visualization.video_config import resolve_video_config, validate_appearance_choice


def resolve_config(cfg):
    value = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
    if set(value) != {"task", "mode", "backend", "workers", "dr", "training_seed", "training_backend", "num_trajectories", "seeds",
                      "socket", "output", "batch", "name", "spec", "timeout_s", "video", "contact_sensing", "record_hz",
                      "termination", "physics_hz", "initialization", "disturbance"}:
        raise ValueError("Unknown evaluate-server configuration field")
    value["initialization"] = resolve_initialization(value["initialization"])
    resolve_physics_hz(value["physics_hz"])
    value["contact_sensing"] = resolve_contact_sensing(value["contact_sensing"])
    value["termination"] = resolve_termination(value["termination"])
    count = value["num_trajectories"]
    if count is not None and (type(count) is not int or count <= 0):
        raise ValueError("num_trajectories must be a positive integer")
    seeds = value["seeds"]
    if seeds is None:
        seeds = list(range(10 if count is None else count))
    validate_seeds(seeds)
    if count is not None and len(seeds) != count:
        raise ValueError("seeds length must equal num_trajectories")
    value["num_trajectories"] = len(seeds)
    validate_training_seed(value["training_seed"])
    if value["training_backend"] is not None and (not isinstance(value["training_backend"], str) or not value["training_backend"]):
        raise ValueError("training_backend must be a nonempty string or null")
    value["video"] = resolve_video_config(value["video"])
    mode = value["mode"] or "sim"
    backends = SERVER_MODES.get(mode, ())
    backend = value["backend"] or (backends[0] if backends else None)
    if backend not in backends:
        raise ValueError(f"Unsupported evaluation mode/backend: {mode}/{backend}; evaluate-server runs mode "
                         f"{'|'.join(PHYSICAL_MODES)} on backend {'|'.join(BACKENDS)}, or the experimental "
                         f"{SIM2SIM} on {SIM2SIM_BACKEND}")
    value.update(mode=mode, backend=backend)
    if type(value["workers"]) is not int or value["workers"] < 0:
        raise ValueError("workers must be a nonnegative integer")
    value["dr"] = resolve_dr(value["dr"], mode, backend)
    value["disturbance"] = resolve_disturbance(value["disturbance"], mode)
    if type(value["record_hz"]) not in (int, float) or not 0 < value["record_hz"] < math.inf:
        raise ValueError("record_hz must be positive and finite")
    timeout = value["timeout_s"]
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout_s must be positive and finite")
    value["seeds"] = seeds
    value["output"] = str(resolve_output(value["output"], value["batch"], "rollouts", value["name"]))
    for key in ("task", "socket", "spec", "batch"):
        if value[key] is not None:
            value[key] = str(Path(value[key]).resolve())
    return value


def summary_line(run):
    """One line per run: how many seeds reached the end of the task, and why the others ended."""
    reasons = {}
    for result in run["episodes"].values():
        reason = result["reason"] if result else "not_run"
        reasons[reason] = reasons.get(reason, 0) + 1
    ended = ", ".join(f"{reason} {count}" for reason, count in sorted(reasons.items()))
    return f"{run['status']}: {len(run['seeds'])} seeds ({ended})"


def main(arguments):
    def run(cfg):
        from .declaration import declared_run
        from .server import serve

        validate_appearance_choice(cfg.video)
        value = resolve_config(cfg)
        declaration = None
        if value["batch"] is not None and value["name"] is not None:
            declaration = declared_run(value["batch"], value["name"])
        print(f"Evaluation output: {value['output']}", file=sys.stderr, flush=True)
        result = serve(Path(value["task"]), value["backend"], value["seeds"],
                       Path(value["output"]), Path(value["socket"]),
                       timeout_s=value["timeout_s"], spec_path=value["spec"],
                       training_seed=value["training_seed"], evaluation_config=value, declaration=declaration)
        print(summary_line(result))
        print(value["output"])

    run_hydra("evaluate-server", config_directory() / "evaluation", "evaluate", run, arguments)
