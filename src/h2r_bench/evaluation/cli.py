"""Hydra configuration for one sequence/checkpoint's evaluation trajectories."""

import json
import math
from pathlib import Path
import sys

import hydra
from omegaconf import OmegaConf

from ..config import config_directory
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
    allowed = {"sim": {"mujoco", "mjwarp"}, "sim-dr": {"mujoco", "mjwarp"}, "sim2sim": {"motrixsim"}}
    backend = "motrixsim" if value["backend"] == "motrix" else value["backend"]
    backend = backend or ("motrixsim" if mode == "sim2sim" else "mujoco")
    if mode not in allowed or backend not in allowed[mode]:
        raise ValueError(f"Unsupported evaluation mode/backend: {mode}/{backend}")
    value.update(mode=mode, backend=backend, unisim_key="motrix" if backend == "motrixsim" else backend)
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


def main(arguments):
    @hydra.main(config_path=str(config_directory() / "evaluation"), config_name="evaluate", version_base="1.3")
    def run(cfg):
        from .server import serve

        validate_appearance_choice(cfg.video)
        value = resolve_config(cfg)
        print(f"Evaluation output: {value['output']}", file=sys.stderr, flush=True)
        result = serve(Path(value["task"]), value["backend"], value["seeds"],
                       Path(value["output"]), Path(value["socket"]),
                       timeout_s=value["timeout_s"], spec_path=value["spec"],
                       training_seed=value["training_seed"], evaluation_config=value)
        print(json.dumps(result, indent=2))

    previous = sys.argv
    try:
        sys.argv = [previous[0], *arguments]
        run()
    finally:
        sys.argv = previous
