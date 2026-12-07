"""Pure validation shared by evaluation declaration, execution and scoring."""

import math

from omegaconf import OmegaConf

from .randomization import disturbance_ticks


def validate_seeds(seeds):
    if (not isinstance(seeds, (list, tuple)) or not seeds
            or any(type(s) is not int or not 0 <= s < 2**63 for s in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError("Seeds must be distinct nonnegative int64 values")


def validate_training_seed(seed):
    if seed is not None and (type(seed) is not int or not 0 <= seed < 2**63):
        raise ValueError("training_seed must be a nonnegative int64 value or null")


def resolve_physics_hz(value):
    if value is not None and (type(value) not in (int, float) or not 0 < value < math.inf):
        raise ValueError("physics_hz must be positive and finite, or null for the task's nominal step")
    return value


def resolve_termination(value=None):
    """Bench-owned early termination rules; a null limit disables the rule."""
    if value is None:
        return {"object_deviation_m": None}
    if not isinstance(value, dict) or set(value) != {"object_deviation_m"}:
        raise ValueError("termination requires only object_deviation_m")
    limit = value["object_deviation_m"]
    if limit is not None and (type(limit) not in (int, float) or not 0 < limit < math.inf):
        raise ValueError("termination.object_deviation_m must be positive and finite, or null")
    return {"object_deviation_m": None if limit is None else float(limit)}


def resolve_initialization(value=None):
    """Bench-owned admission rule for the robot pose a method proposes at the first frame."""
    if value is None:
        from ..config import config_directory
        value = OmegaConf.to_container(OmegaConf.load(config_directory() / "evaluation/evaluate.yaml").initialization)
    if not isinstance(value, dict) or set(value) != {"max_penetration_m"}:
        raise ValueError("initialization requires only max_penetration_m")
    limit = value["max_penetration_m"]
    if type(limit) not in (int, float) or not math.isfinite(limit) or limit < 0:
        raise ValueError("initialization.max_penetration_m must be finite and nonnegative")
    return {"max_penetration_m": float(limit)}


def resolve_mjwarp_capacity(value=None):
    """Bench-owned MJWarp solver storage per world; not a physical condition once it is large enough."""
    if value is None:
        from ..config import config_directory
        value = OmegaConf.to_container(OmegaConf.load(config_directory() / "evaluation/evaluate.yaml").mjwarp_capacity)
    if not isinstance(value, dict) or set(value) != {"nconmax", "njmax"}:
        raise ValueError("mjwarp_capacity requires only nconmax and njmax")
    for key, number in value.items():
        if type(number) is not int or number <= 0:
            raise ValueError(f"mjwarp_capacity.{key} must be a positive integer")
    return dict(value)


def check_condition(task, record_hz, metric_spec=None, disturbance=None):
    """Task-dependent checks of an evaluation condition, before any world or output exists.

    declare-evaluation runs the same checks, so an entry it declares can be evaluated.
    Returns the recording stride in physics ticks.
    """
    from .recording import grid_stride

    stride = grid_stride(task, record_hz)
    if disturbance is not None:
        disturbance_ticks(disturbance, task["dt_s"])
    if metric_spec is not None and metric_spec["dt_s"] != task["dt_s"]:
        raise ValueError("The metric specification was prepared for another physics step; "
                         "prepare-metrics and evaluate-server need the same physics_hz")
    if metric_spec is not None and metric_spec["stride_ticks"] % stride:
        raise ValueError("The metric grid must be a subset of the recording grid")
    return stride
