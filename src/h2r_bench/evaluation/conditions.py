"""Explicit evaluation identities shared by declarations and recorded runs."""

import math

# Methods are compared only under the same mode, backend, DR condition, physics step,
# initial-pose admission rule, seed disturbance and early-termination rule. Runs record `dt_s`,
# `initialization`, `disturbance` and `termination` under these names; a run's termination also lists
# the task's checked bodies, which are not part of the condition.
CONDITION_FIELDS = ("evaluation_mode", "backend_implementation", "dr_config_sha256", "dt_s", "initialization",
                    "disturbance", "termination")


# A method's rollout in its own simulator, imported from its files and scored by the bench: self-reported,
# never ranked or pooled with the bench's physical rollouts. Each method's simulator is recorded with its run.
METHOD_SIM = "method-sim"
DEFAULT_MODES = (METHOD_SIM, "sim")
BATCH_MODES = (*DEFAULT_MODES, "sim-dr")
# The bench's own physical modes, each on either backend.
PHYSICAL_MODES = ("sim", "sim-dr")
BACKENDS = ("mujoco", "mjwarp")
# Experimental: sim2sim runs a task on MotrixSim through UniSim's CPU path, without DR or seed disturbance. It is
# not part of the standard evaluation, so batches never declare it; evaluate-server runs it on explicit request.
SIM2SIM = "sim2sim"
SIM2SIM_BACKEND = "motrixsim"
# Every mode evaluate-server runs, with its backends; the first is the default.
SERVER_MODES = {**dict.fromkeys(PHYSICAL_MODES, BACKENDS), SIM2SIM: (SIM2SIM_BACKEND,)}


def method_sim_condition(dt_s, initialization, termination):
    """The part of a method-sim condition that all methods share: the scoring clock, the initial-pose rule and
    the object-deviation termination the import applies."""
    return {"evaluation_mode": METHOD_SIM, "backend_implementation": "method", "dr_config_sha256": None,
            "dt_s": dt_s, "initialization": initialization, "disturbance": {"enabled": False},
            "termination": termination}


def condition_metadata(run, entry=None):
    def identity(source):
        if source.get("evaluation_mode") == METHOD_SIM:
            if (source.get("backend_implementation"), source.get("dr_config_sha256"),
                    source.get("disturbance")) != ("method", None, {"enabled": False}):
                raise ValueError("A method-sim condition has no bench backend, DR or disturbance")
        elif source.get("evaluation_mode") not in SERVER_MODES:
            raise ValueError("Evaluation condition requires evaluation_mode: sim, sim-dr, sim2sim or method-sim")
        elif any(not isinstance(source.get(k), str) or not source[k].strip()
                 for k in ("backend_implementation", "dr_config_sha256")):
            raise ValueError("Evaluation condition requires backend_implementation and dr_config_sha256")
        step, rule = source.get("dt_s"), source.get("initialization")
        if type(step) not in (int, float) or not 0 < step < math.inf or not isinstance(rule, dict) or not rule:
            raise ValueError("Evaluation condition requires the physics step dt_s and the initialization rule")
        disturbance = source.get("disturbance")
        if not isinstance(disturbance, dict) or type(disturbance.get("enabled")) is not bool:
            raise ValueError("Evaluation condition requires the resolved seed disturbance")
        termination = source.get("termination")
        if not isinstance(termination, dict) or "object_deviation_m" not in termination:
            raise ValueError("Evaluation condition requires the resolved termination rule")
        return {**{k: source[k] for k in CONDITION_FIELDS},
                "termination": {"object_deviation_m": termination["object_deviation_m"]}}

    # A declaration is required even for missing runs, so failures keep the
    # same comparison group and denominator as completed trajectories.
    value = identity(entry) if entry is not None else None
    if run:
        recorded = identity({**run, "evaluation_mode": run.get("mode")})
        if value is not None:
            for key in CONDITION_FIELDS:
                if recorded[key] != value[key]:
                    raise ValueError(f"Run {key} differs from declared condition")
        value = recorded
    if value is None:
        raise ValueError("Evaluation condition must be declared")
    entry = entry or {}
    return {**value, "dr_enabled": run.get("dr_enabled", entry.get("dr_enabled")),
            "has_nonzero_randomization": run.get("has_nonzero_randomization", entry.get("has_nonzero_randomization"))}
