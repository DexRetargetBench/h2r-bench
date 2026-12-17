"""Bench-owned DR distributions and clocks, independent of methods and batch slots."""

from copy import deepcopy
import hashlib
import math

import h2r_io
import numpy as np
from omegaconf import OmegaConf

from ..config import config_directory
from h2r_io.files import content_hash
from .conditions import BACKENDS, PHYSICAL_MODES


def default_dr():
    source = config_directory() / "evaluation/dr/shared.yaml"
    return {"enabled": None, "shared": OmegaConf.to_container(OmegaConf.load(source))}


def _shape(value, template, path="dr"):
    if not isinstance(value, dict) or set(value) != set(template):
        raise ValueError(f"{path}: expected fields {sorted(template)}")
    for key, expected in template.items():
        if isinstance(expected, dict):
            _shape(value[key], expected, f"{path}.{key}")


def _number(value, label, *, positive=False):
    if (type(value) not in (int, float) or not math.isfinite(value)
            or value < 0 or (positive and value == 0)):
        raise ValueError(f"{label} must be finite and {'positive' if positive else 'nonnegative'}")
    return float(value)


def _range(value, label, *, positive=False, signed=False):
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError(f"{label} must be a two-element range")
    for v in value:
        if signed:
            if type(v) not in (int, float) or not math.isfinite(v):
                raise ValueError(f"{label} must contain finite numbers")
        else:
            _number(v, label, positive=positive)
    if value[0] > value[1]:
        raise ValueError(f"{label} must be ordered")


def resolve_dr(value, mode, backend):
    """Validate direct parameter values after Hydra composition; no rescaling."""
    value = deepcopy(value)
    _shape(value, default_dr())
    if value["enabled"] is not None and type(value["enabled"]) is not bool:
        raise ValueError("dr.enabled must be boolean or null")
    enabled = mode == "sim-dr" if value["enabled"] is None else value["enabled"]
    if enabled and (mode != "sim-dr" or backend not in BACKENDS):
        raise ValueError("DR requires mode=sim-dr and a supported physical backend")
    for name, term in value["shared"].items():
        label = f"dr.shared.{name}"
        if type(term["enabled"]) is not bool:
            raise ValueError(f"{label}.enabled must be boolean")
        for key, v in _ranges(term):
            _range(v, f"{label}.{key}", positive=True)
        if name in {"observation_noise", "observation_bias"}:
            for key, v in term.items():
                if key != "enabled":
                    _number(v, f"{label}.{key}")
        if name == "observation_lag":
            _range(term["range_s"], f"{label}.range_s")
        if name == "command_delay":
            for key in ("arm_offset_range_s", "fingers_offset_range_s"):
                _range(term[key], f"{label}.{key}", signed=True)
        if name == "action_lag":
            choices = term["choices_s"]
            if not isinstance(choices, list) or not choices:
                raise ValueError(f"{label}.choices_s must be a nonempty list")
            for v in choices:
                _number(v, f"{label}.choices_s")
            if len(set(choices)) != len(choices):
                raise ValueError(f"{label}.choices_s must contain distinct delays")
        if "groups" in term:
            allowed = {"object", "wrist", "hand"} if name == "observation_lag" else {"wrist", "hand"}
            if (not isinstance(term["groups"], list) or not term["groups"]
                    or any(not isinstance(g, str) for g in term["groups"])
                    or len(set(term["groups"])) != len(term["groups"]) or not set(term["groups"]) <= allowed):
                raise ValueError(f"{label}.groups must be distinct members of {sorted(allowed)}")
        if name == "object_com":
            for key in ("relative_half_range", "max_half_range_m"):
                _number(term[key], f"{label}.{key}")
            if term["half_range_m"] is not None:
                if not isinstance(term["half_range_m"], list) or len(term["half_range_m"]) != 3:
                    raise ValueError(f"{label}.half_range_m must be null or three values")
                for v in term["half_range_m"]:
                    _number(v, f"{label}.half_range_m")
        if name == "object_force":
            if term["frame"] != "world" or term["application_point"] != "body_com":
                raise ValueError("object_force requires world frame and body_com application point")
            _range(term["interval_s"], f"{label}.interval_s", positive=True)
            _number(term["duration_s"], f"{label}.duration_s", positive=True)
            if type(term["only_when_lifted"]) is not bool:
                raise ValueError(f"{label}.only_when_lifted must be boolean")
            for group in ("linear_acceleration", "angular_acceleration"):
                for key, v in term[group].items():
                    _number(v, f"{label}.{group}.{key}")
    value.update(enabled=enabled, backend=backend)
    terms = {name: term for name, term in value["shared"].items() if active(value, name)}
    value["has_nonzero_randomization"] = bool(terms)
    # Keep the complete request in shared, but compare only active conditions.
    value["sha256"] = content_hash({"enabled": bool(terms), "terms": terms})
    return value


DISTURBANCE_FIELDS = ("enabled", "hold_s", "linear_acceleration_std_m_s2", "angular_acceleration_std_rad_s2")


def default_disturbance():
    source = config_directory() / "evaluation/evaluate.yaml"
    return OmegaConf.to_container(OmegaConf.load(source).disturbance)


def resolve_disturbance(value, mode):
    """The seed disturbance as a condition identity: its parameters when active, else only enabled=false."""
    if value is None:
        value = default_disturbance()
    if value == {"enabled": False}:
        return dict(value)
    if not isinstance(value, dict) or set(value) != set(DISTURBANCE_FIELDS):
        raise ValueError(f"disturbance: expected fields {sorted(DISTURBANCE_FIELDS)}")
    if value["enabled"] is not None and type(value["enabled"]) is not bool:
        raise ValueError("disturbance.enabled must be boolean or null")
    _number(value["hold_s"], "disturbance.hold_s", positive=True)
    for key in DISTURBANCE_FIELDS[2:]:
        _number(value[key], f"disturbance.{key}")
    enabled = mode in PHYSICAL_MODES if value["enabled"] is None else value["enabled"]
    if enabled and mode not in PHYSICAL_MODES:
        raise ValueError("disturbance is supported only in sim and sim-dr; set disturbance.enabled=false")
    if not enabled or not any(value[key] > 0 for key in DISTURBANCE_FIELDS[2:]):
        # Disabled and zero-amplitude requests are the same condition.
        return {"enabled": False}
    return {"enabled": True, **{key: float(value[key]) for key in DISTURBANCE_FIELDS[1:]}}


def disturbance_ticks(disturbance, dt):
    """Physics ticks per held disturbance segment; the hold time is never silently rounded."""
    if not disturbance["enabled"]:
        return None
    ticks = round(disturbance["hold_s"] / dt)
    if ticks < 1 or not math.isclose(ticks * dt, disturbance["hold_s"], rel_tol=0, abs_tol=1e-9):
        raise ValueError(f"disturbance.hold_s must be a positive multiple of the physics step {dt:g} s")
    return ticks


def _ranges(term, prefix=""):
    """Every multiplier range of a term as (dotted key, value), including per-contact-pair groups."""
    for key, v in term.items():
        if isinstance(v, dict):
            yield from _ranges(v, f"{prefix}{key}.")
        elif key.endswith("_range") and key != "relative_half_range":
            yield f"{prefix}{key}", v


def active(dr, name):
    if not dr["enabled"]:
        return False
    term = dr["shared"][name]
    if not term["enabled"]:
        return False
    if name in {"observation_noise", "observation_bias"}:
        return any(term[k] > 0 for k in ("finger_joint_half_range_rad", "object_position_half_range_m",
                                        "object_joint_half_range_rad", "object_orientation_half_range_rad"))
    if name == "observation_lag":
        return term["range_s"][1] > 0
    if name == "action_lag":
        return max(term["choices_s"]) > 0
    if name == "command_delay":
        return any(term["arm_offset_range_s"]) or any(term["fingers_offset_range_s"])
    if name == "object_com":
        return (any(term["half_range_m"]) if term["half_range_m"] is not None
                else term["relative_half_range"] > 0 and term["max_half_range_m"] > 0)
    if name == "object_force":
        return (term["linear_acceleration"]["std_m_s2"] > 0 and term["linear_acceleration"]["max_m_s2"] > 0
                or term["angular_acceleration"]["std_rad_s2"] > 0 and term["angular_acceleration"]["max_rad_s2"] > 0)
    return any(any(x != 1 for x in v) for _, v in _ranges(term))


def force_bodies(task, dr):
    """Root bodies that receive force pulses: every free object, each with its own pulses."""
    if not active(dr, "object_force"):
        return ()
    return tuple(root["body"] for root in task["object"]["roots"].values())


class Samples:
    """Address random draws by task/seed/term/entity/tick, never by call order."""

    def __init__(self, task_id, seed, dr):
        self.task_id, self.seed, self.dr = task_id, seed, dr
        self.terms = dr["shared"]
        self.identity = content_hash({"task_id": task_id, "seed": seed,
                                      "dr_sha256": dr["sha256"]})

    def rng(self, *address):
        key = content_hash([self.task_id, self.seed, *address])
        return np.random.default_rng(int.from_bytes(hashlib.sha256(key.encode()).digest()[:16], "big"))

    def uniform(self, bounds, *address, size=None):
        return self.rng(*address).uniform(*bounds, size=size)

    def log_uniform(self, bounds, *address, size=None):
        """Halving and doubling are equally likely; the draw is the uniform draw of the same address."""
        return np.exp(self.uniform(np.log(bounds), *address, size=size))

    def bias(self, field, name, half, size=None):
        """One episode-constant observation offset, addressed by field and entity, never by tick."""
        return self.uniform([-half, half], "observation_bias", field, name, size=size)

    def bias_axis(self, name):
        axis = self.rng("observation_bias", "axis", name).normal(size=3)
        return axis / np.linalg.norm(axis)

    def observation_biases(self, task):
        """The episode's observation offsets by entity, as recorded in randomization.json; null when inactive."""
        if not active(self.dr, "observation_bias"):
            return None
        t = self.terms["observation_bias"]
        bias, layout = self.encoder_bias(task), h2r_io.joint_layout(task["semantics"])
        return {"finger_joint_rad": {name: float(bias[q.start]) if q.stop - q.start == 1 else 0.0
                                     for name, (q, _) in layout.items()},
                "object_position_m": {name: self.bias("position", name, t["object_position_half_range_m"], 3).tolist()
                                      for name in task["object"]["roots"]},
                "object_orientation": {name: {"axis": self.bias_axis(name).tolist(), "angle_rad": float(
                    self.bias("orientation", name, t["object_orientation_half_range_rad"]))}
                                       for name in task["object"]["roots"]},
                "object_joint_rad": {joint: float(self.bias("joint", joint, t["object_joint_half_range_rad"]))
                                     for joint in task["object"]["joints"].values()}}

    def encoder_bias(self, task):
        """Finger encoder zero offsets as a row of the robot's q layout; zero elsewhere and when inactive.

        The controller observes q + b, and the robot executes its position target minus b.
        """
        layout = h2r_io.joint_layout(task["semantics"])
        bias = np.zeros(sum(q.stop - q.start for q, _ in layout.values()))
        if not active(self.dr, "observation_bias"):
            return bias
        half = self.terms["observation_bias"]["finger_joint_half_range_rad"]
        for name, role in h2r_io.joint_roles(task["semantics"]).items():
            if role["group"] == "fingers":
                bias[layout[name][0].start] = self.bias("finger", name, half)
        return bias

    def disturbance(self, body, segment, disturbance):
        """Linear and angular accelerations of one held segment of one free object.

        Unit normal draws are addressed independently of the amplitudes, so
        conditions that differ only in amplitude scale the same draws.
        """
        draw = self.rng("disturbance", body, segment).normal(size=6)
        return (draw[:3] * disturbance["linear_acceleration_std_m_s2"],
                draw[3:] * disturbance["angular_acceleration_std_rad_s2"])

    def observation_lags(self):
        term = self.terms["observation_lag"]
        return {g: float(self.uniform(term["range_s"], "observation_lag", g))
                if active(self.dr, "observation_lag") and g in term["groups"] else 0.0
                for g in ("object", "wrist", "hand")}

    def action_lag(self, tick):
        if not active(self.dr, "action_lag"):
            return 0.0
        term = self.terms["action_lag"]
        choices = term["choices_s"]
        return float(choices[self.rng("action_lag", tick).integers(len(choices))])

    def command_delays(self, semantics, dt):
        """Per-side servo delivery times, fixed for the episode. Only sampled times may round up."""
        if "command_delay_s" not in semantics:
            return {}
        randomized = active(self.dr, "command_delay")
        delays = {side: {} for side in semantics["hands"]}
        for group, nominal in semantics["command_delay_s"].items():
            label = f"command_delay_s.{group}"
            if not math.isclose(round(nominal / dt), nominal / dt, rel_tol=0, abs_tol=1e-12):
                raise ValueError(f"{label} must be a multiple of the physics step {dt:g} s")
            bounds = self.terms["command_delay"][f"{group}_offset_range_s"] if randomized else None
            if bounds and nominal + bounds[0] < 0:
                raise ValueError(f"{label} plus the minimum offset must be nonnegative")
            for side, hand in semantics["hands"].items():
                if hand[group]["control"] != "position" and (nominal or (randomized and any(bounds))):
                    raise ValueError(f"{label} requires position control for a nonzero delay")
                seconds = nominal
                if randomized:
                    seconds += float(self.uniform(bounds, "command_delay", side, group))
                ticks = delivery_tick(seconds, dt)
                delays[side][group] = {"requested_delay_s": seconds, "ticks": ticks, "actual_delay_s": ticks * dt}
        return delays

    def force_events(self, dt, end_tick, body):
        """The pulse schedule of one free object, addressed by its root body."""
        if not active(self.dr, "object_force"):
            return []
        term = self.terms["object_force"]
        events, end = [], 0.0
        while True:
            index = len(events)
            start = end + self.uniform(term["interval_s"], "force_time", body, index)
            tick = delivery_tick(start, dt)
            if tick >= end_tick:
                return events
            stop = tick + delivery_tick(term["duration_s"], dt)
            acceleration = []
            for name, std, maximum in (
                ("linear", term["linear_acceleration"]["std_m_s2"], term["linear_acceleration"]["max_m_s2"]),
                ("angular", term["angular_acceleration"]["std_rad_s2"], term["angular_acceleration"]["max_rad_s2"])):
                rng = self.rng("force_amplitude", body, name, index)
                direction = rng.normal(size=3)
                direction /= np.linalg.norm(direction)
                acceleration.append((direction * min(abs(rng.normal()) * std, maximum)).tolist())
            events.append({"body": body, "start_tick": tick, "end_tick": stop, "requested_start_s": float(start),
                           "linear_acceleration": acceleration[0], "angular_acceleration": acceleration[1]})
            end = stop * dt


def delivery_tick(seconds, dt):
    return int(math.ceil(seconds / dt - 1e-12))


class ActionQueue:
    def __init__(self, initial, sample, dt):
        self.current = np.asarray(initial).copy()
        self.sample, self.dt = sample, dt
        self.pending, self.records = [], []
        self.sequence, self.applied_sequence = 0, -1

    def submit(self, target, tick):
        delay = self.sample.action_lag(tick)
        ticks = delivery_tick(delay, self.dt)
        self.pending.append((tick + ticks, self.sequence, np.asarray(target).copy()))
        self.records.append({"submitted_tick": tick, "sequence": self.sequence,
                             "requested_delay_s": delay, "delivery_tick": tick + ticks,
                             "actual_delay_s": ticks * self.dt})
        self.sequence += 1

    def at(self, tick):
        for arrival, sequence, target in sorted(self.pending, key=lambda x: (x[0], x[1])):
            if arrival <= tick and sequence > self.applied_sequence:
                self.current, self.applied_sequence = target, sequence
        self.pending = [x for x in self.pending if x[0] > tick]
        return self.current.copy()
