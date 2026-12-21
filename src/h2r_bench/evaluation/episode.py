"""Fixed-clock, multi-seed episodes and evaluator-owned execution records.

Every physics tick is checked for a valid clock and finite state. The metric
state is recorded only on the common recording grid, and controller frames are
assembled only at control ticks; neither depends on the method's control rate.
"""

import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
from omegaconf import OmegaConf

import h2r_io
from h2r_io.arrays import write_arrays
from h2r_io.files import content_hash, write_json

from .protocol import PROTOCOL, fields
from .initialization import InitialCollisionError
from .backends.unisim import PhysicsBatch
from .base_profile import BaseProfile
from .command_delay import CommandDelay
from .conditions import BACKENDS, PHYSICAL_MODES
from .execution_config import (check_condition, resolve_initialization, resolve_termination,
                               validate_seeds, validate_training_seed)
from .metrics import transform_pose
from .contacts import FINGER_FORCES_FILE, resolve_contact_sensing
from .randomization import (default_dr, resolve_dr, resolve_disturbance, disturbance_ticks, Samples,
                            ActionQueue, active)
from .layout import bench_source
from .resources import timing_host
from .recording import FLOAT32_CLOCK, FORMAT, RECORD_HZ, physics_time_grid


CONTROLS_FILE = "controls.npz"
# Record arrays kept at full precision: the clock read back from the simulator.
EXACT_RECORD_ARRAYS = ("physics_time_s",)


def seed_stream(seed, name):
    return int.from_bytes(hashlib.sha256(f"{seed}:{name}".encode()).digest()[:8], "big") % (2**63)


def object_base_reference(task, ticks):
    """Common reference positions of scored free-root bodies at physics ticks."""
    objects = task["object"]
    roots = [root["body"] for root in objects["roots"].values()]
    parts = {body: part for part, body in objects["parts"].items()}
    scored = set(objects["scoring_parts"])
    bodies = [body for body in roots if parts.get(body) in scored]
    if not bodies:
        raise ValueError("Object deviation termination requires a scored free-root body")
    demo = Path(task["demo"])
    order = json.loads((demo / "reference.json").read_text())["object_geometry"]["part_order"]
    with np.load(demo / "reference.npz", allow_pickle=False) as data:
        source_time = data["time_s"]
        positions = {body: data["part_pos_m"][:, order.index(parts[body])] for body in bodies}
    times = np.clip(np.asarray(ticks) * task["dt_s"], source_time[0], source_time[-1])
    return {body: np.column_stack([np.interp(times, source_time, axis) for axis in p.T])
            for body, p in positions.items()}


def finger_contact_binding(task_path, task, metric_spec):
    """Finger regions and target bodies whose forces every MuJoCo/MJWarp rollout records.

    A specification that binds them fixes them; otherwise they are resolved from the task, so that
    a run scored later with a contact-aware specification has the trace. None without a finger map.
    """
    if metric_spec is not None and "contact" in metric_spec:
        return metric_spec["contact"]
    from ..robots.model import finger_map

    if finger_map(task["semantics"]["hand"]) is None:
        return None
    import mujoco
    from .specification import contact_binding

    model = mujoco.MjModel.from_xml_path(str(Path(task_path) / task["scene"]))
    return contact_binding(model, task, task["object"]["scoring_parts"])


class Episodes:
    def __init__(self, task_path, task, simulator, seeds, output, *, metric_spec=None,
                 training_seed=None, evaluation_config=None, method=None):
        validate_seeds(seeds)
        validate_training_seed(training_seed)
        if evaluation_config is None:
            evaluation_config = {"mode": "sim", "backend": simulator, "workers": 0,
                                 "dr": resolve_dr(default_dr(), "sim", simulator), "record_hz": RECORD_HZ,
                                 "seeds": list(seeds), "num_trajectories": len(seeds), "training_seed": training_seed}
        # The initial-pose admission rule is an evaluation setting, the same for every task and method.
        initialization = resolve_initialization(evaluation_config.get("initialization"))
        task = {**task, "initialization": {**task["initialization"], **initialization}}
        contact_sensing = resolve_contact_sensing(evaluation_config.get("contact_sensing"))
        self.termination = resolve_termination(evaluation_config.get("termination"))
        # The seed disturbance is part of the condition; a configuration without it uses evaluate.yaml.
        self.disturbance = resolve_disturbance(evaluation_config.get("disturbance"), evaluation_config["mode"])
        evaluation_config = {**evaluation_config, "contact_sensing": contact_sensing,
                             "termination": self.termination, "disturbance": self.disturbance}
        self.dr = evaluation_config["dr"]
        if (evaluation_config["backend"] != simulator
                or self.dr["backend"] != simulator
                or simulator not in BACKENDS or evaluation_config["mode"] not in PHYSICAL_MODES
                or (self.dr["enabled"] and evaluation_config["mode"] != "sim-dr")):
            raise ValueError("Evaluation configuration disagrees with the requested mode/backend")
        # The method the batch declares for this run; a start bound to another method is rejected.
        self.method = method
        record_hz = evaluation_config.get("record_hz", RECORD_HZ)
        self.stride = check_condition(task, record_hz, metric_spec, self.disturbance)
        self.samples = [Samples(task["task_id"], seed, self.dr) for seed in seeds]
        self.observations = None
        self.action_queues = None
        self.command_delay = None
        self.base_profile = None
        self.task, self.seeds = task, list(seeds)
        self.contact_observation_enabled = bool(task["observation"]["contacts"]
                                               and contact_sensing["enabled"])
        self.log_contact_observations = contact_sensing["log_observations"]
        # The hands the task uses; a robot packaged whole may carry another, which is neither recorded nor scored.
        self.hands = (metric_spec["hands"] if metric_spec is not None
                      else {side: hand for side, hand in task["semantics"]["hands"].items()
                            if side in task["hand_sides"]})
        # Recorded body poses: object parts and wrists, as used by the metrics.
        self.record_bodies = tuple(dict.fromkeys([*task["object"]["parts"].values(),
                                                  *(hand["wrist_body"] for hand in self.hands.values())]))
        # Object-base references on the recording grid, checked where bodies are read.
        self.base_reference = None
        if self.termination["object_deviation_m"] is not None:
            self.base_reference = object_base_reference(task, np.arange(0, task["end_tick"] + 1, self.stride))
        self.requested_bodies = ()
        self.ids = [f"seed-{seed}" for seed in seeds]
        self.output = Path(output).resolve()
        self.output.mkdir(parents=True, exist_ok=False)
        self.tick = 0
        self.started = False
        self.contact_requested = False
        self.physics = None
        self.done = [False] * len(seeds)
        self.results = [None] * len(seeds)
        self.last_valid = np.full(len(seeds), -1)  # Last physics tick that passed the checks.
        self.records = [[] for _ in seeds]
        # Each episode's initial pose and the controller's commands as applied (float32 q-layout rows; NaN for
        # a rejected command); written to controls.npz. A rejected initial pose leaves no file.
        self.commands = [[] for _ in seeds]
        self.initial_inputs = [None] * len(seeds)
        # Scoring-only forces: one row per integrated physics interval, whatever the controller requests.
        self.finger_forces = None
        self.force_rows = [[] for _ in seeds]
        self.force_error = None
        self.streams = []
        self.observation_streams = {}
        self.start_time = time.monotonic()
        # Waiting for the controller: before start (its setup) and for accepted control steps.
        self.start_wait_s = self.step_wait_s = 0.0
        self.control_steps = 0
        self.waits = []
        self.step_wait_max_s = 0.0
        self.step_s = 0.0
        self.manifest = {"format": FORMAT, "bench": bench_source(), "host": timing_host(), "task_id": task["task_id"],
                         "task_path": str(task_path),
                         "simulator": simulator, "seeds": self.seeds,
                         "training_seed": training_seed, "num_trajectories": len(seeds),
                         "dt_s": task["dt_s"], "control_ticks": None,  # Declared by the controller at start.
                         "end_tick": task["end_tick"], "record_hz": record_hz, "record_stride_ticks": self.stride,
                         "initialization": initialization, "disturbance": self.disturbance,
                         "status": "starting", "episodes": {}}
        self.manifest.update(mode=evaluation_config["mode"], backend=simulator,
                             training_backend=evaluation_config.get("training_backend"),
                             backend_implementation="unisim",
                             dr_config_sha256=self.dr["sha256"], dr_enabled=self.dr["enabled"],
                             has_nonzero_randomization=self.dr["has_nonzero_randomization"],
                             dr_samples={str(s.seed): s.identity for s in self.samples})
        self.manifest["dr_sample_set_sha256"] = content_hash(self.manifest["dr_samples"])
        self.manifest["hands"] = self.hands
        self.manifest["contact_observation_enabled"] = self.contact_observation_enabled
        self.manifest["contact_sensing"] = contact_sensing
        self.manifest["termination"] = {**self.termination, "object_deviation_bodies":
                                        list(self.base_reference) if self.base_reference else []}
        self.manifest["body_state_timing"] = "post_integration"
        if simulator == "mjwarp":
            self.manifest["physics_time_clock"] = FLOAT32_CLOCK
        self.physics_times = physics_time_grid(task, self.manifest.get("physics_time_clock"))
        if metric_spec is not None:
            self.manifest["metric_spec_id"] = metric_spec["spec_id"]
        self._summary()
        try:
            OmegaConf.save(OmegaConf.create(evaluation_config), self.output / "resolved_config.yaml")
            for identity in self.ids:
                directory = self.output / identity
                directory.mkdir()
                self.streams.append((directory / "physical.jsonl").open("x"))
            options = {"workers": evaluation_config["workers"]} if evaluation_config["workers"] else {}
            if simulator == "mjwarp":
                options["mjwarp_capacity"] = evaluation_config.get("mjwarp_capacity")  # None: evaluate.yaml
            if not contact_sensing["enabled"]:
                options["observe_contacts"] = False
            if self.contact_observation_enabled:
                options["observe_robot_robot_contacts"] = contact_sensing["include_robot_robot"]
            binding = finger_contact_binding(task_path, task, metric_spec)
            if binding is not None:
                options["finger_contacts"] = binding
            if active(self.dr, "object_com"):
                options["movable_com"] = True
            if active(self.dr, "object_force") and self.dr["shared"]["object_force"]["only_when_lifted"]:
                # Only gated pulses register the object-support contact query.
                options["support_contacts"] = True
            self.physics = PhysicsBatch(task_path, task, simulator, len(seeds), self.output, **options)
            if not set(self.record_bodies) <= set(self.physics.bodies):
                raise ValueError("Recorded object parts and wrists must be observed bodies")
            if self.physics.contacts is not None:
                self.manifest["contact_observation_coverage"] = self.physics.contacts.coverage
            self.finger_forces = self.physics.finger_forces
            if self.finger_forces is not None:
                binding = options["finger_contacts"]
                self.manifest["finger_contact_forces"] = {
                    **self.finger_forces.metadata(), "dt_s": task["dt_s"], "regions": binding["regions"],
                    "target_parts": binding["target_parts"], "solve_ticks": "0 to the last integrated tick - 1",
                    "error": None}
            if self.dr["has_nonzero_randomization"]:
                self.physics.configure_randomization(self.samples, self.output)
            if self.disturbance["enabled"]:
                self.physics.configure_disturbance(self.samples, self.disturbance,
                                                   disturbance_ticks(self.disturbance, task["dt_s"]))
            self.manifest["versions"] = self.physics.versions
            self.manifest["compiled_sha256"] = content_hash(self.physics.compiled)
            # Targets are rows of the q layout: a column per scalar joint, seven (a world pose) per pose joint.
            layout = h2r_io.joint_layout(task["semantics"])
            self.targets = np.zeros((len(seeds), sum(q.stop - q.start for q, _ in layout.values())))
            # Each joint's control: a position target, a velocity target for a velocity-controlled base, or a
            # world pose for a pose joint.
            roles = h2r_io.joint_roles(task["semantics"])
            self.controls = [roles[name]["control"] for name in self.physics.names]
            self.velocity = np.zeros(self.targets.shape[1], dtype=bool)
            for name, control in zip(self.physics.names, self.controls):
                self.velocity[layout[name][0]] = control == "velocity"
            # Finger encoder zero offsets: targets are in the controller's (biased) coordinates,
            # the robot executes them minus the offset.
            self.encoder_bias = np.stack([sample.encoder_bias(task) for sample in self.samples])
            self.applied_targets = self.targets.copy()
            self.manifest["status"] = "awaiting_controller"
            self._summary()
        except Exception as error:
            if self.physics is not None and getattr(self.physics, "compiled", None) is not None:
                self.manifest["compiled_sha256"] = content_hash(self.physics.compiled)
            self.fail_remaining("unsupported_backend" if isinstance(error, NotImplementedError) else "setup_error",
                                f"{type(error).__name__}: {error}")
            self.close()
            raise

    def _summary(self):
        self.manifest["episodes"] = dict(zip(self.ids, self.results))
        self.manifest["elapsed_s"] = time.monotonic() - self.start_time
        self.manifest["controller_wait_s"] = self.start_wait_s + self.step_wait_s
        self.manifest["controller_start_wait_s"] = self.start_wait_s
        self.manifest["controller_step_wait_s"] = self.step_wait_s
        self.manifest["controller_step_wait_max_s"] = self.step_wait_max_s
        if self.manifest["status"] == "finished":
            np.savez(self.output / "controller_wait.npz", wait_s=np.asarray(self.waits, dtype=np.float32))
        self.manifest["control_steps"] = self.control_steps
        self.manifest["physics_ticks"] = self.tick
        self.manifest["physics_and_recording_s"] = self.step_s
        # Replace only our own run summary; partial writes cannot erase completed episodes.
        temporary = self.output / "run.tmp.json"
        write_json(temporary, self.manifest)
        temporary.replace(self.output / "run.json")

    def hello(self):
        p, t = self.physics, self.task
        delays = h2r_io.command_delays(t["semantics"])
        observation = dict(t["observation"])
        observation["contacts"] = self.contact_observation_enabled
        if not self.contact_observation_enabled:
            observation.pop("contact_schema", None)
            observation.pop("contact_coverage", None)
        if "contact_observation_coverage" in self.manifest:
            observation["contact_coverage"] = self.manifest["contact_observation_coverage"]
        return {"type": "hello", "protocol": PROTOCOL, "task_id": t["task_id"],
                "demo_id": t["demo_id"], "robot_id": t["robot_id"], "hand_sides": t["hand_sides"],
                "robot_name": t["robot_name"], "dt_s": t["dt_s"],
                "end_tick": t["end_tick"],
                "joint_names": p.names, "joint_units": t["semantics"]["joint_units"], "joint_controls": self.controls,
                "joint_command_delay_s": [delays[name] for name in p.names],
                # A pose joint has no control range.
                "ctrl_range": [None if control == "pose" else bounds
                               for bounds, control in zip(p.ctrl_range.tolist(), self.controls)],
                "ctrl_limited": p.ctrl_limited.tolist(),
                "object": t["object"], "environment": t["environment"], "observation": observation,
                "episodes": [{"episode_id": identity, "seed": seed,
                              "controller_seed": seed_stream(seed, "controller")}
                             for identity, seed in zip(self.ids, self.seeds)]}

    def start(self, request):
        fields(request, {"type", "task_id", "binding", "requirements", "initial_robot"}, "start")
        if self.started:
            raise ValueError("The episodes have already started; send step messages")
        if request["type"] != "start":
            raise ValueError(f"Expected a start message, got type {request['type']!r}")
        if request["task_id"] != self.task["task_id"]:
            raise ValueError(f"start.task_id {request['task_id']!r} is not this task ({self.task['task_id']!r})")
        fields(request["binding"], {"demo_id", "robot_id", "method", "controller"}, "start.binding")
        for key in ("demo_id", "robot_id"):
            if request["binding"][key] != self.task[key]:
                raise ValueError(f"Controller input differs from task: start.binding.{key} "
                                 f"{request['binding'][key]!r} is not {self.task[key]!r}")
        if self.method is not None and request["binding"]["method"] != self.method:
            raise ValueError(f"start.binding.method {request['binding']['method']!r} differs from the method "
                             f"{self.method!r} the batch declares for this run")
        requirements = request["requirements"]
        fields(requirements, {"bodies", "contacts", "control_dt_s"}, "start.requirements")
        if type(requirements["contacts"]) is not bool:
            raise ValueError("Unsupported physical observation requirements: start.requirements.contacts must be "
                             f"true or false, got {requirements['contacts']!r}")
        if requirements["contacts"] and not self.contact_observation_enabled:
            raise ValueError("Unsupported physical observation requirements: contacts are not available "
                             "(hello.observation.contacts is false)")
        if not isinstance(requirements["bodies"], list):
            raise ValueError("Unsupported physical observation requirements: start.requirements.bodies must be a list")
        unknown = [body for body in requirements["bodies"] if body not in self.physics.bodies]
        if unknown:
            raise ValueError(f"Unsupported physical observation requirements: bodies {unknown} are not in "
                             "hello.observation.bodies")
        self.contact_requested = requirements["contacts"]
        # Frames carry only the declared bodies.
        self.requested_bodies = tuple(dict.fromkeys(requirements["bodies"]))
        # The method owns its control period; it must be a whole number of physics steps.
        period = requirements["control_dt_s"]
        ticks = round(period / self.task["dt_s"]) if type(period) in (int, float) and math.isfinite(period) else 0
        if ticks < 1 or not np.isclose(ticks * self.task["dt_s"], period, rtol=0, atol=1e-9):
            raise ValueError(f"control_dt_s must be a positive multiple of the physics step {self.task['dt_s']:g} s")
        fields(request["initial_robot"], self.ids, "start.initial_robot")
        if "command_delay_s" in self.task["semantics"]:
            self.manifest["command_delay"] = {
                identity: sample.command_delays(self.task["semantics"], self.task["dt_s"])
                for identity, sample in zip(self.ids, self.samples)}
        self.control_ticks = self.manifest["control_ticks"] = ticks
        qpos = []
        for i, identity in enumerate(self.ids):
            try:
                self.initial_inputs[i] = self.physics.target_input(request["initial_robot"][identity])
                q = self.physics.initialization(request["initial_robot"][identity], env_index=i)
                target = self.physics.normalized_targets(self.initial_inputs[i])
            except (InitialCollisionError, ValueError) as error:
                if isinstance(error, InitialCollisionError):
                    self.finish(i, "initial_collision", str(error), initialization_collision=error.diagnostics,
                                _write_summary=False)
                else:
                    self.finish(i, "invalid_initialization", str(error), _write_summary=False)
                # A rejected world still steps with the others: it holds the robot's default pose, whose
                # targets are valid (a zero row would be an invalid pose target for the whole batch).
                q = self.physics.default_qpos()
                target = q[self.physics.q_indices]
            qpos.append(q)
            # The initial pose is the first target of position joints; velocity joints start at rest.
            self.targets[i] = np.where(self.velocity, 0.0, target)
        self.manifest["binding"] = request["binding"]
        self.manifest["requirements"] = requirements
        self.manifest["status"] = "finished" if all(self.done) else "running"
        self.started = True
        try:
            self.physics.initialize(qpos)
            self.manifest["compiled_sha256"] = content_hash(self.physics.compiled)
            self.applied_targets = self.physics.effective_targets(self.targets)
            if "command_delay" in self.manifest:
                self.command_delay = CommandDelay.from_task(
                    self.task, self.applied_targets, self.manifest["command_delay"].values())
            # A base with velocity and acceleration limits follows a reference towards its target.
            self.base_profile = BaseProfile.from_task(self.task, self.applied_targets, self.task["dt_s"])
            self.action_queues = [ActionQueue(target, sample, self.task["dt_s"])
                                  for target, sample in zip(self.applied_targets, self.samples)]
            if any(active(self.dr, name) for name in ("observation_noise", "observation_bias", "observation_lag")):
                from .observations import Observations
                self.observations = [Observations(self.physics, sample, i) for i, sample in enumerate(self.samples)]
            self._observe(control=True)
        except Exception as error:
            self.fail_remaining("physics_error", f"{type(error).__name__}: {error}")
        self._summary()
        return self.frames()

    def step(self, request, *, wait_s=0.0):
        if isinstance(request, dict) and request.get("type") == "start":
            raise ValueError("The episodes have already started; send step messages")
        fields(request, {"type", "commands"}, "step")
        if not self.started or request["type"] != "step" or all(self.done):
            raise ValueError("No active episode to step")
        active = [identity for identity, done in zip(self.ids, self.done) if not done]
        fields(request["commands"], active, "step.commands (one per active episode)")
        # Validate every clock before mutating anything: retries cannot advance physics twice.
        for identity, command in request["commands"].items():
            fields(command, {"tick", "joint_targets"}, f"step.commands.{identity}")
            if type(command["tick"]) is not int or command["tick"] != self.tick:
                raise ValueError(f"Stale or out-of-order control tick: step.commands.{identity}.tick is "
                                 f"{command['tick']!r}, the current tick is {self.tick}")
        self.control_steps += 1
        self.waits.append(wait_s)
        self.step_wait_s += wait_s
        self.step_wait_max_s = max(self.step_wait_max_s, wait_s)
        for i, identity in enumerate(self.ids):
            if not self.done[i]:
                try:
                    command = self.physics.target_input(request["commands"][identity]["joint_targets"])
                    self.targets[i] = self.physics.normalized_targets(command)
                    self.action_queues[i].submit(self.physics.effective_targets(self.targets[i]), self.tick)
                except ValueError as error:
                    self.commands[i].append((self.tick, np.full(self.targets.shape[1], np.nan)))
                    self.finish(i, "invalid_control", str(error), _write_summary=False)
                else:
                    self.commands[i].append((self.tick, command))
        started = time.monotonic()
        try:
            ticks = min(self.control_ticks, self.task["end_tick"] - self.tick)
            for remaining in reversed(range(ticks)):
                if all(self.done):
                    break
                self.applied_targets = np.array([queue.at(self.tick) for queue in self.action_queues])
                if self.command_delay is not None:
                    self.applied_targets = self.command_delay.step(self.applied_targets)
                self.physics.apply_forces(self.tick, self.done)
                executed = self.applied_targets if self.base_profile is None else self.base_profile.step(self.applied_targets)
                self.physics.step(executed - self.encoder_bias)
                self.tick += 1
                self._observe(control=not remaining)
            if self.tick == self.task["end_tick"]:
                for i in range(len(self.ids)):
                    if not self.done[i]:
                        self.finish(i, "target_end", _write_summary=False)
        except Exception as error:
            self.fail_remaining("physics_error", f"{type(error).__name__}: {error}")
        self.step_s += time.monotonic() - started
        self._summary()
        return self.frames()

    def _observe(self, *, control):
        """Read, check and record the state after the current tick.

        Body states, last-solve forces and contacts are read only where a
        recording or controller frame uses them.
        """
        record = self.tick % self.stride == 0
        if self.tick and self.finger_forces is not None and self.force_error is None:
            # The solve of the interval just integrated; the initialization forward has no interval.
            try:
                forces = self.physics.read_finger_forces()
            except ValueError as error:
                # Only the contact trace becomes unusable; the rollout and its other metrics continue.
                self.force_error = self.manifest["finger_contact_forces"]["error"] = str(error)
            else:
                for i in np.flatnonzero(self._active()):
                    self.force_rows[i].append(forces[i])
        bodies = dict.fromkeys([*(self.record_bodies if record else ()),
                                *(self.requested_bodies if control else ())])
        self.state = self.physics.snapshot(bodies=tuple(bodies), forces=control,
                                           contacts=control and self.contact_requested)
        self._check()
        if record:
            self._record()
            if self.base_reference is not None:
                self._check_object_deviation()

    def _check_object_deviation(self):
        """End episodes whose scored object base left its common reference.

        Runs after recording, so the terminating state stays in the rollout.
        """
        limit, row = self.termination["object_deviation_m"], self.tick // self.stride
        for body, reference in self.base_reference.items():
            deviation = np.linalg.norm(self.state["bodies"][body][:, :3] - reference[row], axis=1)
            for i in np.flatnonzero(self._active() & (deviation > limit)):
                self.finish(int(i), "object_deviation",
                            f"{body} origin {deviation[i]:.3f} m from its reference (limit {limit} m)",
                            _write_summary=False)

    def _active(self):
        return ~np.asarray(self.done)

    def _check(self):
        """End episodes whose clock, state or recorded wrist orientation is invalid."""
        state = self.state
        clock = np.isclose(state["physics_time_s"], self.physics_times[self.tick], atol=1e-4, rtol=1e-5)
        arrays = [value for name, value in state.items() if name not in {"bodies", "contacts", "physics_time_s"}]
        finite = np.logical_and.reduce([np.isfinite(a).all(axis=1) for a in [*arrays, *state["bodies"].values()]])
        failures = [(~clock, "physics_clock_changed", "Possible simulator instability/reset"),
                    (~finite, "non_finite_state", None)]
        for side, hand in self.hands.items():
            if hand["wrist_body"] in state["bodies"]:
                quaternion = state["bodies"][hand["wrist_body"]][:, 3:7]
                failures.append((~(np.linalg.norm(quaternion, axis=1) > 0), "invalid_body_pose",
                                 f"Zero {side} wrist quaternion"))
        for failed, reason, detail in failures:
            for i in np.flatnonzero(self._active() & failed):
                self.finish(int(i), reason, detail, _write_summary=False)
        self.last_valid[self._active()] = self.tick

    def _record(self):
        """Append the metric state of every active episode on the recording grid."""
        active = self._active()
        if not active.any():
            return
        state = self.state
        arrays = {f"object_{part}_pose": state["bodies"][body][:, :7]
                  for part, body in self.task["object"]["parts"].items()}
        for side, hand in self.hands.items():
            # One batched transform per hand instead of one per episode.
            pose = np.full((len(self.ids), 7), np.nan)
            pose[active] = transform_pose(state["bodies"][hand["wrist_body"]][active, :7],
                                          hand["wrist_frame_in_body"])
            arrays[f"wrist_{side}_pose_wxyz"] = pose
        for i in np.flatnonzero(active):
            record = {"tick": self.tick, "physics_time_s": float(state["physics_time_s"][i]),
                      "robot_q": state["robot_q"][i].tolist(), "object_q": state["object_q"][i].tolist(),
                      **{name: values[i].tolist() for name, values in arrays.items()}}
            self.records[i].append(record)
            self.streams[i].write(json.dumps(record, allow_nan=False) + "\n")
            self.streams[i].flush()

    def frames(self):
        frames = []
        for i, identity in enumerate(self.ids):
            frame = {"episode_id": identity, "seed": self.seeds[i], "done": self.done[i],
                     "tick": self.tick, "time_s": self.tick * self.task["dt_s"]}
            if self.done[i]:
                frame.update(self.results[i])
                frame.update(tick=self.results[i]["ended_tick"],
                             time_s=self.results[i]["ended_tick"] * self.task["dt_s"])
            else:
                frame.update({name: values[i].tolist() for name, values in self.state.items()
                              if name not in {"bodies", "contacts"}})
                frame["bodies"] = {name: self.state["bodies"][name][i].tolist() for name in self.requested_bodies}
                frame["effective_target"] = self.applied_targets[i].tolist()
                frame["force_solve_tick"] = self.tick - 1 if self.tick else None
                frame["contacts"] = None
                if self.contact_requested:
                    frame["contacts"] = {"solve_tick": self.tick - 1 if self.tick else None,
                                         "records": self.state["contacts"][i]}
                if self.observations is not None:
                    frame = self.observations[i].frame(frame)
            frames.append(frame)
        return {"type": "frames", "episodes": frames, "done": all(self.done)}

    def log_frames(self, payload):
        """Append the exact encoded outgoing frames to the enabled observation logs.

        These are diagnostic evidence, separate from scoring arrays; reusing the
        wire bytes avoids serializing every frame a second time.
        """
        logs = [*(["contact_observations.jsonl"] if self.contact_requested and self.log_contact_observations else []),
                *(["controller_observations.jsonl"] if self.observations is not None else [])]
        for name in dict.fromkeys(logs):
            stream = self.observation_streams.get(name)
            if stream is None:
                stream = (self.output / name).open("ab")
                self.observation_streams[name] = stream
            stream.write(payload + b"\n")
            stream.flush()

    def finish(self, i, reason, detail=None, *, initialization_collision=None, _write_summary=True):
        if self.done[i]:
            return
        self.done[i] = True
        records = self.records[i]
        last_valid = int(self.last_valid[i]) if self.last_valid[i] >= 0 else None
        result = {"episode_id": self.ids[i], "seed": self.seeds[i], "reason": reason,
                  "detail": detail, "last_valid_tick": last_valid,
                  "last_recorded_tick": records[-1]["tick"] if records else None,
                  "ended_tick": self.tick, "elapsed_s": time.monotonic() - self.start_time,
                  "end_tick": self.task["end_tick"],
                  "coverage": 0.0 if last_valid is None else last_valid / self.task["end_tick"],
                  "complete": reason == "target_end"}
        if initialization_collision is not None:
            result["initialization_collision"] = initialization_collision
        self.results[i] = result
        directory = self.output / self.ids[i]
        if directory.exists():
            sample = self.samples[i]
            physics = self.physics
            if self.dr["enabled"]:
                write_json(directory / "randomization.json", {
                    "sample_id": sample.identity, "task_id": sample.task_id, "seed": sample.seed,
                    "dr_config_sha256": self.dr["sha256"], "observation_lag_s": sample.observation_lags(),
                    "observation_bias": sample.observation_biases(self.task),
                    "action_delays": self.action_queues[i].records if self.action_queues is not None else [],
                    **({"command_delay": self.manifest["command_delay"][self.ids[i]]}
                       if "command_delay" in self.manifest and active(self.dr, "command_delay") else {}),
                    "force_events": physics.force_events[i] if physics is not None and physics.samples is not None else [],
                    "physics_parameters": "../effective_physics.npz" if (self.output / "effective_physics.npz").is_file() else None,
                    "physics_row": i})
            if records:
                write_arrays(directory / "physical.npz",
                             {key: np.asarray([row[key] for row in records]) for key in records[0]},
                             exact=EXACT_RECORD_ARRAYS)
                # The JSONL stream only protects the frames of a run that dies before this point; once the NPZ
                # holds the same frames it is a duplicate.
                self.streams[i].close()
                (directory / "physical.jsonl").unlink()
            if self.finger_forces is not None:
                rows = self.force_rows[i]
                write_arrays(directory / FINGER_FORCES_FILE, {
                    "solve_tick": np.arange(len(rows), dtype=np.int64),
                    "normal_force_n": np.asarray(rows, dtype=np.float64).reshape(len(rows), len(self.finger_forces.regions)),
                    "regions": np.array(self.finger_forces.regions), "target_bodies": np.array(self.finger_forces.targets),
                    "dt_s": np.array(self.task["dt_s"]), "error": np.array(self.force_error or "")})
            if self.initial_inputs[i] is not None:
                commands = self.commands[i]
                write_arrays(directory / CONTROLS_FILE, {
                    "initial": self.initial_inputs[i],
                    "tick": np.asarray([tick for tick, _ in commands], dtype=np.int64),
                    "targets": np.asarray([row for _, row in commands], dtype=float).reshape(
                        len(commands), self.targets.shape[1])})
            write_json(directory / "result.json", result)
        if all(self.done):
            self.manifest["status"] = "finished"
        if _write_summary:
            self._summary()

    def fail_remaining(self, reason, detail=None):
        try:
            for i in range(len(self.ids)):
                self.finish(i, reason, detail, _write_summary=False)
        finally:
            self._summary()

    def close(self):
        error = None
        try:
            if self.physics is not None:
                self.physics.close()
        except BaseException as exc:
            error = exc
        streams = [*self.streams, *self.observation_streams.values()]
        for stream in streams:
            try:
                stream.close()
            except BaseException as exc:
                if error is None:
                    error = exc
        if error is not None:
            raise error
