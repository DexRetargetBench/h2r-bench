"""Bench-owned UniSim worlds. No method code or training environment is imported."""

from contextlib import contextmanager
from copy import deepcopy
import importlib.metadata
import json
import os
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET

import numpy as np

import h2r_io
from h2r_io.robot import POSE_UNIT

from ...preprocess.scene import compiled_parameters as base_parameters
from ...robots.model import compiled_parameters, joint_addresses, preserve_inertials, verify_parameters
from ..conditions import BACKENDS
from ..contacts import ContactSensors, FingerForces, SCHEMA, CAPACITY
from ..execution_config import resolve_mjwarp_capacity

TRACKED_FIELDS = ("pos", "quat", "linvel", "angvel")  # 13 values per body
QUATERNION_TOLERANCE = 1e-3  # A pose target's quaternion norm may differ from one by this much.
SERVO_GAINS = ("kp_translation", "kd_translation", "kp_rotation", "kd_rotation")


def host(value):
    """A backend array (NumPy, or a Torch tensor on any device) as a host NumPy array."""
    return value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)


@contextmanager
def preserve_xml_physics():
    """UniSim sensor injection loses maxhullvert in MjSpec.to_xml().

    Preserve authored hull limits, inertials and option precision in this process only.
    The installed library and the sealed input model remain untouched.
    """
    from unisim.backend.mujoco import xml

    original = xml._materialize_spec_xml
    materialized = []

    def export(spec, model_file):
        discard_visual = bool(spec.compiler.discardvisual)
        path = original(spec, model_file)
        tree = ET.parse(path)
        limits = {mesh.name: mesh.maxhullvert for mesh in spec.meshes}
        for mesh in tree.findall("asset/mesh"):
            if limits.get(mesh.get("name"), -1) >= 4:
                mesh.set("maxhullvert", str(limits[mesh.get("name")]))
        source = ET.parse(model_file).getroot()
        preserve_inertials(source, tree.getroot())
        option = source.find("option")
        if option is not None:
            current = tree.getroot().find("option")
            if current is not None:
                tree.getroot().remove(current)
            tree.getroot().insert(1, deepcopy(option))
        tree.write(path, encoding="unicode")
        materialized.append((Path(path).read_text(), discard_visual))
        return path

    xml._materialize_spec_xml = export
    try:
        yield materialized
    finally:
        xml._materialize_spec_xml = original


def _verify_model(model, task_path, task, *, discard_visual):
    """The running model must be the sealed task; only the physics step may be the evaluation's."""
    import mujoco

    expected = json.loads((task_path / "compiled.json").read_text())
    expected["base_scene"]["options"]["timestep"] = task["dt_s"]

    def parameters(compiled):
        base = base_parameters(compiled, expected["base_scene"]["structure"])
        base["geoms"] = {name: value for name, value in base["geoms"].items()
                         if name in expected["base_scene"]["geoms"]}
        return {"robot": compiled_parameters(compiled, task["semantics"]), "base_scene": base}

    def compare(actual, saved):
        for key in ("robot", "base_scene"):
            # Version changes can alter CCD semantics even when flag integers match.
            verify_parameters(actual[key], saved[key], key)

    source = mujoco.MjSpec.from_file(str(task_path / task["scene"]))
    source.option.timestep = task["dt_s"]
    compare(parameters(source.compile()), expected)
    # UniSim may discard non-colliding visual geoms. Compare that explicit
    # compiler optimization against the same original model, not against IDs.
    source.compiler.discardvisual = discard_visual
    actual = parameters(model)
    compare(actual, parameters(source.compile()))
    return actual


def add_support_sensors(model, task, sensors):
    """One `found` contact sensor per free object and static body: the table and fixed supports.

    Static geometry is every colliding geom welded to the world that belongs to neither the robot nor
    an object. The object's subtree includes its articulated parts. Returns {root body: sensor names}.
    """
    robot = {model.body(name).id for name in task["semantics"]["body_names"]}
    parts = {model.body(name).id for name in task["object"]["parts"].values()}
    colliding = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
    static = sorted({int(model.geom_bodyid[g]) for g in np.flatnonzero(colliding)
                     if model.body_weldid[model.geom_bodyid[g]] == 0
                     and model.geom_bodyid[g] not in robot | parts})
    result = {}
    for k, root in enumerate(root["body"] for root in task["object"]["roots"].values()):
        result[root] = []
        for body in static:
            name = f"h2r_support_{k}_{len(result[root])}"
            ET.SubElement(sensors, "contact", name=name, subtree1=root, body2=model.body(body).name,
                          data="found", reduce="none")
            result[root].append(name)
    return result


class _SensorLookup(dict):
    """Packed sensor views, falling back to one named UniSim sensor read."""

    def __init__(self, views, backend):
        super().__init__(views)
        self.backend = backend

    def __missing__(self, name):
        return self.backend.get_sensor_view(name)


class PhysicsBatch:
    """Independent CPU instances or GPU worlds with the same nominal task."""

    def __init__(self, task_path, task, simulator, count, output, *, workers=0,
                 observe_contacts=True, observe_robot_robot_contacts=True, movable_com=False,
                 support_contacts=False, finger_contacts=None, mjwarp_capacity=None):
        import mujoco
        from unisim import create_backend
        from unisim.inspection import mujoco_model_configuration
        from unisim.scene import SceneCfg

        if simulator not in BACKENDS:
            raise ValueError("Evaluation simulator must be mujoco or mjwarp")
        self.task, self.count, self.simulator = task, count, simulator
        self.names = task["semantics"]["joint_names"]
        self.bodies = task["observation"]["bodies"]
        # q layout (positions, targets) and v layout (velocities, forces) of the robot joints; a pose joint
        # is a free joint driven by UniSim's floating-root servo, every other joint by its own actuator.
        self.layout = h2r_io.joint_layout(task["semantics"])
        units = dict(zip(self.names, task["semantics"]["joint_units"]))
        self.pose_joints = [name for name in self.names if units[name] == POSE_UNIT]
        self.scalar_joints = [name for name in self.names if units[name] != POSE_UNIT]
        self.width = sum(q.stop - q.start for q, _ in self.layout.values())
        self.pose_servos = {name: task["semantics"]["pose_servos"][name] for name in self.pose_joints}
        self._pose_targets = {}  # The last target given to each pose servo.
        self.backend = None
        self.contacts = None
        self._readers = {}  # MuJoCo host-bridge plans: per-tick forces, on-demand contacts.
        self._views = {}  # MJWarp live device views.
        self._state_packs = {}  # MJWarp device readback plans, keyed by requested bodies.
        self._solve = None  # Last-solve observations, cached until the next solve.
        self._state_read = False  # Whether a snapshot followed the last solve.
        # Per-finger target-object forces for scoring; None without a finger binding.
        self.finger_forces = None
        self.randomization_fields = {}
        self.reset_fields = {}  # The randomization fields UniSim applies at reset.
        self.effective_models = None
        self.samples = None  # DR samples; None without DR.
        self.force_events = [[] for _ in range(count)]
        self.disturbance = None  # Held seed disturbance; None when disabled.
        self.force_bodies = ()
        self.force_object_ids = {}
        self._kinematics = {}  # Per-world scratch data for read-only object inertia.
        self.wrenches = np.zeros((count, 0, 6))  # world x force body x (force, torque)
        # Free-object root -> sensors counting its contacts with static geometry; only for gated pulses.
        self.support_sensors = {}
        collect_contacts = task["observation"]["contacts"] and observe_contacts
        if collect_contacts:
            if task["observation"]["contact_schema"] != SCHEMA:
                raise ValueError(f"Unsupported contact schema; expected {SCHEMA}")
        source = task_path / task["scene"]
        # The runtime-local copy carries the evaluation step and sensors; the sealed task stays untouched.
        tree = ET.parse(source)
        for node in tree.iter():
            if "file" in node.attrib:
                node.set("file", str((source.parent / node.get("file")).resolve()))
        option = tree.find("option")
        if option is None:
            option = ET.SubElement(tree.getroot(), "option")
        option.set("timestep", repr(task["dt_s"]))
        if movable_com:
            # A body whose inertial frame coincides with its own frame compiles as "simple":
            # MuJoCo then places its COM at the body origin regardless of body_ipos, and
            # mj_setConst rejects a moved COM. Object COM randomization must move the COM,
            # so object links compile as non-simple; the nominal inertials are unchanged.
            roots = {root["body"] for root in task["object"]["roots"].values()}
            for body in tree.iter("body"):
                if body.get("name") in roots:
                    for link in body.iter("body"):
                        link.set("simple", "false")
        sensors = tree.find("sensor")
        if sensors is None:
            sensors = ET.SubElement(tree.getroot(), "sensor")
        for actuator in task["semantics"]["actuator_names"]:
            ET.SubElement(sensors, "actuatorfrc", name=f"h2r_force_{actuator}", actuator=actuator)
        if support_contacts:
            self.support_sensors = add_support_sensors(mujoco.MjModel.from_xml_path(str(source)), task, sensors)
        if finger_contacts is not None:
            self.finger_forces = FingerForces(mujoco.MjModel.from_xml_path(str(source)), finger_contacts, sensors)
        if collect_contacts:
            self.contacts = ContactSensors(
                mujoco.MjModel.from_xml_path(str(source)), task["semantics"]["body_names"],
                list(task["object"]["parts"].values()), sensors, task["environment"],
                coverage=task["observation"]["contact_coverage"],
                observe_robot_robot_contacts=observe_robot_robot_contacts)
        # The UniSim model files are build intermediates: the task's compiled.json identifies the model.
        self._model_files = tempfile.TemporaryDirectory(prefix="h2r-model-")
        runtime = Path(self._model_files.name) / "runtime.xml"
        tree.write(runtime, encoding="unicode")
        options = {"tracked_body_names": self.bodies} if simulator == "mujoco" else {}
        if simulator == "mujoco" and workers:
            available = sorted(os.sched_getaffinity(0))
            if workers > len(available):
                raise ValueError(f"workers exceeds available CPU affinity ({len(available)})")
            options["cpu_ids"] = available[:workers]
        if simulator == "mjwarp":
            # Solver storage per world, set by the bench; an overflow raises on the step it happens instead of
            # silently dropping contacts or constraints.
            capacity = resolve_mjwarp_capacity(mjwarp_capacity)
            options.update(mjwarp_nconmax=capacity["nconmax"], mjwarp_njmax=capacity["njmax"],
                           mjwarp_overflow_check_interval=1)
        try:
            with preserve_xml_physics() as materialized:
                self.backend = create_backend(
                    simulator, scene=SceneCfg(model_file=str(runtime)), num_envs=count,
                    sim_dt=task["dt_s"], body_state_required=True,
                    base_name=next(iter(task["object"]["roots"].values()))["body"], **options,
                )
                self.backend.materialize()
            if len(materialized) != 1:
                raise RuntimeError("Expected one UniSim sensor-injected model")
            compiled_source = Path(self._model_files.name) / "materialized.xml"
            compiled_xml, discard_visual = materialized[0]
            compiled_source.write_text(compiled_xml)
            self.model = model = mujoco.MjModel.from_xml_path(str(compiled_source))
            self.kinematic_data = mujoco.MjData(model) if simulator == "mujoco" else None
            self.compiled = _verify_model(model, task_path, task, discard_visual=discard_visual)
            self.compiled["unisim_import"] = self.backend.get_import_report().to_dict()
            if simulator == "mjwarp":
                self.compiled["mjwarp_capacity"] = {**capacity, "overflow_check_interval": 1}
            self.compiled["contact_observation"] = {"enabled": False}
            if self.contacts is not None:
                self.compiled["contact_observation"] = {
                    "enabled": True,
                    "schema": SCHEMA, "capacity_per_body_pair": CAPACITY,
                    "coverage": self.contacts.coverage,
                    "pairs": self.contacts.pairs, "points": "body_local_at_solve",
                    "force": "world_on_body2", "timing": "last_physics_solve"}
            if self.finger_forces is not None:
                self.compiled["finger_contact_forces"] = self.finger_forces.metadata()
            effective = {field["field"]: field["effective"]
                         for field in self.compiled["unisim_import"]["fields"]}
            for name, expected in mujoco_model_configuration(model, mujoco).items():
                verify_parameters(effective[name], expected, f"unisim.{name}")
            self.q_indices, self.dq_indices = joint_addresses(model, task["semantics"])
            actuator_joints = list(self.backend.get_actuator_joint_names())
            if set(actuator_joints) != set(self.scalar_joints) or len(actuator_joints) != len(self.scalar_joints):
                raise ValueError("Evaluation actuators must control exactly the robot's scalar joints")
            self.ctrl_indices = [actuator_joints.index(n) for n in self.scalar_joints]
            # Each scalar joint's column in the q layout and in the v layout.
            self.scalar_columns = [self.layout[n][0].start for n in self.scalar_joints]
            self.scalar_force_columns = [self.layout[n][1].start for n in self.scalar_joints]
            # Per joint; a pose joint has no control range.
            self.scalar_rows = [self.names.index(n) for n in self.scalar_joints]
            self.ctrl_range = np.full((len(self.names), 2), np.nan)
            self.ctrl_range[self.scalar_rows] = np.asarray(self.backend.get_actuator_ctrl_range())[self.ctrl_indices]
            self.ctrl_limited = np.zeros(len(self.names), dtype=bool)
            self.ctrl_limited[self.scalar_rows] = model.actuator_ctrllimited[self.ctrl_indices].astype(bool)
            if self.pose_joints:
                self._configure_pose_servos()
            self.object_indices = [int(model.joint(n).qposadr[0]) for n in task["object"]["joints"].values()]
            self.object_vel_indices = [int(model.joint(n).dofadr[0]) for n in task["object"]["joints"].values()]
            self.force_sensors = [f"h2r_force_{model.actuator(i).name}" for i in self.ctrl_indices]
            # Each tracked body's 13 sensordata columns: pos, quat, linvel, angvel.
            self.body_columns = {body: np.concatenate([
                np.arange(sensor.adr[0], sensor.adr[0] + sensor.dim[0])
                for sensor in (model.sensor(f"track_{field}_w_{body}") for field in TRACKED_FIELDS)])
                for body in self.bodies}
            if simulator == "mujoco":
                import torch
                from unisim.backend.base import TensorIOSpec

                # Torch only stages small host packets here. Its default of one
                # thread per core makes each CPU copy cost milliseconds.
                torch.set_num_threads(1)
                groups = {"forces": self.force_sensors}
                if self.contacts is not None:
                    # Pose sensors are fetched individually, only for contacting bodies.
                    groups["contacts"] = self.contacts.pair_sensors
                if self.finger_forces is not None:
                    groups["finger_forces"] = self.finger_forces.names
                if self.support_sensors:
                    groups["support"] = [n for names in self.support_sensors.values() for n in names]
                # The plan requires a state field; current state is read separately in float64.
                self._readers = {key: self.backend.bind_host_bridge_io(TensorIOSpec(
                    state_fields=("qpos",), sensor_names=tuple(names), device="cpu"))
                    for key, names in groups.items()}
            self.device = self.backend.get_state_views("qpos")["qpos"].device
            if simulator == "mjwarp":
                import torch

                self._control_host = np.empty((count, model.nu), dtype=np.float64)
                self._control = torch.empty((count, model.nu), dtype=torch.float32, device=self.device)
            self.versions = {name: importlib.metadata.version(name) for name in
                             ("unisim-core", "mujoco", "mujoco-warp")}
        except Exception:
            self.close()
            raise

    def _configure_pose_servos(self):
        """Declare UniSim's floating-root servo on the body of every pose joint, with its nominal gains."""
        from unisim.floating_root_servo import FloatingRootServoConfig

        if not self.backend.get_tensor_capabilities().floating_root_servo:
            raise NotImplementedError(f"{self.simulator} has no floating-root servo for the robot's pose joints")
        for name, servo in self.pose_servos.items():
            kp_t, kd_t, kp_r, kd_r = (float(servo[key]) for key in SERVO_GAINS)
            self.backend.configure_floating_root_servo(FloatingRootServoConfig(
                body_name=servo["body"], kp_t=kp_t, kd_t=kd_t, kp_r=kp_r, kd_r=kd_r))
        self.compiled["pose_servos"] = {
            "implementation": "unisim floating_root_servo", "limits": None,
            "servos": {name: dict(servo) for name, servo in self.pose_servos.items()}}

    def configure_randomization(self, samples, output):
        from .physics_randomization import BENCH_FIELDS, sample_model, effective_model
        from ..randomization import active, force_bodies

        self.samples = samples
        rows = [sample_model(self.model, self.task, sample) for sample in samples]
        self.randomization_fields = {key: np.stack([row[key] for row in rows]) for key in rows[0]}
        # Fields the bench applies itself; the others are UniSim reset fields.
        self.reset_fields = {key: value for key, value in self.randomization_fields.items() if key not in BENCH_FIELDS}
        if "pose_servo_gains" in self.randomization_fields:
            gains = self.randomization_fields["pose_servo_gains"]  # worlds x pose joints x SERVO_GAINS
            for j, servo in enumerate(self.pose_servos.values()):
                self.backend.set_floating_root_servo_gains(servo["body"], **{
                    key: gains[:, j, k] for k, key in enumerate(("kp_t", "kd_t", "kp_r", "kd_r"))})
        capabilities = self.backend.get_dr_capabilities()
        missing = capabilities.get_unsupported_reset_terms(frozenset(self.reset_fields))
        if active(samples[0].dr, "object_force"):
            missing |= capabilities.get_unsupported_interval_terms({"body_force", "body_torque"})
        if missing:
            raise NotImplementedError(f"{self.simulator} does not support DR fields {sorted(missing)}")
        self.effective_models = [effective_model(self.model, {k: v for k, v in row.items() if k not in BENCH_FIELDS})
                                 for row in rows]
        bodies = force_bodies(self.task, samples[0].dr)
        if bodies:
            self._set_force_bodies(bodies)
        # Each free object has its own pulse schedule; a world lists them all, in time order.
        # `applied` is decided at a pulse's first tick and stays null for pulses the episode never reached.
        self.force_events = [sorted(({**event, "applied": None} for body in bodies
                                     for event in s.force_events(self.task["dt_s"], self.task["end_tick"], body)),
                                    key=lambda event: (event["start_tick"], event["body"])) for s in samples]
        self.lift_gate = bool(bodies) and samples[0].terms["object_force"]["only_when_lifted"]
        if self.lift_gate and set(self.support_sensors) != set(bodies):
            raise ValueError("Pulses only when lifted need the support contact sensors of every forced object")
        if self.randomization_fields:
            np.savez_compressed(Path(output) / "effective_physics.npz", **self.randomization_fields)
        self.compiled["randomization"] = {"parameters": "effective_physics.npz" if rows[0] else None,
                                           "sample_ids": [s.identity for s in samples], "verified": False}
        if bodies:
            self.compiled["randomization"]["object_force_gate"] = {
                "only_when_lifted": self.lift_gate,
                "support_sensors": self.support_sensors if self.lift_gate else {},
                "rule": "skip a pulse whose object touches static geometry at the last solve before its first tick"}

    def configure_disturbance(self, samples, disturbance, hold_ticks):
        """Held seed disturbance on every free object; independent of DR and of the method."""
        missing = self.backend.get_dr_capabilities().get_unsupported_interval_terms({"body_force", "body_torque"})
        if missing:
            raise NotImplementedError(f"{self.simulator} does not support disturbance fields {sorted(missing)}")
        self._set_force_bodies(tuple(root["body"] for root in self.task["object"]["roots"].values()))
        self.disturbance = {**disturbance, "hold_ticks": hold_ticks}
        self.disturbance_samples = samples
        self.disturbance_segments = [[] for _ in samples]

    def _set_force_bodies(self, bodies):
        """Free-object roots that receive wrenches; every source uses the same task order."""
        if self.force_bodies and self.force_bodies != bodies:
            raise ValueError("Force sources disagree on the free-object roots")
        self.force_bodies = bodies
        # A wrench accelerates its whole object: the root body and its articulated parts.
        for name in bodies:
            ids = {self.model.body(name).id}
            for body in range(1, self.model.nbody):
                if self.model.body_parentid[body] in ids:
                    ids.add(body)
            self.force_object_ids[name] = sorted(ids)
        self.wrenches = np.zeros((self.count, len(bodies), 6))
        import torch

        self._force_body_ids = torch.tensor(self.backend.get_body_ids(list(bodies)), dtype=torch.int64)
        self._force_payloads = tuple(torch.empty((self.count, len(bodies), 3), dtype=torch.float32)
                                     for _ in range(2))

    def _object_inertias(self, i):
        """Total mass and world-frame inertia about the combined CoM of each forced object, at world i's pose."""
        import mujoco

        model = self.model if self.effective_models is None else self.effective_models[i]
        if i not in self._kinematics:
            self._kinematics[i] = mujoco.MjData(model)
        data = self._kinematics[i]
        data.qpos[:] = self.qpos[i]
        mujoco.mj_kinematics(model, data)
        result = {}
        for name in self.force_bodies:
            ids = self.force_object_ids[name]
            masses = model.body_mass[ids]
            centers = data.xipos[ids]
            offsets = centers - np.average(centers, weights=masses, axis=0)
            rotation = data.ximat[ids].reshape(-1, 3, 3)
            inertia = ((rotation * model.body_inertia[ids, None, :]) @ rotation.transpose(0, 2, 1)).sum(axis=0)
            for mass, offset in zip(masses, offsets):
                inertia += mass * (np.dot(offset, offset) * np.eye(3) - np.outer(offset, offset))
            result[name] = masses.sum(), inertia
        return result

    def _disturbance_wrenches(self, i, tick):
        """The held wrenches of world i's current segment, sampled and converted at its first tick."""
        hold = self.disturbance["hold_ticks"]
        segments = self.disturbance_segments[i]
        if not segments or segments[-1]["start_tick"] != tick - tick % hold:
            inertias = self._object_inertias(i)
            linear, angular, wrench = (np.zeros((len(self.force_bodies), n)) for n in (3, 3, 6))
            for k, body in enumerate(self.force_bodies):
                linear[k], angular[k] = self.disturbance_samples[i].disturbance(body, tick // hold, self.disturbance)
                mass, inertia = inertias[body]
                wrench[k] = np.r_[mass * linear[k], inertia @ angular[k]]
            segments.append({"start_tick": tick - tick % hold, "linear_acceleration": linear,
                             "angular_acceleration": angular, "wrench": wrench})
        return segments[-1]["wrench"]

    def disturbance_record(self, i):
        """Arrays of the disturbance segments world i actually received (world-frame N and N·m)."""
        segments = self.disturbance_segments[i]
        shape = (0, len(self.force_bodies))
        return {"bodies": np.array(self.force_bodies), "hold_ticks": np.array(self.disturbance["hold_ticks"]),
                "start_tick": np.array([s["start_tick"] for s in segments], dtype=np.int64),
                **{key: (np.stack([s[key] for s in segments]) if segments
                         else np.zeros((*shape, 6 if key == "wrench" else 3)))
                   for key in ("linear_acceleration", "angular_acceleration", "wrench")}}

    def initialization(self, targets, env_index=0):
        """Check one proposed robot pose against bench-owned state and contact rules."""
        import mujoco

        values = self.targets(targets)
        model = self.model if self.effective_models is None else self.effective_models[env_index]
        q = self.default_qpos()
        for name in self.scalar_joints:  # A pose joint is a free joint: it has no range.
            joint, value = model.joint(name), values[self.layout[name][0].start]
            if joint.limited[0] and not joint.range[0] - 1e-6 <= value <= joint.range[1] + 1e-6:
                raise ValueError(f"Initial joint outside mechanical range: {name}")
        q[self.q_indices] = values
        # Read-only feasibility calculation, never a replacement for evaluation stepping.
        data = mujoco.MjData(model)
        data.qpos[:] = q
        mujoco.mj_forward(model, data)
        from ..initialization import check_initial_collisions
        check_initial_collisions(model, data, self.task["initialization"]["max_penetration_m"])
        return q

    def initialize(self, qpos):
        import torch
        from unisim.dr.types import TensorResetRandomizationPayload

        q = torch.tensor(np.asarray(qpos), dtype=torch.float32, device=self.device)
        dq = torch.zeros((self.count, self.model.nv), dtype=torch.float32, device=self.device)
        payload = TensorResetRandomizationPayload(**{
            key: torch.tensor(value, dtype=torch.float32, device=self.device)
            for key, value in self.reset_fields.items()}) if self.reset_fields else None
        if self.simulator == "mjwarp":
            # The selected-row tensor reset may publish only lazy kinematics.
            # Initial contact/force observations require a full forward solve.
            self.backend.set_state_tensor_mask(
                torch.ones(self.count, dtype=torch.bool, device=self.device),
                q, dq, randomization=payload, full_refresh=True)
        else:
            self.backend.set_state_tensor(torch.arange(self.count, device=self.device), q, dq,
                                          randomization=payload)
        if self.samples is not None:
            from .physics_randomization import verify_runtime
            self.compiled["randomization"].update(verify_runtime(self.backend, self.simulator, self.reset_fields))
            if "pose_servo_gains" in self.randomization_fields:
                self.compiled["randomization"]["pose_servo_gains"] = self._verify_pose_servo_gains()
            self.compiled["randomization"]["verified"] = True
        self._solve, self._state_read = None, False

    def _verify_pose_servo_gains(self):
        """Read back every world's servo gains from UniSim against the sampled ones."""
        expected = self.randomization_fields["pose_servo_gains"]
        for j, (name, servo) in enumerate(self.pose_servos.items()):
            batch = self.backend.get_floating_root_servo_gains(servo["body"])
            actual = np.stack([host(getattr(batch, key)) for key in ("kp_t", "kd_t", "kp_r", "kd_r")], axis=1)
            np.testing.assert_allclose(actual, expected[:, j], rtol=2e-6, atol=0,
                                       err_msg=f"DR runtime pose servo gains of {name}")
        return {"source": "UniSim get_floating_root_servo_gains", "verified": True, "rtol": 2e-6}

    def default_qpos(self):
        q = np.array(self.backend.get_keyframe_qpos("reference_initial"))
        # The first reference frame owns the object start state.
        initial = self.task["initialization"]
        for name, root in self.task["object"]["roots"].items():
            index = int(self.model.joint(root["joint"]).qposadr[0])
            q[index:index + 7] = initial["object_roots"][name]
        for semantic, joint in self.task["object"]["joints"].items():
            q[int(self.model.joint(joint).qposadr[0])] = initial["object_joints"][semantic]
        return q

    def targets(self, targets):
        """Named targets as one q-layout row: a number per scalar joint, a world pose per pose joint.

        A pose is seven real numbers, x, y, z, qw, qx, qy, qz; its quaternion must have unit length within
        QUATERNION_TOLERANCE and is normalized (`target_input` then `normalized_targets`).
        """
        return self.normalized_targets(self.target_input(targets))

    def target_input(self, targets):
        """The named targets as one q-layout row, rounded to float32 as the controls are applied.

        This row is what a rollout records as the controller's command: sending it again gives the same
        normalized targets bit for bit.
        """
        if not isinstance(targets, dict) or set(targets) != set(self.names):
            raise ValueError("Targets must name every robot joint exactly once")

        def real(value):
            return not isinstance(value, bool) and isinstance(value, (int, float))

        if any(not real(targets[n]) for n in self.scalar_joints):
            raise ValueError("Joint targets must be real numbers")
        if any(not isinstance(targets[n], (list, tuple)) or len(targets[n]) != 7 or not all(map(real, targets[n]))
               for n in self.pose_joints):
            raise ValueError("Pose targets must list seven real numbers: x, y, z, qw, qx, qy, qz")
        try:
            values = np.empty(self.width)
            for name in self.names:
                values[self.layout[name][0]] = targets[name]
            with np.errstate(over="ignore"):
                representable = np.isfinite(values.astype(np.float32)).all()
        except OverflowError:
            representable = False
        if not representable:
            raise ValueError("Joint targets must be finite and representable by UniSim float32 controls")
        return values.astype(np.float32).astype(float)

    def normalized_targets(self, values):
        """A `target_input` row with each pose's quaternion checked and normalized (a new row)."""
        values = np.array(values, dtype=float)
        for name in self.pose_joints:
            quaternion = values[self.layout[name][0]][3:]
            norm = np.linalg.norm(quaternion)
            if abs(norm - 1) > QUATERNION_TOLERANCE:
                raise ValueError(f"The pose target of {name} needs a unit quaternion (norm {norm:.6g})")
            values[self.layout[name][0].start + 3:self.layout[name][0].stop] = quaternion / norm
        return values

    def effective_targets(self, values):
        """Targets as executed: scalar targets clipped to a limited control range; poses as given."""
        values = np.array(values, dtype=float)
        columns, rows = self.scalar_columns, self.scalar_rows
        values[..., columns] = np.where(self.ctrl_limited[rows], np.clip(values[..., columns], *self.ctrl_range[rows].T),
                                        values[..., columns])
        return values

    def step(self, targets):
        import torch

        ctrl = self._control_host if self.simulator == "mjwarp" else np.empty((self.count, self.model.nu))
        ctrl[:, self.ctrl_indices] = targets[:, self.scalar_columns]
        for name, servo in self.pose_servos.items():
            pose = targets[:, self.layout[name][0]]
            if name not in self._pose_targets or not np.array_equal(pose, self._pose_targets[name]):
                self.backend.set_floating_root_servo_target(servo["body"], pose)
                self._pose_targets[name] = pose.copy()
        if self.simulator == "mjwarp":
            self._control.copy_(torch.from_numpy(ctrl))
            control = self._control
        else:
            control = torch.tensor(ctrl, dtype=torch.float32, device=self.device)
        result = self.backend.step_tensor(control, 1)
        if result is not None and result.get("completion") is not None:
            result["completion"].wait_before_read()
        self._solve, self._state_read = None, False

    def apply_forces(self, tick, done):
        """World-frame wrench at each forced object's root CoM: DR pulses plus the held seed disturbance.

        Accelerations become forces and torques with the object's total mass and combined
        inertia at the configuration where a pulse or disturbance segment starts.
        """
        import torch
        from unisim.dr.types import IntervalRandomizationPlan, IntervalTermOp
        from ..randomization import active

        self.wrenches.fill(0)
        pulses = self.samples is not None and active(self.samples[0].dr, "object_force")
        if not self.force_bodies or not (pulses or self.disturbance is not None):
            return
        supported = None
        for i in range(self.count):
            if done[i]:
                continue
            for event in self.force_events[i] if pulses else ():
                if not event["start_tick"] <= tick < event["end_tick"]:
                    continue
                if event["applied"] is None:
                    # Decided once at onset: a skipped pulse is dropped, never postponed.
                    if self.lift_gate and supported is None:
                        supported = self._support_contacts()
                    event["applied"] = not (self.lift_gate and supported[event["body"]][i])
                if not event["applied"]:
                    continue
                if "wrench" not in event:
                    mass, inertia = self._object_inertias(i)[event["body"]]
                    event["wrench"] = np.r_[mass * np.array(event["linear_acceleration"]),
                                             inertia @ event["angular_acceleration"]].tolist()
                self.wrenches[i, self.force_bodies.index(event["body"])] += event["wrench"]
            if self.disturbance is not None:
                self.wrenches[i] += self._disturbance_wrenches(i, tick)
        # Wrenches are sampled on the host. UniSim's host tensor payload stages
        # the complete N-world wrench without relying on its GPU host-cache flag.
        for payload, values in zip(self._force_payloads, (self.wrenches[..., :3], self.wrenches[..., 3:])):
            payload.copy_(torch.from_numpy(values))
        force, torque = self._force_payloads
        self.backend.apply_interval_randomization(IntervalRandomizationPlan(ops=(
            IntervalTermOp("body_force", force, self._force_body_ids),
            IntervalTermOp("body_torque", torque, self._force_body_ids))))

    def _support_contacts(self):
        """Per forced object, whether each world's last solve had it touching static geometry."""
        if self.simulator == "mujoco":
            values = self._readers["support"].read_state_sensors()
            read = lambda name: np.asarray(values[name].numpy())
        else:
            if "support" not in self._views:
                self._views["support"] = {n: self.backend.get_sensor_view(n)
                                          for names in self.support_sensors.values() for n in names}
            read = lambda name: self._views["support"][name].detach().cpu().numpy()
        result = {}
        for body, names in self.support_sensors.items():
            result[body] = np.zeros(self.count, dtype=bool)
            for name in names:
                result[body] |= read(name).reshape(self.count, -1)[:, 0] > 0
        return result

    def snapshot(self, *, bodies=(), forces=False, contacts=False):
        """Post-integration state; named body states and last-solve data on request.

        qpos, qvel and physics time are always read. Last-solve actuator forces
        and contacts are cached until the next solve. MJWarp's body-state read
        refreshes frame sensors to the final qpos, so contacts must be requested
        by the first snapshot after a solve.
        """
        if contacts and self.contacts is None:
            raise ValueError("Contact observations are disabled for this evaluation")
        if self._solve is None:
            self._solve = {}
        if contacts and "contacts" not in self._solve and self._state_read:
            raise RuntimeError("Contacts must be requested by the first snapshot after a solve")
        if contacts and "contacts" not in self._solve:
            self._solve["contacts"] = self.contacts.read(self._contact_sensors(), self.count)
        if forces and "actuator_force" not in self._solve:
            self._solve["actuator_force"] = self._read_forces()
        bodies = tuple(bodies)
        qpos, qvel, physics_time, tracked = self._read_state(bodies)
        self._state_read = True
        self.qpos, self.qvel = qpos, qvel
        result = {"robot_q": qpos[:, self.q_indices], "robot_dq": qvel[:, self.dq_indices],
                  "object_q": qpos[:, self.object_indices], "object_dq": qvel[:, self.object_vel_indices],
                  "physics_time_s": physics_time.reshape(self.count),
                  "bodies": {body: tracked[:, 13 * i:13 * (i + 1)] for i, body in enumerate(bodies)}}
        for key, wanted in (("actuator_force", forces), ("contacts", contacts)):
            if wanted:
                result[key] = self._solve[key]
        return result

    def read_finger_forces(self):
        """[worlds, fingers] compressive normal forces on the target parts at the last solve.

        Read before the first snapshot after a solve, like contacts; cached until the next solve.
        """
        if self._solve is None:
            self._solve = {}
        if "finger_forces" not in self._solve:
            if self._state_read:
                raise RuntimeError("Finger forces must be read before the first snapshot after a solve")
            if self.simulator == "mujoco":
                sensors = self._readers["finger_forces"].read_state_sensors()
            else:
                if "finger_forces" not in self._views:
                    self._views["finger_forces"] = {n: self.backend.get_sensor_view(n) for n in self.finger_forces.names}
                sensors = self._views["finger_forces"]
            self._solve["finger_forces"] = self.finger_forces.read(sensors, self.count)
        return self._solve["finger_forces"]

    def _read_forces(self):
        """Last-solve forces in the v layout: actuator forces, and the servo wrench of each pose joint
        (world force at the body origin, body-frame torque)."""
        if self.simulator == "mujoco":
            sensors = self._readers["forces"].read_state_sensors()
            forces = np.concatenate([sensors[name].numpy() for name in self.force_sensors], axis=1)
        else:
            import torch

            if "forces" not in self._views:
                self._views["forces"] = [self.backend.get_sensor_view(n) for n in self.force_sensors]
            forces = torch.cat(self._views["forces"], dim=1).cpu().numpy()
        if not self.pose_joints:
            return forces
        result = np.zeros((self.count, sum(v.stop - v.start for _, v in self.layout.values())))
        result[:, self.scalar_force_columns] = forces
        for name, servo in self.pose_servos.items():
            wrench = self.backend.get_floating_root_servo_wrench(servo["body"])
            result[:, self.layout[name][1]] = np.concatenate([host(wrench.force), host(wrench.torque)], axis=1)
        return result

    def _contact_sensors(self):
        if self.simulator == "mujoco":
            return _SensorLookup(self._readers["contacts"].read_state_sensors(), self.backend)
        if "contacts" not in self._views:
            self._views["contacts"] = {n: self.backend.get_sensor_view(n) for n in self.contacts.names}
        return self._views["contacts"]

    def _read_state(self, bodies):
        """Current qpos, qvel, time and the 13-value states of the named bodies."""
        columns = (np.concatenate([self.body_columns[b] for b in bodies]) if bodies
                   else np.empty(0, dtype=int))
        if self.simulator == "mjwarp":
            import torch

            # The device state itself, including immediately after reset.
            # Only a body-state read refreshes the tracked sensors.
            fields = self.backend.get_state_views(("qpos", "qvel", "time", *(("sensordata",) if bodies else ())))
            if bodies not in self._state_packs:
                index = torch.as_tensor(columns, dtype=torch.int64, device=fields["qpos"].device)
                packed = torch.empty((self.count, fields["qpos"].shape[1] + fields["qvel"].shape[1] + 1
                                      + len(columns)), dtype=fields["qpos"].dtype, device=fields["qpos"].device)
                self._state_packs[bodies] = index, packed
            index, packed = self._state_packs[bodies]
            q_end = fields["qpos"].shape[1]
            v_end = q_end + fields["qvel"].shape[1]
            packed[:, :q_end].copy_(fields["qpos"])
            packed[:, q_end:v_end].copy_(fields["qvel"])
            packed[:, v_end:v_end + 1].copy_(fields["time"].reshape(self.count, 1))
            if bodies:
                torch.index_select(fields["sensordata"], 1, index, out=packed[:, v_end + 1:])
            host = packed.cpu().numpy()
            return host[:, :q_end], host[:, q_end:v_end], host[:, v_end:v_end + 1], host[:, v_end + 1:]
        import mujoco

        state = self.backend.get_physics_state_layout().split_state(self.backend.get_physics_state())
        tracked = np.empty((self.count, len(columns)))
        if bodies:
            # Body states in float64 from the current qpos/qvel (UniSim's sensor
            # mirror is float32). A separate kinematic data object leaves solver
            # state, warmstart, contacts and last-solve forces unchanged.
            data = self.kinematic_data
            for i, (q, dq) in enumerate(zip(state.qpos, state.qvel)):
                data.qpos[:], data.qvel[:] = q, dq
                mujoco.mj_kinematics(self.model, data)
                mujoco.mj_comPos(self.model, data)
                mujoco.mj_comVel(self.model, data)
                mujoco.mj_sensorPos(self.model, data)
                mujoco.mj_sensorVel(self.model, data)
                tracked[i] = data.sensordata[columns]
        return state.qpos.copy(), state.qvel.copy(), state.time, tracked

    def close(self):
        for reader in self._readers.values():
            reader.close()
        self._readers = {}
        if self.backend is not None:
            self.backend.close()
            self.backend = None
        if getattr(self, "_model_files", None) is not None:
            self._model_files.cleanup()
            self._model_files = None
