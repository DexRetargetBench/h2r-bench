"""The experimental MotrixSim backend: UniSim's CPU adapter on a scene exported from the sealed MuJoCo model.

MuJoCo compiles and verifies the sealed scene, admits the initial pose and turns joint states into body states.
MotrixSim alone advances the state. What it cannot take from the scene is listed in the run's `native_physics.json`.
"""

import importlib.metadata
import os
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation

import h2r_io
from h2r_io.files import write_json
from ...robots.model import joint_addresses
from .unisim import POSE_UNIT, PhysicsBatch, _verify_model

# MotrixSim's default solver. The scene's 20 iterations are meant for MuJoCo's Newton solver and leave PGS
# unconverged in a grasp; more than 100 changed nothing in the grasps tried.
SOLVER, ITERATIONS = "PGS", 100
DIFFERENCES = (
    "MotrixSim has no counterpart of option cone, impratio, integrator, solver and iterations.",
    "The wrist servo's wrench is held over one physics step, as in UniSim's MuJoCo servo; joint servos are native.",
    "actuator_force is the source servo law at the state before the step, not a readback.")


def numbers(values):
    return " ".join(format(float(x), ".17g") for x in np.asarray(values).reshape(-1))


def geom_name(model, index):
    return model.geom(index).name or f"h2r_geom_{index}"


def hull_vertices(model, mesh):
    """The vertices of a mesh's compiled convex hull (all its vertices if none was built), in the geom frame."""
    start, count = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
    vertices, address = model.mesh_vert[start:start + count].copy(), int(model.mesh_graphadr[mesh])
    if address >= 0:  # Convex graph: vertex count, face count, edge offsets, vertex ids.
        count = int(model.mesh_graph[address])
        vertices = vertices[model.mesh_graph[address + 2 + count:address + 2 + 2 * count]]
    return vertices


def collision_geoms(model):
    collision = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
    collision[model.pair_geom1] = collision[model.pair_geom2] = True
    return np.flatnonzero(collision)


def collision_candidates(model):
    """Whether MuJoCo may collide each pair of collision geoms: masks, welds, parents, excludes, explicit pairs."""
    import mujoco

    geoms = collision_geoms(model)
    excluded = set(model.exclude_signature)
    explicit = {tuple(sorted(pair)) for pair in zip(model.pair_geom1, model.pair_geom2)}
    filter_parent = not (model.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_FILTERPARENT)
    result = {}
    for offset, first in enumerate(geoms):
        for second in geoms[:offset]:
            a, b = sorted([int(model.geom_bodyid[first]), int(model.geom_bodyid[second])])
            wa, wb = model.body_weldid[[a, b]]
            allowed = bool((model.geom_contype[first] & model.geom_conaffinity[second])
                           or (model.geom_contype[second] & model.geom_conaffinity[first])) and wa != wb
            if filter_parent and wa and wb and (model.body_weldid[model.body_parentid[wa]] == wb
                                               or model.body_weldid[model.body_parentid[wb]] == wa):
                allowed = False
            if ((a << 16) + b) in excluded:
                allowed = False
            result[int(first), int(second)] = allowed or tuple(sorted([first, second])) in explicit
    return result


class JointServos:
    """The source's servo law on the scalar joints, for the recorded forces."""

    def __init__(self, model):
        import mujoco

        self.model = model
        self.joints = model.actuator_trnid[:, 0].astype(int)
        gear = np.tile([1., 0., 0., 0., 0., 0.], (model.nu, 1))
        if (not model.nu or len(set(self.joints)) != model.nu
                or np.any(model.actuator_trntype != mujoco.mjtTrn.mjTRN_JOINT)
                or np.any(model.actuator_dyntype != mujoco.mjtDyn.mjDYN_NONE)
                or np.any(model.actuator_gaintype != mujoco.mjtGain.mjGAIN_FIXED)
                or np.any(model.actuator_biastype != mujoco.mjtBias.mjBIAS_AFFINE)
                or not np.array_equal(model.actuator_gear, gear)):
            raise NotImplementedError("motrixsim needs one stateless unit-gear servo per scalar joint")
        self.q, self.dq = model.jnt_qposadr[self.joints], model.jnt_dofadr[self.joints]
        self.gain, self.bias = model.actuator_gainprm[:, 0].copy(), model.actuator_biasprm[:, :3].copy()
        # A unit gear makes the actuator's and the joint's force limit the same quantity.
        self.limit = np.tile([-np.inf, np.inf], (model.nu, 1))
        for limited, bounds in ((model.actuator_forcelimited, model.actuator_forcerange),
                                (model.jnt_actfrclimited[self.joints], model.jnt_actfrcrange[self.joints])):
            rows = limited.astype(bool)
            self.limit[rows] = np.stack([np.maximum(self.limit[rows, 0], bounds[rows, 0]),
                                         np.minimum(self.limit[rows, 1], bounds[rows, 1])], axis=1)

    def forces(self, ctrl, qpos, qvel):
        m = self.model
        ctrl = np.where(m.actuator_ctrllimited, np.clip(ctrl, *m.actuator_ctrlrange.T), ctrl)
        return np.clip(ctrl * self.gain + self.bias[:, 0] + qpos[:, self.q] * self.bias[:, 1]
                       + qvel[:, self.dq] * self.bias[:, 2], *self.limit.T)


def bounding_box(vertices):
    """Centre, axes (columns, right-handed) and half extents of the box along the vertices' principal axes."""
    axes = np.linalg.svd(vertices - vertices.mean(axis=0), full_matrices=False)[2].T
    axes[:, 2] = np.cross(axes[:, 0], axes[:, 1])
    low, high = (vertices @ axes).min(axis=0), (vertices @ axes).max(axis=0)
    return axes @ ((low + high) / 2), axes, (high - low) / 2


def export_scene(source, model, directory, boxes=()):
    """Write the scene with every compiled physical parameter spelled out and hulls as the collision meshes.

    MotrixSim then depends neither on MuJoCo's defaults nor on its mesh processing. Visual geometry is left out.
    The mesh geoms named in `boxes` become their bounding boxes.
    """
    import mujoco

    tree = ET.parse(source)
    root = tree.getroot()
    if (model.neq or model.ntendon or model.nflex or model.nplugin or model.nmocap
            or np.any(model.jnt_type == mujoco.mjtJoint.mjJNT_BALL) or np.any(model.jnt_actgravcomp)
            or model.opt.density or model.opt.viscosity):
        raise NotImplementedError("motrixsim supports no equality, tendon, flex, plugin, mocap, ball joint, "
                                  "actuator gravity compensation or fluid")
    servos = JointServos(model)
    option = root.find("option")
    if option is None:
        option = ET.SubElement(root, "option")
    option.attrib.clear()
    option.attrib.update(timestep=numbers(model.opt.timestep), gravity=numbers(model.opt.gravity), solver=SOLVER,
                         iterations=str(ITERATIONS), tolerance=numbers(model.opt.tolerance))
    for flag in list(option):
        option.remove(flag)
    collision = set(collision_geoms(model).tolist())
    for tag in ("asset", "default", "sensor", "size", "visual", "keyframe"):
        for node in root.findall(tag):
            root.remove(node)
    assets = ET.SubElement(root, "asset")
    meshes = {int(model.geom_dataid[i]) for i in collision if model.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH}
    for mesh in sorted(meshes):
        vertices = hull_vertices(model, mesh)
        try:
            hull = ConvexHull(vertices)
        except QhullError as error:
            raise NotImplementedError(f"motrixsim needs collision hulls with a volume: {model.mesh(mesh).name}") from error
        faces = hull.simplices.copy()
        for i, (a, b, c) in enumerate(vertices[faces]):
            if np.dot(np.cross(b - a, c - a), hull.equations[i, :3]) < 0:
                faces[i] = faces[i, ::-1]
        path = Path(directory) / f"hull-{mesh}.obj"
        path.write_text("".join(f"v {numbers(v)}\n" for v in vertices)
                        + "".join("f " + " ".join(str(int(x) + 1) for x in face) + "\n" for face in faces))
        ET.SubElement(assets, "mesh", name=f"h2r_hull_{mesh}", file=str(path.resolve()))

    world = root.find("worldbody")
    for body in world.iter("body"):
        index = model.body(body.get("name")).id
        body.attrib.clear()
        body.attrib.update(name=model.body(index).name, pos=numbers(model.body_pos[index]),
                           quat=numbers(model.body_quat[index]), gravcomp=numbers(model.body_gravcomp[index]))
        for node in body.findall("inertial"):
            body.remove(node)
        if model.body_mass[index] > 0:
            ET.SubElement(body, "inertial", pos=numbers(model.body_ipos[index]), quat=numbers(model.body_iquat[index]),
                          mass=numbers(model.body_mass[index]), diaginertia=numbers(model.body_inertia[index]))
        for node in [*body.findall("joint"), *body.findall("freejoint")]:
            joint = model.joint(node.get("name")).id
            dof, kind = int(model.jnt_dofadr[joint]), int(model.jnt_type[joint])
            node.tag = "joint"
            node.attrib.clear()
            node.attrib.update(name=model.joint(joint).name, type={0: "free", 2: "slide", 3: "hinge"}[kind])
            if kind == mujoco.mjtJoint.mjJNT_FREE:
                if any(np.any(x[dof:dof + 6]) for x in (model.dof_damping, model.dof_frictionloss, model.dof_armature)):
                    raise NotImplementedError("motrixsim needs free joints without damping, dry friction and armature")
                continue
            if model.qpos0[model.jnt_qposadr[joint]] != 0:
                raise NotImplementedError("motrixsim needs scalar joints with a zero reference")
            node.attrib.update(pos=numbers(model.jnt_pos[joint]), axis=numbers(model.jnt_axis[joint]),
                               damping=numbers(model.dof_damping[dof]), armature=numbers(model.dof_armature[dof]),
                               frictionloss=numbers(model.dof_frictionloss[dof]),
                               stiffness=numbers(model.jnt_stiffness[joint]),
                               springref=numbers(model.qpos_spring[model.jnt_qposadr[joint]]),
                               limited="true" if model.jnt_limited[joint] else "false",
                               margin=numbers(model.jnt_margin[joint]),
                               solreflimit=numbers(model.jnt_solref[joint]),
                               solimplimit=numbers(model.jnt_solimp[joint]),
                               solreffriction=numbers(model.dof_solref[dof]),
                               solimpfriction=numbers(model.dof_solimp[dof]))
            if model.jnt_limited[joint]:  # MotrixSim checks a range even when it is not limited.
                node.set("range", numbers(model.jnt_range[joint]))
    for parent in [world, *world.iter("body")]:
        body = 0 if parent is world else model.body(parent.get("name")).id
        geoms, indices = parent.findall("geom"), np.flatnonzero(model.geom_bodyid == body)
        if len(indices) != len(geoms):
            raise ValueError("The scene's geoms changed while MuJoCo compiled them")
        for geom, index in zip(geoms, indices.tolist()):
            if index not in collision:
                parent.remove(geom)
                continue
            kind = mujoco.mjtGeom(int(model.geom_type[index]))
            geom.attrib.clear()
            geom.attrib.update(name=geom_name(model, index), type=kind.name.removeprefix("mjGEOM_").lower(),
                               size=numbers(model.geom_size[index]), contype=str(int(model.geom_contype[index])),
                               conaffinity=str(int(model.geom_conaffinity[index])),
                               condim=str(int(model.geom_condim[index])), priority=str(int(model.geom_priority[index])),
                               **{key: numbers(getattr(model, f"geom_{key}")[index]) for key in (
                                   "pos", "quat", "friction", "solref", "solimp", "solmix", "margin", "gap")})
            if geom.get("name") in boxes:
                center, axes, half = bounding_box(hull_vertices(model, int(model.geom_dataid[index])))
                frame = Rotation.from_quat(model.geom_quat[index, [1, 2, 3, 0]])
                quat = (frame * Rotation.from_matrix(axes)).as_quat()[[3, 0, 1, 2]]
                geom.attrib.update(type="box", size=numbers(half), quat=numbers(quat),
                                   pos=numbers(model.geom_pos[index] + frame.apply(center)))
            elif kind == mujoco.mjtGeom.mjGEOM_MESH:
                geom.set("mesh", f"h2r_hull_{int(model.geom_dataid[index])}")
        for tag in ("site", "camera", "light"):
            for node in parent.findall(tag):
                parent.remove(node)
    compiler = root.find("compiler")
    if compiler is not None:
        compiler.attrib.clear()
        compiler.set("angle", "radian")
    actuators = root.find("actuator")
    actuators.clear()
    for i in range(model.nu):
        limited = np.isfinite(servos.limit[i]).all()
        ET.SubElement(actuators, "general", name=model.actuator(i).name, joint=model.joint(int(servos.joints[i])).name,
                      biastype="affine", gainprm=numbers(servos.gain[i]), biasprm=numbers(servos.bias[i]),
                      ctrllimited="false", forcelimited="true" if limited else "false",
                      **({"forcerange": numbers(servos.limit[i])} if limited else {}))
    path = Path(directory) / "scene.xml"
    tree.write(path, encoding="unicode")
    return path


def audit(source, native, data, boxes=()):
    """Compare what MotrixSim loaded with the compiled source; raise on a difference."""
    def compare(name, requested, effective, atol=2e-7):
        a, b = np.asarray(requested, dtype=float), np.asarray(effective, dtype=float)
        if a.shape != b.shape or not np.allclose(a, b, rtol=2e-5, atol=atol):
            raise ValueError(f"motrixsim physics differs: {name}: {a} != {b}")

    compare("timestep", source.opt.timestep, native.options.timestep)
    compare("gravity", source.opt.gravity, np.reshape(native.options.gravity, 3))
    for j in np.flatnonzero(source.jnt_type != 0):
        joint, v = native.get_joint(source.joint(j).name), source.jnt_dofadr[j]
        for field, expected, actual in (
                ("axis", source.jnt_axis[j], joint.axis), ("armature", source.dof_armature[v], joint.armature),
                ("frictionloss", source.dof_frictionloss[v], joint.frictionloss),
                ("damping", source.dof_damping[v], native.low.dof_force_dampings[joint.dof_vel_index])):
            compare(f"joint {source.joint(j).name} {field}", expected, actual)
        if source.jnt_limited[j]:
            compare(f"joint {source.joint(j).name} range", source.jnt_range[j], np.reshape(joint.range, 2))
    for i in range(1, source.nbody):
        if source.body_weldid[i] == 0 or not source.body_mass[i]:
            continue
        link, name = native.get_link(source.body(i).name), source.body(i).name
        compare(f"body {name} mass", source.body_mass[i], link.mass)
        compare(f"body {name} com", source.body_ipos[i], link.center_of_mass)
        rotation = Rotation.from_quat(source.body_iquat[i, [1, 2, 3, 0]]).as_matrix()
        inertia = rotation @ np.diag(source.body_inertia[i]) @ rotation.T
        compare(f"body {name} inertia", inertia[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]],
                np.reshape(link.get_inertia_override(data), (-1, 6))[0], atol=max(1e-12, 1e-6 * np.abs(inertia).max()))
    colliders = {}
    for g in collision_geoms(source).tolist():
        name, colliders[g] = geom_name(source, g), native.low.get_collider_indices(geom_name(source, g))
        geom = native.get_geom(name)
        if not colliders[g]:
            raise ValueError(f"motrixsim dropped the collision geom {name}")
        compare(f"geom {name} friction", source.geom_friction[g], geom.friction)
        compare(f"geom {name} margin", source.geom_margin[g], geom.margin)
        if name not in boxes:
            compare(f"geom {name} position", source.geom_pos[g], geom.local_pose[:3])
            compare(f"geom {name} rotation", Rotation.from_quat(source.geom_quat[g, [1, 2, 3, 0]]).as_matrix(),
                    Rotation.from_quat(geom.local_pose[3:]).as_matrix())
        for i in colliders[g]:
            compare(f"geom {name} condim", source.geom_condim[g], native.low.colliders[i].condim)
    low, ignored = native.low, {tuple(sorted(pair)) for pair in native.low.pairs_to_ignore}

    def may_collide(i, j):
        x, y = low.colliders[i], low.colliders[j]
        if (x.parent.ty, x.parent.index) == (y.parent.ty, y.parent.index) or tuple(sorted((i, j))) in ignored:
            return False
        if (x.parent.ty == y.parent.ty == "link" and low.link_joint_indices[x.parent.index] >= 0
                and low.link_joint_indices[y.parent.index] >= 0
                and (low.link_parent_indices[x.parent.index] == y.parent.index
                     or low.link_parent_indices[y.parent.index] == x.parent.index)):
            return False
        return bool((x.mask.group & y.mask.collide_with) or (y.mask.group & x.mask.collide_with))

    for (a, b), allowed in collision_candidates(source).items():
        if allowed != any(may_collide(i, j) for i in colliders[a] for j in colliders[b]):
            raise ValueError(f"motrixsim collision filter differs: {geom_name(source, a)} and {geom_name(source, b)}")


class MotrixBatch(PhysicsBatch):
    """PhysicsBatch on MotrixSim. No DR, contact observations or finger forces: contact metrics stay unavailable."""

    def __init__(self, task_path, task, simulator, count, output, *, workers=0, **options):
        import motrixsim
        import mujoco
        from unisim import create_backend
        from unisim.floating_root_servo import FloatingRootServo, FloatingRootServoConfig
        from unisim.scene import SceneCfg

        options = {k: v for k, v in options.items() if k not in {"observe_robot_robot_contacts", "finger_contacts"}}
        if options.pop("observe_contacts", False) or any(options.values()):
            raise NotImplementedError(f"{simulator} supports neither contact observations nor DR")
        self.task, self.count, self.simulator = task, count, simulator
        self.names, self.bodies = task["semantics"]["joint_names"], task["observation"]["bodies"]
        self.layout = h2r_io.joint_layout(task["semantics"])
        units = dict(zip(self.names, task["semantics"]["joint_units"]))
        self.pose_joints = [name for name in self.names if units[name] == POSE_UNIT]
        self.scalar_joints = [name for name in self.names if units[name] != POSE_UNIT]
        self.width = sum(q.stop - q.start for q, _ in self.layout.values())
        self.pose_servos = {name: task["semantics"]["pose_servos"][name] for name in self.pose_joints}
        self.backend = self.contacts = self.finger_forces = self.samples = self.effective_models = None
        self.disturbance = None
        self._readers, self.randomization_fields, self.force_object_ids, self._kinematics = {}, {}, {}, {}
        self.force_events, self.force_bodies = [[] for _ in range(count)], ()
        self.wrenches = np.zeros((count, 0, 6))
        source = task_path / task["scene"]
        self.model = model = mujoco.MjModel.from_xml_path(str(source))
        model.opt.timestep = task["dt_s"]  # The evaluation step; everything else is the sealed model.
        self.data = mujoco.MjData(model)
        self.compiled = {**_verify_model(model, task_path, task, discard_visual=False),
                         "contact_observation": {"enabled": False}}
        self.q_indices, self.dq_indices = joint_addresses(model, task["semantics"])
        self.object_indices = [int(model.joint(n).qposadr[0]) for n in task["object"]["joints"].values()]
        self.object_vel_indices = [int(model.joint(n).dofadr[0]) for n in task["object"]["joints"].values()]
        self.servos = JointServos(model)
        actuated = [model.joint(int(j)).name for j in self.servos.joints]
        if set(actuated) != set(self.scalar_joints):
            raise ValueError("Evaluation actuators must control exactly the robot's scalar joints")
        self.ctrl_indices = [actuated.index(n) for n in self.scalar_joints]
        self.scalar_columns = [self.layout[n][0].start for n in self.scalar_joints]
        self.scalar_force_columns = [self.layout[n][1].start for n in self.scalar_joints]
        self.scalar_rows = [self.names.index(n) for n in self.scalar_joints]
        self.ctrl_range = np.full((len(self.names), 2), np.nan)
        self.ctrl_range[self.scalar_rows] = model.actuator_ctrlrange[self.ctrl_indices]
        self.ctrl_limited = np.zeros(len(self.names), dtype=bool)
        self.ctrl_limited[self.scalar_rows] = model.actuator_ctrllimited[self.ctrl_indices].astype(bool)
        self._model_files = tempfile.TemporaryDirectory(prefix="h2r-model-")
        try:
            cpus = len(os.sched_getaffinity(0))
            if workers > cpus:
                raise ValueError(f"workers exceeds available CPU affinity ({cpus})")
            try:  # Before the first model load. Not pinned: servers side by side would share the same cores.
                motrixsim.init_thread_pool(num_threads=workers or min(count, cpus))
            except RuntimeError:
                pass  # One pool per process; an earlier batch has made it.
            scene = export_scene(source, model, self._model_files.name)
            boxes = self._dropped_geoms(scene)
            if boxes:
                scene = export_scene(source, model, self._model_files.name, boxes)
            self.backend = create_backend(
                "motrix", scene=SceneCfg(model_file=str(scene)), num_envs=count, sim_dt=task["dt_s"],
                base_name=next(iter(task["object"]["roots"].values()))["body"])
            self.backend.materialize()
            native = self.backend.model
            native.options.max_iterations = ITERATIONS
            native.options.solver_tolerance = float(model.opt.tolerance)
            audit(model, native, self.backend.data, boxes)
            self.compiled["motrixsim"] = {"solver": SOLVER, "iterations": ITERATIONS,
                                          "tolerance": float(model.opt.tolerance), "boxed_geoms": boxes,
                                          "differences": list(DIFFERENCES)}
            write_json(Path(output) / "native_physics.json", self.compiled["motrixsim"])
            if self.pose_servos:
                self.compiled["pose_servos"] = {
                    "implementation": "unisim FloatingRootServo", "limits": None,
                    "servos": {name: dict(servo) for name, servo in self.pose_servos.items()}}
            self._map_state()
            names = list(self.backend.get_actuator_names())
            self.native_controls = [names.index(model.actuator(i).name) for i in range(model.nu)]
            # UniSim's reference implementation of the servo that its MuJoCo and MJWarp backends run natively.
            self.pose_controllers = {}
            for name, servo in self.pose_servos.items():
                body, joint = model.body(servo["body"]).id, model.joint(name)
                q, v = int(joint.qposadr[0]), int(joint.dofadr[0])
                kp_t, kd_t, kp_r, kd_r = (float(servo[key]) for key in (
                    "kp_translation", "kd_translation", "kp_rotation", "kd_rotation"))
                self.pose_controllers[name] = FloatingRootServo(
                    FloatingRootServoConfig(body_name=servo["body"], kp_t=kp_t, kd_t=kd_t, kp_r=kp_r, kd_r=kd_r),
                    num_envs=count, body_id=body, qpos_indices=range(q, q + 7), qvel_indices=range(v, v + 6),
                    initial_pose=np.tile([0, 0, 0, 1, 0, 0, 0], (count, 1)), dtype=np.float64)
            self.servo_ids = np.array(self.backend.get_body_ids([s["body"] for s in self.pose_servos.values()]))
            self.body_ipos = np.tile(model.body_ipos, (count, 1, 1))
            self.last_forces = np.zeros((count, sum(v.stop - v.start for _, v in self.layout.values())))
            self.versions = {name: importlib.metadata.version(name)
                             for name in ("unisim-core", "mujoco", "motrixsim-core")}
        except Exception:
            self.close()
            raise

    def _dropped_geoms(self, scene):
        """The collision hulls MotrixSim does not load: it drops those below about 100 mm³."""
        import motrixsim

        low = motrixsim.load_model(str(scene)).low
        names = [geom_name(self.model, i) for i in collision_geoms(self.model).tolist()]
        return [name for name in names if not low.get_collider_indices(name)]

    def _map_state(self):
        """The native column of each of MuJoCo's qpos and qvel columns."""
        model = self.model
        self.qmap, self.vmap = np.full(model.nq, -1), np.full(model.nv, -1)
        for j in range(model.njnt):
            q, v = int(model.jnt_qposadr[j]), int(model.jnt_dofadr[j])
            if model.jnt_type[j] == 0:
                layout = self.backend.get_root_state_layout(model.body(model.jnt_bodyid[j]).name)
                self.qmap[q:q + 7], self.vmap[v:v + 6] = layout.qpos_indices, layout.qvel_indices
            else:
                name = model.joint(j).name
                self.qmap[q] = self.backend.get_joint_state_qpos_indices([name])[0]
                self.vmap[v] = self.backend.get_joint_state_qvel_indices([name])[0]
        if set(self.qmap) != set(range(model.nq)) or set(self.vmap) != set(range(model.nv)):
            raise ValueError("The motrixsim state is not a permutation of MuJoCo's")

    def _state(self):
        state = self.backend.get_physics_state_layout().split_state(self.backend.get_physics_state())
        return (state.qpos[:, self.qmap].astype(float), state.qvel[:, self.vmap].astype(float),
                np.reshape(state.time, self.count))

    def default_qpos(self):
        q, initial = self.model.keyframe("reference_initial").qpos.copy(), self.task["initialization"]
        for name, root in self.task["object"]["roots"].items():
            index = int(self.model.joint(root["joint"]).qposadr[0])
            q[index:index + 7] = initial["object_roots"][name]
        for semantic, joint in self.task["object"]["joints"].items():
            q[int(self.model.joint(joint).qposadr[0])] = initial["object_joints"][semantic]
        return q

    def initialize(self, qpos):
        import mujoco

        native = np.empty((self.count, self.model.nq))
        native[:, self.qmap] = np.asarray(qpos)
        self.backend.set_physics_state(np.concatenate(
            (np.zeros((self.count, 1)), native, np.zeros((self.count, self.model.nv))), axis=1))
        # MotrixSim's own kinematics must place every body where MuJoCo's do.
        moving = [i for i in range(1, self.model.nbody) if self.model.body_weldid[i] == i]
        links = [self.backend.model.get_link(self.model.body(i).name).index for i in moving]
        position, *_ = self.backend.model.get_link_states(self.backend.data, links, quat_order="wxyz")
        for i, q in enumerate(self._state()[0]):
            self.data.qpos[:] = q
            mujoco.mj_kinematics(self.model, self.data)
            if not np.allclose(position[i], self.data.xpos[moving], rtol=0, atol=2e-6):
                raise ValueError("motrixsim places the bodies of the initial pose differently")

    def step(self, targets):
        q, v, _ = self._state()
        ctrl = np.empty((self.count, self.model.nu))
        ctrl[:, self.ctrl_indices] = targets[:, self.scalar_columns]
        self.last_forces[:, self.scalar_force_columns] = self.servos.forces(ctrl, q, v)[:, self.ctrl_indices]
        force, torque = (np.empty((self.count, len(self.servo_ids), 3)) for _ in range(2))
        rows = np.arange(self.count)
        for i, (name, servo) in enumerate(self.pose_controllers.items()):
            servo.set_target(rows, targets[:, self.layout[name][0]])
            origin, local, force[:, i], torque[:, i] = servo.evaluate(q, v, self.body_ipos)
            self.last_forces[:, self.layout[name][1]] = np.concatenate([origin, local], axis=1)
        if len(self.servo_ids):  # MotrixSim consumes a wrench with the next step.
            self.backend.apply_body_force(self.servo_ids, force, torque)
        import torch

        native = np.empty_like(ctrl, dtype=np.float32)
        native[:, self.native_controls] = ctrl
        self.backend.step_tensor(torch.from_numpy(native), 1)

    def snapshot(self, *, bodies=(), forces=False, contacts=False):
        if contacts:
            raise ValueError("Contact observations are disabled for this evaluation")
        self.qpos, self.qvel, time = self._state()
        result = {"robot_q": self.qpos[:, self.q_indices], "robot_dq": self.qvel[:, self.dq_indices],
                  "object_q": self.qpos[:, self.object_indices], "object_dq": self.qvel[:, self.object_vel_indices],
                  "bodies": self._body_states(tuple(bodies)), "physics_time_s": time}
        if forces:
            result["actuator_force"] = self.last_forces.copy()
        return result

    def _body_states(self, bodies):
        """World pose and velocity (pos, quat, linvel, angvel) of the bodies' frames at the current state."""
        import mujoco

        result, velocity = {name: np.empty((self.count, 13)) for name in bodies}, np.empty(6)
        for i in range(self.count if bodies else 0):
            self.data.qpos[:], self.data.qvel[:] = self.qpos[i], self.qvel[i]
            mujoco.mj_kinematics(self.model, self.data)
            mujoco.mj_comPos(self.model, self.data)
            mujoco.mj_comVel(self.model, self.data)
            for name in bodies:
                body = self.model.body(name).id
                mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_XBODY, body, velocity, 0)
                result[name][i] = np.r_[self.data.xpos[body], self.data.xquat[body], velocity[3:], velocity[:3]]
        return result
