"""MJCF-owned position servos and scene preparation for UniSim CPU backends.

The source model remains the authority for actuator laws and initial acceptance.
Only the selected UniSim backend advances the evaluation state.
"""

import importlib.metadata
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

import h2r_io
from h2r_io.files import sha256
from ..conditions import SIM2SIM_BACKEND
from .unisim import PhysicsBatch, _verify_model


def numbers(values):
    return " ".join(format(float(x), ".17g") for x in np.asarray(values).reshape(-1))


def central_inertia(model, body):
    rotation = Rotation.from_quat(model.body_iquat[body, [1, 2, 3, 0]]).as_matrix()
    return rotation @ np.diag(model.body_inertia[body]) @ rotation.T


def geom_name(model, index):
    return model.geom(index).name or f"h2r_geom_{index}"


def compiled_mesh_vertices(model, mesh):
    """Read the compiled convex vertices in geom coordinates, preserving order.

    Without a cached hull graph, return all mesh vertices; callers that compare
    hulls must then select the supporting vertices themselves.
    """
    start, count = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
    vertices = model.mesh_vert[start:start + count].copy()
    address = int(model.mesh_graphadr[mesh])
    if address >= 0:
        # MuJoCo convex graph: counts, vertex edge offsets, global vertex IDs.
        count = int(model.mesh_graph[address])
        indices = model.mesh_graph[address + 2 + count:address + 2 + 2 * count]
        if count < 4 or len(set(indices)) != count or np.any(indices < 0) or np.any(indices >= len(vertices)):
            raise ValueError("Invalid compiled convex hull vertex mapping")
        vertices = vertices[indices]
    return vertices


def collision_geoms(model):
    collision = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
    collision[model.pair_geom1] = collision[model.pair_geom2] = True
    return np.flatnonzero(collision)


def collision_candidates(model):
    """MuJoCo mask, weld, parent, exclude and explicit-pair eligibility."""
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
                           or (model.geom_contype[second] & model.geom_conaffinity[first]))
            allowed &= wa != wb
            if filter_parent and wa and wb and (model.body_weldid[model.body_parentid[wa]] == wb
                                               or model.body_weldid[model.body_parentid[wb]] == wa):
                allowed = False
            if ((a << 16) + b) in excluded:
                allowed = False
            if tuple(sorted([first, second])) in explicit:
                allowed = True
            result[int(first), int(second)] = bool(allowed)
    return result


class Audit:
    """Per-run requested/effective facts; unknown values never count as matches."""

    def __init__(self, simulator):
        self.data = {"simulator": simulator, "fields": [], "differences": []}

    def compare(self, name, requested, effective, *, required=True, atol=2e-7):
        a, b = np.asarray(requested), np.asarray(effective)
        matched = a.shape == b.shape and np.allclose(a, b, rtol=2e-5, atol=atol)
        self.data["fields"].append({"field": name, "requested": a.tolist(),
                                   "effective": b.tolist(), "status": "matched" if matched else "different"})
        if not matched and required:
            raise ValueError(f"{self.data['simulator']} physics differs: {name}: {a} != {b}")

    def difference(self, name, description):
        self.data["differences"].append({"field": name, "description": description})


class AffineActuators:
    """Evaluate the source's stateless, unit-gear joint actuator law each tick."""

    def __init__(self, model):
        import mujoco

        self.model = model
        self.joints = model.actuator_trnid[:, 0].astype(int)
        gear = np.tile([1., 0., 0., 0., 0., 0.], (model.nu, 1))
        if (not model.nu or len(set(self.joints)) != model.nu
                or np.any(model.actuator_trntype != mujoco.mjtTrn.mjTRN_JOINT)
                or np.any(model.actuator_dyntype != mujoco.mjtDyn.mjDYN_NONE)
                or np.any(model.actuator_gaintype != mujoco.mjtGain.mjGAIN_FIXED)
                or not np.isin(model.actuator_biastype, [mujoco.mjtBias.mjBIAS_NONE,
                                                        mujoco.mjtBias.mjBIAS_AFFINE]).all()
                or not np.array_equal(model.actuator_gear, gear)
                or not np.isin(model.jnt_type[self.joints], [mujoco.mjtJoint.mjJNT_SLIDE,
                                                            mujoco.mjtJoint.mjJNT_HINGE]).all()):
            raise ValueError("CPU evaluation requires stateless unit-gear, one-actuator-per-scalar-joint control")
        self.q = model.jnt_qposadr[self.joints]
        self.dq = model.jnt_dofadr[self.joints]
        self.gain = model.actuator_gainprm[:, 0].copy()
        self.bias = model.actuator_biasprm[:, :3].copy()
        self.bias[model.actuator_biastype == mujoco.mjtBias.mjBIAS_NONE] = 0

    def forces(self, controls, qpos, qvel):
        m = self.model
        ctrl = np.where(m.actuator_ctrllimited, np.clip(controls, *m.actuator_ctrlrange.T), controls)
        force = (ctrl * self.gain + self.bias[:, 0]
                 + qpos[:, self.q] * self.bias[:, 1] + qvel[:, self.dq] * self.bias[:, 2])
        force = np.where(m.actuator_forcelimited, np.clip(force, *m.actuator_forcerange.T), force)
        return np.where(m.jnt_actfrclimited[self.joints],
                        np.clip(force, *m.jnt_actfrcrange[self.joints].T), force)


def materialize_cpu_scene(source, model, output):
    """Expand physical defaults and bake source convex geometry into portable OBJ.

    MuJoCo's compiled mesh vertices are in the compiled geom frame. Exporting
    that frame and the compiled geom pose together preserves the physical shape.
    Visual geometry remains in the sealed task for scoring and replay.
    """
    import mujoco

    tree = ET.parse(source)
    root = tree.getroot()
    if any(root.find(tag) is not None and len(root.find(tag)) for tag in ("tendon", "equality")):
        raise ValueError("CPU evaluation does not yet translate tendons or equality constraints")
    if (model.nflex or model.nplugin or np.any(model.body_mocapid >= 0)
            or np.any(model.jnt_actgravcomp) or model.opt.density or model.opt.viscosity):
        raise ValueError("CPU evaluation does not translate flex, plugins, mocap, actuator gravity compensation or fluid forces")
    option = root.find("option")
    if option is None:
        option = ET.SubElement(root, "option")
    for key, value in {"timestep": numbers([model.opt.timestep]), "gravity": numbers(model.opt.gravity),
                       "iterations": str(model.opt.iterations), "tolerance": numbers([model.opt.tolerance])}.items():
        option.set(key, value)
    for joint in range(model.njnt):
        if model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_FREE:
            dof = int(model.jnt_dofadr[joint])
            if any(np.any(values[dof:dof + 6]) for values in
                   (model.dof_damping, model.dof_frictionloss, model.dof_armature)):
                raise ValueError("CPU evaluation requires free joints without damping, dry friction or armature")
    collision = set(collision_geoms(model))
    assets = root.find("asset")
    if assets is None:
        assets = ET.SubElement(root, "asset")
    for node in list(assets):
        if node.tag == "mesh":
            assets.remove(node)
    mesh_directory = Path(output) / "collision_meshes"
    mesh_directory.mkdir()
    mesh_names = {}
    meshes = {int(model.geom_dataid[i]) for i in collision if model.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH}
    for mesh in sorted(meshes):
        vertices = compiled_mesh_vertices(model, mesh)
        hull = ConvexHull(vertices)
        faces = hull.simplices.copy()
        for i, face in enumerate(faces):
            a, b, c = vertices[face]
            if np.dot(np.cross(b - a, c - a), hull.equations[i, :3]) < 0:
                faces[i] = face[::-1]
        path = mesh_directory / f"mesh-{mesh}.obj"
        path.write_text("".join(f"v {numbers(v)}\n" for v in vertices)
                        + "".join("f " + " ".join(str(int(x) + 1) for x in face) + "\n" for face in faces))
        name = f"h2r_collision_mesh_{mesh}"
        mesh_names[mesh] = name
        ET.SubElement(assets, "mesh", name=name, file=str(path.resolve()))

    for body in root.findall(".//worldbody//body"):
        index = model.body(body.get("name")).id
        body.attrib.clear()
        body.attrib.update(name=model.body(index).name, pos=numbers(model.body_pos[index]),
                           quat=numbers(model.body_quat[index]), gravcomp=numbers([model.body_gravcomp[index]]))
        for node in list(body):
            if node.tag == "inertial":
                body.remove(node)
        if model.body_mass[index] > 0:
            ET.SubElement(body, "inertial", pos=numbers(model.body_ipos[index]),
                          quat=numbers(model.body_iquat[index]), mass=numbers([model.body_mass[index]]),
                          diaginertia=numbers(model.body_inertia[index]))
    for joint in root.findall(".//worldbody//joint"):
        index = model.joint(joint.get("name")).id
        kind = int(model.jnt_type[index])
        if kind == mujoco.mjtJoint.mjJNT_BALL:
            raise ValueError("CPU evaluation does not yet translate ball joints")
        joint.attrib.clear()
        joint.attrib.update(name=model.joint(index).name,
                            type={0: "free", 2: "slide", 3: "hinge"}[kind])
        if kind == mujoco.mjtJoint.mjJNT_FREE:
            continue
        dof, q = int(model.jnt_dofadr[index]), int(model.jnt_qposadr[index])
        if model.qpos0[q] != 0 or model.jnt_stiffness[index] != 0:
            raise ValueError("CPU evaluation currently requires zero scalar-joint reference and stiffness")
        joint.attrib.update(pos=numbers(model.jnt_pos[index]), axis=numbers(model.jnt_axis[index]),
                            limited="true" if model.jnt_limited[index] else "false",
                            range=numbers(model.jnt_range[index]), damping=numbers([model.dof_damping[dof]]),
                            frictionloss=numbers([model.dof_frictionloss[dof]]),
                            armature=numbers([model.dof_armature[dof]]),
                            margin=numbers([model.jnt_margin[index]]),
                            solreflimit=numbers(model.jnt_solref[index]),
                            solimplimit=numbers(model.jnt_solimp[index]),
                            solreffriction=numbers(model.dof_solref[dof]),
                            solimpfriction=numbers(model.dof_solimp[dof]))
        if not model.jnt_limited[index]:
            # Motrix validates an authored range even when limited=false.
            # Omitting the unused MuJoCo [0, 0] preserves an unbounded joint.
            joint.attrib.pop("range")
    world = root.find("worldbody")
    for parent in [world, *world.iter("body")]:
        body = 0 if parent is world else model.body(parent.get("name")).id
        indices = np.flatnonzero(model.geom_bodyid == body)
        geoms = parent.findall("geom")
        if len(indices) != len(geoms):
            raise ValueError("Source body/geom mapping changed during materialization")
        for geom, index in zip(geoms, indices):
            index = int(index)
            if index not in collision:
                parent.remove(geom)
                continue
            kind = mujoco.mjtGeom(int(model.geom_type[index])).name.removeprefix("mjGEOM_").lower()
            geom.attrib.clear()
            geom.attrib.update(name=geom_name(model, index), type=kind,
                               pos=numbers(model.geom_pos[index]), quat=numbers(model.geom_quat[index]),
                               size=numbers(model.geom_size[index]), friction=numbers(model.geom_friction[index]),
                               contype=str(int(model.geom_contype[index])), conaffinity=str(int(model.geom_conaffinity[index])),
                               condim=str(int(model.geom_condim[index])), solref=numbers(model.geom_solref[index]),
                               solimp=numbers(model.geom_solimp[index]), margin=numbers([model.geom_margin[index]]),
                               gap=numbers([model.geom_gap[index]]))
            geom.set("solmix", numbers([model.geom_solmix[index]]))
            geom.set("priority", str(int(model.geom_priority[index])))
            if kind == "mesh":
                geom.set("mesh", mesh_names[int(model.geom_dataid[index])])
    for node in list(root):
        if node.tag in {"default", "sensor"}:
            root.remove(node)
    # Site defaults are irrelevant to physics; drop unused source sensors/sites.
    for parent in root.iter():
        for node in list(parent):
            if node.tag == "site":
                parent.remove(node)
    compiler = root.find("compiler")
    if compiler is not None:
        compiler.attrib.clear()
        compiler.set("angle", "radian")
    actuators = root.find("actuator")
    actuators.clear()
    for i in range(model.nu):
        ET.SubElement(actuators, "motor", name=model.actuator(i).name,
                      joint=model.joint(int(model.actuator_trnid[i, 0])).name,
                      gear="1", ctrllimited="false", forcelimited="false")
    path = Path(output) / "runtime.xml"
    tree.write(path, encoding="unicode")
    return path


class CpuPhysicsBatch(PhysicsBatch):
    """Source servo and canonical state mapping around UniSim CPU worlds (the experimental sim2sim).

    Takes PhysicsBatch's options. sim2sim has no DR, so the DR-only options are rejected; contact
    observation is not implemented, and the finger-force trace is not recorded, so contact metrics
    stay unavailable.
    """

    def __init__(self, task_path, task, simulator, count, output, *, workers=0, observe_contacts=True,
                 observe_robot_robot_contacts=True, movable_com=False, support_contacts=False, finger_contacts=None):
        import mujoco
        from .unisim_cpu import UniSimCpuRuntime, UnsupportedBackend

        if simulator != SIM2SIM_BACKEND:
            raise ValueError(f"UniSim CPU simulator must be {SIM2SIM_BACKEND}")
        if movable_com or support_contacts:
            raise ValueError(f"{simulator} runs without DR")
        if any(role["control"] == "pose" for role in h2r_io.joint_roles(task["semantics"]).values()):
            raise UnsupportedBackend(f"The bench does not yet drive pose joints on {simulator}")
        if task["observation"]["contacts"] and observe_contacts:
            raise UnsupportedBackend(f"UniSim {simulator} does not yet implement h2r-body-contacts-v1")
        self.task, self.count, self.simulator = task, count, simulator
        self.names, self.bodies = task["semantics"]["joint_names"], task["observation"]["bodies"]
        # Scalar joints only: one column per joint in both the q and the v layout.
        self.layout = h2r_io.joint_layout(task["semantics"])
        self.scalar_joints, self.pose_joints, self.pose_servos = list(self.names), [], {}
        self.width = len(self.names)
        self.scalar_columns = self.scalar_force_columns = self.scalar_rows = list(range(len(self.names)))
        self.backend = self.contacts = self.finger_forces = None
        self._readers = {}
        self.effective_models = self.samples = self.disturbance = None
        self.randomization_fields = {}
        self.force_events = [[] for _ in range(count)]
        self.force_bodies = ()
        self.wrenches = np.zeros((count, 0, 6))
        source = task_path / task["scene"]
        self.model = model = mujoco.MjModel.from_xml_path(str(source))
        model.opt.timestep = task["dt_s"]  # The evaluation step; everything else is the sealed model.
        self.compiled = {"source_mjcf": _verify_model(model, task_path, task, discard_visual=False),
                         "source_mjcf_sha256": sha256(source), "contact_observation": {"enabled": False}}
        self.actuators = AffineActuators(model)
        actuator_joints = [model.joint(int(x)).name for x in self.actuators.joints]
        if len(actuator_joints) != len(self.names) or set(actuator_joints) != set(self.names):
            raise ValueError("Evaluation actuators must control exactly the robot joints")
        self.ctrl_indices = [actuator_joints.index(n) for n in self.names]
        self.ctrl_range = model.actuator_ctrlrange[self.ctrl_indices].copy()
        self.ctrl_limited = model.actuator_ctrllimited[self.ctrl_indices].astype(bool)
        self.q_indices = [int(model.joint(n).qposadr[0]) for n in self.names]
        self.dq_indices = [int(model.joint(n).dofadr[0]) for n in self.names]
        self.object_indices = [int(model.joint(n).qposadr[0]) for n in task["object"]["joints"].values()]
        self.object_vel_indices = [int(model.joint(n).dofadr[0]) for n in task["object"]["joints"].values()]
        runtime = materialize_cpu_scene(source, model, output)
        audit = Audit(simulator)
        audit.difference("actuator.integration", "Source affine servo and both force limits are evaluated from actual state once per physics tick; native motors hold the force over that tick. This is explicit servo feedback, not MuJoCo implicitfast integration.")
        audit.difference("actuator_force", "Recorded applied joint force after actuator and joint limits; source actuatorfrc can precede the joint-level limit.")
        audit.difference("initialization", "Shared MuJoCo geometric penetration acceptance is retained; native-engine contact manifolds can differ.")
        try:
            self.backend = UniSimCpuRuntime(runtime, model, count, self.bodies, audit, workers=workers)
            self.compiled["native_physics"] = audit.data
            self.compiled["runtime_mjcf_sha256"] = sha256(runtime)
            self.compiled["collision_mesh_sha256"] = {
                p.name: sha256(p) for p in sorted((Path(output) / "collision_meshes").glob("*.obj"))}
            self.compiled["actuation"] = {"gain": self.actuators.gain.tolist(), "bias": self.actuators.bias.tolist(),
                                         "joint_names": actuator_joints,
                                         "ctrl_limited": model.actuator_ctrllimited.tolist(),
                                         "ctrl_range": model.actuator_ctrlrange.tolist(),
                                         "force_limited": model.actuator_forcelimited.tolist(),
                                         "force_range": model.actuator_forcerange.tolist(),
                                         "joint_force_limited": model.jnt_actfrclimited[self.actuators.joints].tolist(),
                                         "joint_force_range": model.jnt_actfrcrange[self.actuators.joints].tolist()}
            self.versions = {name: importlib.metadata.version(name) for name in
                             ("unisim-core", "mujoco", "motrixsim-core")}
            self.last_forces = np.zeros((count, model.nu))
        except BaseException:
            from h2r_io.files import write_json
            self.compiled["native_physics"] = audit.data
            write_json(Path(output) / "compiled.json", self.compiled)
            self.close()
            raise

    def default_qpos(self):
        q = self.model.keyframe("reference_initial").qpos.copy()
        initial = self.task["initialization"]
        for name, root in self.task["object"]["roots"].items():
            index = int(self.model.joint(root["joint"]).qposadr[0])
            q[index:index + 7] = initial["object_roots"][name]
        for semantic, joint in self.task["object"]["joints"].items():
            q[int(self.model.joint(joint).qposadr[0])] = initial["object_joints"][semantic]
        return q

    def initialize(self, qpos):
        qpos = np.asarray(qpos)
        self.backend.initialize(qpos, np.zeros((self.count, self.model.nv)))
        # Check actual native poses against source kinematics once, without stepping
        # or replacing native state. Quaternion signs represent the same rotation.
        import mujoco

        data = mujoco.MjData(self.model)
        bodies = self.backend.bodies()
        for i, q in enumerate(qpos):
            data.qpos[:] = q
            mujoco.mj_kinematics(self.model, data)
            for name, values in bodies.items():
                body = self.model.body(name).id
                if (not np.allclose(values[i, :3], data.xpos[body], rtol=0, atol=2e-6)
                        or min(np.linalg.norm(values[i, 3:7] - data.xquat[body]),
                               np.linalg.norm(values[i, 3:7] + data.xquat[body])) > 2e-6):
                    raise ValueError(f"{self.simulator} initial body pose differs: {name}")

    def step(self, targets):
        q, dq, _ = self.backend.state()
        ctrl = np.empty_like(targets)
        ctrl[:, self.ctrl_indices] = targets
        force = self.actuators.forces(ctrl, q, dq)
        if not np.isfinite(force).all():
            raise ValueError("Nonfinite actuator force")
        self.last_forces = self.backend.step(force)

    def snapshot(self, *, bodies=(), forces=False, contacts=False):
        if contacts:
            raise ValueError("Contact observations are disabled for this evaluation")
        q, dq, time = self.backend.state()
        self.qpos, self.qvel = q, dq
        states = self.backend.bodies() if bodies else {}
        result = {"robot_q": q[:, self.q_indices], "robot_dq": dq[:, self.dq_indices],
                  "object_q": q[:, self.object_indices], "object_dq": dq[:, self.object_vel_indices],
                  "bodies": {name: states[name] for name in bodies}, "physics_time_s": time}
        if forces:
            result["actuator_force"] = self.last_forces[:, self.ctrl_indices]
        return result
