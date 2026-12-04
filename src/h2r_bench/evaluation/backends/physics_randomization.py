"""Physical DR: sampled model parameters per world and their readback from the UniSim runtime."""

from copy import copy
from itertools import product

import h2r_io
import numpy as np

from ..randomization import active

# Randomized values the bench applies itself (through UniSim's servo interface), not UniSim reset fields.
BENCH_FIELDS = ("pose_servo_gains",)
SERVO_PARTS = (("translation", slice(0, 3)), ("rotation", slice(3, 6)))  # pose servo halves and their free-joint dofs


def object_body_ids(model, task):
    ids = {model.body(root["body"]).id for root in task["object"]["roots"].values()}
    for body in range(1, model.nbody):
        if model.body_parentid[body] in ids:
            ids.add(body)
    return sorted(ids)


def joint_groups(task):
    """DR group of each robot joint: fingers `hand`, arm and body `wrist`; the base servo is never randomized."""
    names = {"base": "base", "fingers": "hand", "arm": "wrist", "body": "wrist"}
    return {n: names[role["group"]] for n, role in h2r_io.joint_roles(task["semantics"]).items()}


def body_extents(model, body):
    import mujoco

    points = []
    signs = np.array(list(product((-1, 1), repeat=3)))
    for g in np.flatnonzero(model.geom_bodyid == body):
        center, half = model.geom_aabb[g].reshape(2, 3)
        matrix = np.empty(9)
        mujoco.mju_quat2Mat(matrix, model.geom_quat[g])
        points.append((center + signs * half) @ matrix.reshape(3, 3).T + model.geom_pos[g])
    if not points:
        return np.zeros(3)
    vertices = np.concatenate(points)
    return np.ptp(vertices, axis=0)


CONTACT_PAIRS = {"hand_object": ("robot", "object"), "object_table": ("object", "table")}
FRICTION_COMPONENTS = ("sliding", "torsional", "rolling")


def friction_groups(model, task, objects):
    """Colliding geoms of the robot, the objects and everything else (the table and static supports)."""
    robots = {model.body(n).id for n in task["semantics"]["body_names"]}
    groups = {"robot": [], "object": [], "table": []}
    for geom in range(model.ngeom):
        if model.geom_contype[geom] or model.geom_conaffinity[geom]:
            body = int(model.geom_bodyid[geom])
            groups["robot" if body in robots else "object" if body in objects else "table"].append(geom)
    return groups


def contact_pair_friction(model, task, objects, sample):
    """Sample each contact pair's effective friction, then write it back to the three geom groups.

    MuJoCo combines two geoms of equal priority by the larger friction. Sampling one multiplier per
    group would make the hand-object value the larger of two draws and drop table draws below the
    object's. Instead each pair's effective value P = max(nominal_a, nominal_b) x multiplier is drawn,
    and robot = P_ho, object = min(P_ho, P_ot), table = P_ot reproduce both pairs exactly.
    Returns {group: (geom ids, effective friction)}.
    """
    term = sample.terms["material"]
    groups = friction_groups(model, task, objects)
    nominal = {}
    for name, ids in groups.items():
        values = model.geom_friction[ids]
        if len(ids) and not np.all(values == values[0]):
            raise ValueError(f"DR material: {name} geoms differ in nominal friction; "
                             "contact-pair sampling needs one nominal value per group")
        nominal[name] = values[0] if len(ids) else np.zeros(3)
    pairs = {}
    for pair, (a, b) in CONTACT_PAIRS.items():
        pairs[pair] = np.maximum(nominal[a], nominal[b]) * [
            (sample.uniform if component == "sliding" else sample.log_uniform)(
                term[pair][f"{component}_range"], "material", pair, component)
            for component in FRICTION_COMPONENTS]
    effective = {"robot": pairs["hand_object"], "table": pairs["object_table"],
                 "object": np.minimum(pairs["hand_object"], pairs["object_table"])}
    return {name: (ids, effective[name]) for name, ids in groups.items() if ids}


def sample_model(model, task, sample):
    """Return only changed dense payload fields; never mutate the nominal model."""
    dr, fields = sample.dr, {}
    terms = sample.terms
    objects = object_body_ids(model, task)
    groups = joint_groups(task)

    def field(name):
        if name not in fields:
            fields[name] = np.array(getattr(model, name), dtype=float, copy=True)
        return fields[name]

    if active(dr, "material"):
        for ids, values in contact_pair_friction(model, task, set(objects), sample).values():
            field("geom_friction")[ids] = values
    if active(dr, "object_mass"):
        # Each independent object root has one mass and one extra inertia multiplier shared by its links.
        for name in (root["body"] for root in task["object"]["roots"].values()):
            root = model.body(name).id
            ids = {root}
            for body in objects:
                if model.body_parentid[body] in ids:
                    ids.add(body)
            term = terms["object_mass"]
            scale = sample.uniform(term["multiplier_range"], "object_mass", name)
            inertia = sample.uniform(term["inertia_multiplier_range"], "object_inertia", name)
            field("body_mass")[sorted(ids)] *= scale
            field("body_inertia")[sorted(ids)] *= scale * inertia
    if active(dr, "object_com"):
        term = terms["object_com"]
        for body in objects:
            half = term["half_range_m"]
            if half is None:
                half = np.minimum(body_extents(model, body) * term["relative_half_range"], term["max_half_range_m"])
            offset = sample.uniform([-1, 1], "object_com", model.body(body).name, size=3) * half
            field("body_ipos")[body] += offset
    # A pose joint (a free joint driven by the floating-root servo) has no damping, dry friction or armature;
    # the counterpart of a wrist armature is the mass and inertia of the body that carries it.
    servos = task["semantics"].get("pose_servos", {})
    for term_name, name, log in (("joint_damping", "dof_damping", True),
                                 ("joint_frictionloss", "dof_frictionloss", True),
                                 ("joint_armature", "dof_armature", False)):
        if active(dr, term_name):
            term = terms[term_name]
            draw = sample.log_uniform if log else sample.uniform
            for joint, group in groups.items():
                if group in term["groups"] and joint not in servos:
                    dof = int(model.joint(joint).dofadr[0])
                    field(name)[dof] *= draw(term["multiplier_range"], term_name, joint)
    if active(dr, "actuator_gains") or active(dr, "joint_armature"):
        kp = model.actuator_gainprm[:, 0].copy()
        kd = -model.actuator_biasprm[:, 2].copy()
        for a in range(model.nu):
            name = model.actuator(a).name
            if groups.get(model.joint(int(model.actuator_trnid[a, 0])).name) == "base":
                continue  # The base servo is never randomized.
            stiffness, ratio = 1., 1.
            if active(dr, "actuator_gains"):
                term = terms["actuator_gains"]
                stiffness = np.exp(sample.uniform(np.log(term["stiffness_multiplier_range"]), "stiffness", name))
                ratio = sample.uniform(term["damping_ratio_multiplier_range"], "dampratio", name)
            dof = model.jnt_dofadr[model.actuator_trnid[a, 0]]
            inertia = model.dof_M0[dof]
            changed_armature = fields.get("dof_armature", model.dof_armature)[dof]
            inertia_ratio = (inertia + changed_armature - model.dof_armature[dof]) / inertia
            kp[a] *= stiffness
            kd[a] *= ratio * np.sqrt(stiffness * inertia_ratio)
        fields.update(kp=kp, kd=kd)
    if servos and (active(dr, "actuator_gains") or active(dr, "joint_armature")):
        fields["pose_servo_gains"] = pose_servo_gains(model, servos, groups, sample, field)
    return fields


def pose_servo_gains(model, servos, groups, sample, field):
    """Sample each pose joint's servo as two actuators (translation, rotation) and scale its body's mass and inertia.

    Returns [pose joint, (kp_t, kd_t, kp_r, kd_r)]. The stiffness multiplies kp; the damping follows the actuator
    rule kd * ratio * sqrt(stiffness * inertia_ratio), where inertia_ratio is the change of the joint's mean
    reflected mass (translation) or inertia (rotation) when the body's own mass or inertia is scaled.
    """
    dr, terms = sample.dr, sample.terms
    gains = np.empty((len(servos), 4))
    for j, (joint, servo) in enumerate(servos.items()):
        body = model.body(servo["body"]).id
        dof = int(model.joint(joint).dofadr[0])
        for k, (part, dofs) in enumerate(SERVO_PARTS):
            address = f"{joint}/{part}"
            stiffness, ratio, multiplier, own = 1., 1., 1., 0.
            if active(dr, "actuator_gains"):
                term = terms["actuator_gains"]
                stiffness = np.exp(sample.uniform(np.log(term["stiffness_multiplier_range"]), "stiffness", address))
                ratio = sample.uniform(term["damping_ratio_multiplier_range"], "dampratio", address)
            if active(dr, "joint_armature") and groups[joint] in terms["joint_armature"]["groups"]:
                multiplier = sample.uniform(terms["joint_armature"]["multiplier_range"], "joint_armature", address)
                name = "body_mass" if part == "translation" else "body_inertia"
                own = float(np.mean(getattr(model, name)[body]))
                field(name)[body] *= multiplier
            reflected = float(np.mean(model.dof_M0[dof + dofs.start:dof + dofs.stop]))
            inertia_ratio = (reflected + (multiplier - 1) * own) / reflected
            gains[j, 2 * k] = servo[f"kp_{part}"] * stiffness
            gains[j, 2 * k + 1] = servo[f"kd_{part}"] * ratio * np.sqrt(stiffness * inertia_ratio)
    return gains


def effective_model(nominal, fields):
    import mujoco

    model = copy(nominal)
    for name, values in fields.items():
        if name == "kp":
            # A position servo's stiffness is its gain and its position bias; a velocity servo has none.
            position = nominal.actuator_biasprm[:, 1] != 0
            model.actuator_gainprm[:, 0] = values
            model.actuator_biasprm[position, 1] = -values[position]
        elif name == "kd":
            model.actuator_biasprm[:, 2] = -values
        else:
            getattr(model, name)[:] = values
    mujoco.mj_setConst(model, mujoco.MjData(model))
    return model


def verify_runtime(backend, simulator, fields):
    """Read execution arrays, not UniSim's nominal getters/import report.

    UniSim has no public CPU per-world model reader. The only private
    lookup here is its mjbatch executor; expand() is mjbatch's supported model
    view API and the reset payload has already expanded these fields. GPU
    Model is exposed by the public backend.model property. No writes occur.
    Fail closed on an incompatible runtime instead of auditing a nominal copy.
    """
    if not fields:
        return {}
    if simulator == "mujoco":
        pool = getattr(backend, "_pool", None)
        if pool is None or not hasattr(pool, "expand"):
            raise NotImplementedError("UniSim CPU runtime has no supported per-world model readback")
        read = lambda name: np.asarray(pool.expand(name)).copy()
        source = "mjbatch.Batch.expand (execution arrays)"
    else:
        read = lambda name: getattr(backend.model, name).numpy()
        source = "UniSim backend.model (MJWarp device arrays)"
    for name, expected in fields.items():
        if name == "kp":
            actual = read("actuator_gainprm")[..., 0]
            stiffness = -read("actuator_biasprm")[..., 1]
            position = stiffness != 0  # Velocity servos have no position bias.
            np.testing.assert_allclose(stiffness[position], np.broadcast_to(expected, stiffness.shape)[position],
                                       rtol=2e-6, atol=1e-9)
        elif name == "kd":
            actual = -read("actuator_biasprm")[..., 2]
        else:
            actual = read(name)
        if actual.shape != expected.shape:
            raise ValueError(f"DR runtime {name}: expected {expected.shape}, got {actual.shape}")
        np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=1e-9, err_msg=f"DR runtime {name}")
    return {"source": source, "fields": sorted(fields), "num_envs": backend.num_envs,
            "verified": True, "rtol": 2e-6, "atol": 1e-9}
