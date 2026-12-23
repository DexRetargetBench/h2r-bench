"""Author and inspect the robot-independent MuJoCo demonstration scene."""

from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from .physics import vector


def numbers(values) -> str:
    return " ".join(format(float(value), ".17g") for value in values)


def table_quat(table: dict) -> list[float]:
    """The table's orientation (wxyz): a turn about the vertical by `yaw_deg`, if any."""
    half = np.radians(table.get("yaw_deg", 0.0)) / 2
    return [float(np.cos(half)), 0.0, 0.0, float(np.sin(half))]


def validate_settings(settings: dict) -> None:
    vector(settings["gravity_m_s2"], 3, "gravity")
    for key in ("nativeccd", "multiccd"):
        if type(settings[key]) is not bool:
            raise ValueError(f"scene.{key} must be a boolean")
    for key in ("timestep_s", "impratio", "tolerance"):
        if not np.isfinite(settings[key]) or settings[key] <= 0:
            raise ValueError(f"scene.{key} must be positive and finite")
    for key in ("iterations", "ls_iterations"):
        if type(settings[key]) is not int or settings[key] <= 0:
            raise ValueError(f"scene.{key} must be a positive integer")
    table = settings["table"]
    vector(table["center_xy_m"], 2, "table center")
    shape = table.get("shape", "box")  # versions before the cylinder table have no shape field
    if shape == "box":
        size = vector(table["size_xy_m"], 2, "table size")
    elif shape == "cylinder":
        if table.get("size_xy_m") is not None:
            raise ValueError("A cylinder table has radius_m, not size_xy_m")
        size = vector([table["radius_m"]], 1, "table radius")
    else:
        raise ValueError(f"Unknown table shape: {shape}")
    if "yaw_deg" in table and (shape != "box" or type(table["yaw_deg"]) not in (int, float)
                               or not np.isfinite(table["yaw_deg"])):
        raise ValueError("table.yaw_deg turns a box table about the vertical by a finite angle")
    if np.any(size <= 0) or not np.isfinite(table["thickness_m"]) or table["thickness_m"] <= 0:
        raise ValueError("Table dimensions must be positive")
    if table["height_m"] is None or not np.isfinite(table["height_m"]):
        raise ValueError("Fix table.height_m in the sequence YAML before preprocessing")
    if type(settings.get("floor", False)) is not bool:
        raise ValueError("scene.floor must be a boolean")
    contact = settings["contact"]
    if contact["condim"] not in (1, 3, 4, 6):
        raise ValueError("Invalid MuJoCo contact dimensionality")
    if np.any(vector(contact["friction"], 3, "contact friction") < 0):
        raise ValueError("Contact friction must be nonnegative")
    if np.any(vector(contact["solref"], 2, "contact solref") <= 0):
        raise ValueError("This profile requires positive solref time constant/damping ratio")
    low, high, width, midpoint, power = vector(contact["solimp"], 5, "contact.solimp")
    if not (0 < low <= high < 1 and width > 0 and 0 < midpoint < 1 and power >= 1):
        raise ValueError("Invalid contact.solimp")
    for key in ("margin_m", "gap_m"):
        if not np.isfinite(contact[key]) or contact[key] < 0:
            raise ValueError(f"Contact {key} must be finite and nonnegative")
    if settings["cone"] not in {"elliptic", "pyramidal"}:
        raise ValueError("Unknown friction cone")
    import re
    for name, support in settings.get("supports", {}).items():
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name) or name == "table":
            raise ValueError("Support names must be simple identifiers other than table")
        if support.get("shape", "box") == "box":
            fields, size = {"pos_m", "quat_wxyz", "size_m", "basis"}, ("size_m", 3)
        elif support["shape"] == "cylinder":  # axis along the local z axis
            fields, size = {"shape", "pos_m", "quat_wxyz", "radius_m", "length_m", "basis"}, None
        else:
            raise ValueError(f"Unknown support shape: {support['shape']}")
        if set(support) - {"shape"} != fields - {"shape"} or not support["basis"]:
            raise ValueError("Each support needs pos_m, quat_wxyz, basis and full size_m (a box) "
                             "or radius_m and length_m (a cylinder)")
        vector(support["pos_m"], 3, "support position")
        dimensions = (vector(support["size_m"], 3, "support size") if size else
                      vector([support["radius_m"], support["length_m"]], 2, "support cylinder"))
        if np.any(dimensions <= 0):
            raise ValueError("Support dimensions must be positive")
        if not np.isclose(np.linalg.norm(vector(support["quat_wxyz"], 4, "support rotation")), 1, atol=1e-8):
            raise ValueError("Support quaternion must be normalized")


def scene_xml(settings):
    validate_settings(settings)
    root = ET.Element("mujoco", model="h2r_human_demo")
    ET.SubElement(root, "compiler", angle="radian", autolimits="true", inertiafromgeom="false",
                  balanceinertia="false", fusestatic="false", meshdir=".")
    option = ET.SubElement(root, "option", timestep=str(settings["timestep_s"]),
                  gravity=numbers(settings["gravity_m_s2"]), integrator=settings["integrator"],
                  solver=settings["solver"], iterations=str(settings["iterations"]),
                  ls_iterations=str(settings["ls_iterations"]), tolerance=str(settings["tolerance"]),
                  cone=settings["cone"], impratio=str(settings["impratio"]))
    ET.SubElement(option, "flag", **{
        key: "enable" if settings[key] else "disable" for key in ("nativeccd", "multiccd")})
    contact = settings["contact"]
    defaults = ET.SubElement(root, "default")
    ET.SubElement(defaults, "geom", friction=numbers(contact["friction"]),
                  condim=str(contact["condim"]), solref=numbers(contact["solref"]),
                  solimp=numbers(contact["solimp"]), margin=str(contact["margin_m"]),
                  gap=str(contact["gap_m"]), contype="1", conaffinity="1", density="0")
    assets = ET.SubElement(root, "asset")
    world = ET.SubElement(root, "worldbody")
    table = settings["table"]
    cylinder = table.get("shape", "box") == "cylinder"
    geom = ET.SubElement(world, "geom", name="table", type="cylinder" if cylinder else "box", group="3",
                         pos=numbers([*table["center_xy_m"], table["height_m"] - table["thickness_m"] / 2]),
                         size=numbers([table["radius_m"], table["thickness_m"] / 2] if cylinder else
                                      np.array([*table["size_xy_m"], table["thickness_m"]]) / 2),
                         rgba="0.55 0.48 0.40 1")
    if "yaw_deg" in table:  # A turned box; an axis-aligned table keeps the attribute-free geom.
        geom.set("quat", numbers(table_quat(table)))
    if settings.get("floor"):  # Infinite ground plane at z=0, below the placed table.
        ET.SubElement(world, "geom", name="floor", type="plane", group="3", size="0 0 1", pos="0 0 0",
                      rgba="0.62 0.62 0.60 1")
    for name, support in settings.get("supports", {}).items():
        cylinder = support.get("shape", "box") == "cylinder"
        ET.SubElement(world, "geom", name=f"support_{name}", type="cylinder" if cylinder else "box", group="3",
                      pos=numbers(support["pos_m"]), quat=numbers(support["quat_wxyz"]),
                      size=numbers([support["radius_m"], support["length_m"] / 2] if cylinder else
                                   np.asarray(support["size_m"])/2), rgba="0.55 0.48 0.40 1")
    return root, assets, world


def collision_rules(model, structure) -> dict:
    """The static collision geometry and the excluded object body pairs of a compiled scene."""
    import mujoco

    def static(name):
        index = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        if index < 0:
            return "absent"
        kind = mujoco.mjtGeom(model.geom_type[index]).name.removeprefix("mjGEOM_").lower()
        return f"static_{kind}" if model.geom_bodyid[index] == 0 else kind

    objects = {f"object_{name}" for name in structure["bodies"]}
    pairs = [[model.body(int(signature) >> 16).name, model.body(int(signature) & 0xFFFF).name]
             for signature in model.exclude_signature]
    # An assembled task adds the robot's own exclusions; only the object rules belong to the demo scene.
    return {"floor": static("floor"), "table": static("table"),
            "excluded_body_pairs": [pair for pair in pairs if set(pair) <= objects]}


def compiled_parameters(model, structure) -> dict:
    """Read effective values, including MuJoCo defaults absent from source XML."""
    import mujoco

    bodies = {}
    for name in structure["bodies"]:
        body = model.body(f"object_{name}")
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, body.iquat)
        rotation = rotation.reshape(3, 3)
        bodies[name] = {"mass_kg": float(body.mass[0]), "com_m": body.ipos.tolist(),
                        "inertia_kg_m2": (rotation @ np.diag(body.inertia) @ rotation.T).tolist()}
    geoms = {}
    for index in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, index)
        geoms[name] = {key: np.asarray(getattr(model, "geom_" + key)[index]).tolist()
                      for key in ("type", "size", "pos", "quat", "contype", "conaffinity", "condim",
                                  "friction", "solref", "solimp", "margin", "gap", "priority", "solmix")}
    result = {"mujoco_version": mujoco.__version__, "parts": bodies, "geoms": geoms,
              "options": {name: np.asarray(getattr(model.opt, name)).tolist()
                          for name in ("timestep", "gravity", "integrator", "solver", "iterations",
                                       "ls_iterations", "tolerance", "cone", "impratio", "disableflags",
                                       "enableflags")},
              "collision_rules": collision_rules(model, structure), "structure": structure}
    result["body_frames"] = {name: {"pos_m": model.body(f"object_{name}").pos.tolist(),
            "quat_wxyz": model.body(f"object_{name}").quat.tolist(),
            "parent": model.body(int(model.body(f"object_{name}").parentid[0])).name}
            for name in structure["bodies"]}
    result["joints"] = {}
    for name in structure["joints"]:
        j = model.joint(f"object_{name}")
        d = int(j.dofadr[0])
        result["joints"][name] = {
            "type": int(j.type[0]), "limited": bool(j.limited[0]), "limits_rad": j.range.tolist(),
            "axis": j.axis.tolist(), "origin_m": j.pos.tolist(),
            "damping": float(model.dof_damping[d]), "friction": float(model.dof_frictionloss[d]),
            "armature": float(model.dof_armature[d]), "solimpfriction": model.dof_solimp[d].tolist()}
        # Record springs only where authored or active.
        if (any(field in structure["joints"][name] for field in ("stiffness", "springref_rad"))
                or j.stiffness[0] != 0):
            result["joints"][name].update(
                stiffness=float(j.stiffness[0]),
                springref_rad=float(model.qpos_spring[int(j.qposadr[0])]))
    result["roots"] = {}
    for name in structure["roots"]:
        j = model.joint(f"object_{name}_free")
        d = int(j.dofadr[0])
        result["roots"][name] = {"type": int(j.type[0]),
            "damping": model.dof_damping[d:d+6].tolist(),
            "friction": model.dof_frictionloss[d:d+6].tolist(),
            "armature": model.dof_armature[d:d+6].tolist()}
    return result


def verify_compilation(path: Path, parts: dict, structure) -> tuple[object, dict]:
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(path))
    compiled = compiled_parameters(model, structure)
    for name, expected in parts.items():
        for field in ("mass_kg", "com_m", "inertia_kg_m2"):
            # A massless fixed body's inertial origin is compiler bookkeeping,
            # not a physical COM. Its mass and inertia must still match zero.
            if field == "com_m" and name in structure.get("fixed_bodies", {}):
                continue
            actual = np.asarray(compiled["parts"][name][field])
            target = np.asarray(expected[field])
            # MuJoCo diagonalizes fullinertia with finite eigensolver accuracy.
            # Compare tensor norms, not relative errors of near-zero cross terms.
            close = np.linalg.norm(actual - target) <= 1e-6 * np.linalg.norm(target) + 1e-12
            if not close:
                raise ValueError(f"Compiled {name}.{field} differs from resolved physics")
    for name, expected in structure["joints"].items():
        actual = compiled["joints"][name]
        for field in ("limits_rad", "axis", "damping", "friction", "armature", "solimpfriction",
                      "stiffness", "springref_rad"):
            if expected.get(field) is not None and not np.allclose(actual[field], expected[field]):
                raise ValueError(f"Compiled joint {name}.{field} differs from resolved physics")
    return model, compiled


def validate_structure(structure):
    """A small forest: free or fixed roots, and one bounded hinge per child."""
    import re
    bodies, roots, joints = structure["bodies"], structure["roots"], structure["joints"]
    names = list(bodies) + list(joints)
    if not bodies or len(set(names)) != len(names) or any(not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", n) for n in names):
        raise ValueError("Physical names must be simple identifiers")
    children = [j["child"] for j in joints.values()]
    fixed = set(structure.get("fixed_bodies", {}))
    from .collision_geometry import resolve_primitive
    for name, body in bodies.items():
        if "collision_primitive" in body:
            resolve_primitive(body["collision_primitive"])
            if name in fixed:
                raise ValueError("Collision primitives currently require an interaction body")
    if (not roots or len(set(roots)) != len(roots) or len(set(children)) != len(children)
            or set(roots) & set(children) or fixed & (set(roots) | set(children))
            or set(roots) | set(children) | fixed != set(bodies)):
        raise ValueError("Each body must be exactly one free root, fixed body or hinge child")
    for joint in joints.values():
        vector(joint["origin_m"], 3, "joint origin")
        vector(joint["rest_pos_m"], 3, "child rest position")
        quat = vector(joint["rest_quat_wxyz"], 4, "child rest quaternion")
        axis = vector(joint["axis"], 3, "joint axis")
        if not np.isclose(np.linalg.norm(quat), 1, atol=1e-8) or not np.isclose(np.linalg.norm(axis), 1, atol=1e-8):
            raise ValueError("Joint axis and rest quaternion must be normalized")
    for key in ("max_fk_position_m", "max_fk_rotation_deg", "max_table_penetration_m"):
        value = structure["validation"][key]
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"Physical validation tolerance must be finite and nonnegative: {key}")
    visited = set(roots) | fixed
    pending = list(joints.values())
    while pending:
        ready = [j for j in pending if j["parent"] in visited and j["type"] == "hinge"]
        if not ready:
            raise ValueError("Invalid, cyclic or unsupported physical joints")
        for joint in ready:
            visited.add(joint["child"])
            pending.remove(joint)
    targets = structure["scoring_parts"]
    if not targets or len(set(targets)) != len(targets) or not set(targets) <= set(bodies):
        raise ValueError("scoring_parts must be a nonempty unique subset of scene bodies")


def set_reference_state(model, data, arrays, structure, index):
    order = list(structure["bodies"])
    for name in structure["roots"]:
        i = order.index(name)
        q = int(model.joint(f"object_{name}_free").qposadr[0])
        data.qpos[q:q+7] = np.r_[arrays["part_pos_m"][index, i], arrays["part_quat_wxyz"][index, i]]
    for name in structure["joints"]:
        q = int(model.joint(f"object_{name}").qposadr[0])
        data.qpos[q] = arrays[f"joint_{name}_rad"][index]


def write_named_scene(path, settings, parts, resources, structure, arrays):
    """Write explicit bodies and roots; affordance metadata never defines physics."""
    import mujoco

    validate_structure(structure)
    root, assets, world = scene_xml(settings)
    nodes = {}
    parent_joint = {j["child"]: (name, j) for name, j in structure["joints"].items()}

    def add_body(name):
        if name in nodes:
            return nodes[name]
        if name in structure["roots"] or name in structure.get("fixed_bodies", {}):
            i = list(structure["bodies"]).index(name)
            node = ET.SubElement(world, "body", name=f"object_{name}", pos=numbers(arrays["part_pos_m"][0, i]),
                                 quat=numbers(arrays["part_quat_wxyz"][0, i]))
            if name in structure["roots"]:
                ET.SubElement(node, "freejoint", name=f"object_{name}_free")
        else:
            key, joint = parent_joint[name]
            node = ET.SubElement(add_body(joint["parent"]), "body", name=f"object_{name}",
                                 pos=numbers(joint["rest_pos_m"]), quat=numbers(joint["rest_quat_wxyz"]))
            attrs = dict(name=f"object_{key}", type="hinge", axis=numbers(joint["axis"]),
                         pos=numbers(joint["origin_m"]), range=numbers(joint["limits_rad"]), limited="true",
                         damping=str(joint["damping"]), frictionloss=str(joint["friction"]), armature=str(joint["armature"]))
            for field, attribute in (("stiffness", "stiffness"), ("springref_rad", "springref")):
                if field in joint:
                    attrs[attribute] = str(joint[field])
            if joint.get("solimpfriction") is not None:
                attrs["solimpfriction"] = numbers(joint["solimpfriction"])
            ET.SubElement(node, "joint", **attrs)
        nodes[name] = node
        part = parts[name]
        inertia = np.asarray(part["inertia_kg_m2"])
        # Preserve small cross terms without MuJoCo's fullinertia eigensolver
        # rounding; the reconstructed tensor is still checked after compilation.
        principal, axes = np.linalg.eigh(inertia)
        if np.linalg.det(axes) < 0:
            axes[:, 0] *= -1
        inertia_quat = np.empty(4)
        mujoco.mju_mat2Quat(inertia_quat, axes.ravel())
        if name not in structure.get("fixed_bodies", {}):
            ET.SubElement(node, "inertial", pos=numbers(part["com_m"]), mass=str(part["mass_kg"]),
                          quat=numbers(inertia_quat), diaginertia=numbers(principal))
        for kind, files in (("visual", [resources[name]["visual"]]), ("collision", resources[name]["collision"])):
            for index, filename in enumerate(files):
                key = f"{name}_visual" if kind == "visual" else f"{name}_collision_{index}"
                ET.SubElement(assets, "mesh", name=key, file=filename)
                ET.SubElement(node, "geom", name=key, type="mesh", mesh=key,
                              group="2" if kind == "visual" else "3", contype="0" if kind == "visual" else "1",
                              conaffinity="0" if kind == "visual" else "1", rgba="0.8 0.45 0.18 1")
        if "collision_primitive" in resources[name]:
            from .collision_geometry import resolve_primitive
            primitive = resolve_primitive(resources[name]["collision_primitive"])
            if resources[name]["collision"]:
                raise ValueError(f"A collision primitive replaces all collision meshes: {name}")
            ET.SubElement(node, "geom", name=f"{name}_collision_0", type=primitive["type"],
                          size=numbers([primitive["radius_m"], primitive["half_length_m"]]),
                          pos=numbers(primitive["pos_m"]), quat=numbers(primitive["quat_wxyz"]),
                          group="3", contype="1", conaffinity="1", rgba="0.8 0.45 0.18 1")
        return node

    for name in parts:
        add_body(name)
    contact = ET.SubElement(root, "contact")
    for joint in structure["joints"].values():
        ET.SubElement(contact, "exclude", body1=f"object_{joint['parent']}", body2=f"object_{joint['child']}")
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"),
              assets={p.as_posix(): (path.parent / p).read_bytes() for p in
                      [Path(r["visual"]) for r in resources.values()] +
                      [Path(f) for r in resources.values() for f in r["collision"]]})
    data = mujoco.MjData(model)
    set_reference_state(model, data, arrays, structure, 0)
    ET.SubElement(ET.SubElement(root, "keyframe"), "key", name="reference_initial", qpos=numbers(data.qpos))
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding="unicode")


def inspect_named_trajectory(model, arrays, structure, *, strict=True, check_table=True, check_dynamics=True):
    import mujoco
    from scipy.spatial.transform import Rotation

    data = mujoco.MjData(model)
    table = model.geom("table").id
    support_ids = {g for g in range(model.ngeom) if model.geom(g).name.startswith("support_")} | {table}
    depths, position_errors, rotation_errors = [], [], []
    body_ids = [model.body(f"object_{n}").id for n in structure["bodies"]]
    for i in range(len(arrays["time_s"])):
        set_reference_state(model, data, arrays, structure, i)
        if check_table:
            mujoco.mj_forward(model, data)
            depths.append(max((max(0., -float(c.dist)) for c in data.contact
                               if support_ids.intersection((c.geom1, c.geom2))), default=0.))
        else:
            mujoco.mj_kinematics(model, data)
        position_errors.append(float(np.linalg.norm(data.xpos[body_ids] - arrays["part_pos_m"][i], axis=-1).max()))
        expected = Rotation.from_quat(arrays["part_quat_wxyz"][i], scalar_first=True)
        actual = Rotation.from_quat(data.xquat[body_ids], scalar_first=True)
        rotation_errors.append(float(np.rad2deg((actual.inv() * expected).magnitude()).max()))
    limits = structure["validation"]
    passed = ((not check_table or max(depths) <= limits["max_table_penetration_m"]) and max(position_errors) <= limits["max_fk_position_m"]
              and max(rotation_errors) <= limits["max_fk_rotation_deg"])
    if strict and not passed:
        raise ValueError(f"Scene geometry exceeds fixed tolerances: penetration={max(depths) if check_table else None}, FK={max(position_errors)}, rotation={max(rotation_errors)}")
    mujoco.mj_resetDataKeyframe(model, data, model.key("reference_initial").id)
    finite, steps = True, 0
    for step in range(120 if check_dynamics else 0):
        steps = step + 1
        mujoco.mj_step(model, data)
        if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all() or any(w.number for w in data.warning):
            finite = False
            if strict:
                raise ValueError("Invalid free scene dynamics")
            break
    return {"frames_checked": len(arrays["time_s"]), "table_collision_check_enabled": check_table,
            "max_table_penetration_m": max(depths) if check_table else None,
            "worst_frame_idx": int(np.argmax(depths)) if check_table else None,
            "frame_clock": "native" if "source_frame" in arrays else "output",
            "worst_source_frame": int(arrays.get("source_frame", arrays.get("source_frame_left"))[np.argmax(depths)]) if check_table else None,
            "max_fk_position_m": max(position_errors),
            "max_fk_rotation_deg": max(rotation_errors),
            "free_step_check": {"enabled": check_dynamics, "status": "completed" if check_dynamics else "disabled",
                                "steps": steps, "finite": finite if check_dynamics else None},
            "passed": bool(passed and finite),
            "note": "Input reference frames, FK and free dynamics diagnostics; not controlled task success."}
