"""Prepare robot packages (one <arm>_<hand> robot each) and inspect their physics."""

from copy import deepcopy
from importlib.metadata import version
from pathlib import Path
import re
import shutil
import sys
import tempfile
import xml.etree.ElementTree as ET

import numpy as np
from omegaconf import OmegaConf

import h2r_io
from h2r_io.files import content_hash, read_json, sha256, write_json
from h2r_io.robot import POSE_UNIT, seal_robot

from .. import equivalence
from ..config import config_directory, hydra_overrides, suite_version_directory, suites_directory
from ..console import stdout_to_stderr

# Part of every robot recipe. Raise it when a code change makes a recipe produce a different package, so that
# the result gets a new robot_id; a rebuild that changes a package under its old id is refused.
REVISION = 1
SIDES = ("left", "right")
HAND_FIELDS = {"wrist_body", "wrist_frame_in_body", "arm", "fingers"}
# Structure: which joints form the base, the body and each hand's arm and fingers, and how each group is
# commanded. It describes the packaged model and cannot be overridden; only physics values can.
STRUCTURE = ("name", "hand_selection", "base", "body", "hands")
HAND_SELECTIONS = ("by_task", "all")  # a package holds the hands its task uses, or always every hand
BASE_KINDS = ("planar", "floating")  # a mobile base on the floor, or a free root (humanoid)
CONTROLS = ("position", "velocity", "pose", "none")  # how a method commands a group
IMPLEMENTED = {"kind": ("planar",), "control": ("position", "velocity", "pose")}  # what the bench evaluates so far
VELOCITY_GROUPS = ("base",)  # the groups velocity control is implemented for
POSE_GROUPS = ("arm",)  # a hand's arm may be one free joint commanded by its world pose (a virtual wrist)
POSE_SERVO = {"translation": "mass", "rotation": "inertia"}  # each half of the pose servo and its own inertia
BASE_LIMITS = ("max_velocity", "max_acceleration")  # per base joint, in its units per s and per s²


def compose_config(suite_version, overrides=()):
    """Compose prepare-robot with the robot group of one suite version."""
    from hydra import compose, initialize_config_dir

    with initialize_config_dir(config_dir=str(config_directory()), version_base="1.3"):
        return compose(config_name="prepare_robot",
                       overrides=hydra_overrides([f"suite_version={suite_version}", *overrides]))


def _keys(value, template, label):
    if not isinstance(value, dict) or set(value) != set(template):
        raise ValueError(f"{label} requires exactly these fields: {sorted(template)}")
    for key, item in template.items():
        if isinstance(item, dict):
            _keys(value[key], item, f"{label}.{key}")


def _number(value, label, *, positive=False):
    if (type(value) not in (int, float) or not np.isfinite(value)
            or value < 0 or (positive and value == 0)):
        bound = "positive" if positive else "nonnegative"
        raise ValueError(f"{label} must be finite and {bound}")


def robot_names(suite_version) -> list[str]:
    """The robots of one suite version: each has a configuration and a model folder of its name."""
    return sorted(path.stem for path in (suite_version_directory(suite_version) / "robot").glob("*.yaml"))


def _group(value, label, *, base=False) -> list[str]:
    """Check one joint group of a configuration and return its joints."""
    fields = {"kind", "joints", "control"} if base else {"joints", "control"}
    # A position-controlled base may limit its reference's velocity and acceleration (BASE_LIMITS).
    limits = set(BASE_LIMITS) if base and isinstance(value, dict) and set(value) - fields else set()
    if not isinstance(value, dict) or set(value) != fields | limits:
        raise ValueError(f"{label} requires exactly these fields: {sorted(fields)}, optionally {list(BASE_LIMITS)}")
    joints = value["joints"]
    if (not isinstance(joints, list) or not joints or not all(isinstance(j, str) for j in joints)
            or len(set(joints)) != len(joints)):
        raise ValueError(f"{label}.joints must list distinct joint names")
    for key, allowed in (("kind", BASE_KINDS), ("control", CONTROLS)):
        if key in value:
            if value[key] not in allowed:
                raise ValueError(f"{label}.{key} must be one of {list(allowed)}")
            if value[key] not in IMPLEMENTED[key]:
                raise ValueError(f"{label}.{key}: {value[key]} is not implemented by the bench")
    if limits:
        if value["control"] != "position":
            raise ValueError(f"{label}: {list(BASE_LIMITS)} apply to a position-controlled base")
        for key in BASE_LIMITS:
            if not isinstance(value[key], list) or len(value[key]) != len(joints):
                raise ValueError(f"{label}.{key} must give one value per joint")
            for item in value[key]:
                _number(item, f"{label}.{key}", positive=True)
    return joints


def robot_groups(robot: dict) -> dict[str, dict]:
    """The configured joint groups by label (base, body, <side>.arm, <side>.fingers), each checked."""
    groups = {name: robot[name] for name in ("base", "body") if name in robot}
    if set(robot["hands"]) - set(SIDES) or not robot["hands"]:
        raise ValueError("Hands must explicitly name left and/or right")
    for side, hand in robot["hands"].items():
        if set(hand) != HAND_FIELDS:
            raise ValueError(f"robot.hands.{side} requires exactly these fields: {sorted(HAND_FIELDS)}")
        groups.update({f"{side}.arm": hand["arm"], f"{side}.fingers": hand["fingers"]})
    named = [joint for label, group in groups.items() for joint in _group(group, label, base=label == "base")]
    for label, group in groups.items():
        if group["control"] == "velocity" and label not in VELOCITY_GROUPS:
            raise ValueError(f"{label}.control: velocity is implemented for {', '.join(VELOCITY_GROUPS)} only")
        if group["control"] == "pose" and label.split(".")[-1] not in POSE_GROUPS:
            raise ValueError(f"{label}.control: pose is implemented for a hand's {', '.join(POSE_GROUPS)} only")
    if len(set(named)) != len(named):
        raise ValueError("Every joint belongs to exactly one group")
    return groups


def validate_robot(robot: dict, suite_version) -> None:
    """Select a robot of the suite version; only its physical values may be overridden."""
    name = robot.get("name")
    if not isinstance(name, str) or name not in robot_names(suite_version):
        raise ValueError(f"Unsupported robot in suite version {suite_version}: {name!r}")
    template = OmegaConf.to_container(OmegaConf.load(suite_version_directory(suite_version) / "robot" / f"{name}.yaml"),
                                      resolve=True)
    _keys(robot, template, "robot")
    for key in STRUCTURE:
        if robot.get(key) != template.get(key):
            raise ValueError(f"robot.{key} must describe the packaged {name}")
    if robot.get("hand_selection", "by_task") not in HAND_SELECTIONS:
        raise ValueError(f"hand_selection must be one of {list(HAND_SELECTIONS)}")
    groups = robot_groups(robot)
    if ("base" in robot or "body" in robot) and robot.get("hand_selection") != "all":
        raise ValueError("A robot with base or body joints is packaged whole (hand_selection: all)")
    physics = robot["physics"]
    if "command_delay_s" in physics:
        delays = physics["command_delay_s"]
        _keys(delays, {"arm": None, "fingers": None}, "physics.command_delay_s")
        for group, seconds in delays.items():
            _number(seconds, f"command_delay_s.{group}")
            if seconds and any(hand[group]["control"] != "position" for hand in robot["hands"].values()):
                raise ValueError(f"command_delay_s.{group} requires position control for a nonzero delay")
    friction = physics["contact_friction"]
    if not isinstance(friction, list) or len(friction) != 3:
        raise ValueError("contact_friction must list sliding, torsional and rolling friction")
    for value in friction:
        _number(value, "contact_friction")
    boolean_fields = {"actuator_ctrl_limited": physics["actuator_ctrl_limited"]}
    mesh = physics["collision_mesh_simplification"]
    boolean_fields["collision_mesh_simplification.enabled"] = mesh["enabled"]
    if type(mesh["maxhullvert"]) is not int or mesh["maxhullvert"] < 4:
        raise ValueError("maxhullvert must be an integer >= 4")
    # Position servos outside the fingers: base, body and arm joints.
    servos = {joint for label, group in groups.items() if not label.endswith(".fingers")
              and group["control"] == "position" for joint in group["joints"]}
    grouped = []
    for name, group in physics["position_actuator_overrides"].items():
        if group["joints"] != template["physics"]["position_actuator_overrides"][name]["joints"]:
            raise ValueError(f"position_actuator_overrides.{name}.joints must describe the packaged {robot['name']}")
        grouped.extend(group["joints"])
        boolean_fields[f"{name}.enabled"] = group["enabled"]
        _number(group["kp"], f"{name}.kp", positive=True)
        _number(group["dampratio"], f"{name}.dampratio")
        if group["armature"] is not None:
            _number(group["armature"], f"{name}.armature")
    if len(set(grouped)) != len(grouped) or not set(grouped) <= servos:
        raise ValueError("position_actuator_overrides groups must hold distinct base, body or arm position servos")
    # The servo of every pose joint: stiffness, damping ratio and the mass and inertia of the body it drives.
    if any(group["control"] == "pose" for group in groups.values()) != ("pose_servo" in physics):
        raise ValueError("physics.pose_servo is required exactly when an arm is commanded by pose")
    for part, inertia in POSE_SERVO.items() if "pose_servo" in physics else ():
        values = physics["pose_servo"][part]
        _number(values["kp"], f"pose_servo.{part}.kp", positive=True)
        _number(values["dampratio"], f"pose_servo.{part}.dampratio")
        _number(values[inertia], f"pose_servo.{part}.{inertia}", positive=True)
    finger = physics["finger_joints"]
    if finger["kv"] is not None and finger["dampratio"] is not None:
        raise ValueError("finger_joints.kv and dampratio are mutually exclusive")
    for key, value in finger.items():
        if value is None:
            continue
        if key == "actgravcomp":
            boolean_fields[key] = value
        else:
            _number(value, f"finger_joints.{key}", positive=key in {"kp", "max_torque_nm"})
    for key, value in boolean_fields.items():
        if type(value) is not bool:
            raise ValueError(f"{key} must be boolean")


def selected_hands(robot: dict, hands) -> list[str]:
    """The package's sides in a fixed order: the requested hands, or every hand of an `all` robot.

    `hands` are the hands a task uses; a robot whose hands are one body (hand_selection: all) is always
    packaged whole, and the task's hands only decide what is scored.
    """
    if (not isinstance(hands, (list, tuple)) or not hands or len(set(hands)) != len(hands)
            or not set(hands) <= set(robot["hands"])):
        raise ValueError(f"hands must be a nonempty unique subset of {sorted(robot['hands'])}")
    if robot.get("hand_selection", "by_task") == "all":
        hands = robot["hands"]
    return [side for side in SIDES if side in hands]


def joint_controls(semantics: dict) -> dict[str, str]:
    """The control of every robot joint, in `joint_names` order."""
    return {name: role["control"] for name, role in h2r_io.joint_roles(semantics).items()}


def actuated_joints(semantics: dict) -> list[str]:
    """The joints with their own actuator, in `joint_names` order: every joint except the pose joints."""
    return [name for name, control in joint_controls(semantics).items() if control != "pose"]


JOINT_WIDTHS = {0: (7, 6), 1: (4, 3), 2: (1, 1), 3: (1, 1)}  # MuJoCo joint type -> (qpos, qvel) width


def joint_addresses(model, semantics: dict) -> tuple[list[int], list[int]]:
    """The model's qpos and qvel addresses of the robot's q and v layouts (h2r_io.joint_layout), column by column."""
    q, v = [], []
    for name, (q_columns, v_columns) in h2r_io.joint_layout(semantics).items():
        joint = model.joint(name)
        q_start, v_start = int(joint.qposadr[0]), int(joint.dofadr[0])
        if JOINT_WIDTHS[int(joint.type[0])] != (q_columns.stop - q_columns.start, v_columns.stop - v_columns.start):
            raise ValueError(f"Joint {name} does not have the width of its unit")
        q += range(q_start, q_start + q_columns.stop - q_columns.start)
        v += range(v_start, v_start + v_columns.stop - v_columns.start)
    return q, v


def actuator_map(model, joint_names: list[str], controls: dict[str, str] | None = None) -> dict[str, int]:
    """Resolve each joint's unit-gear servo by joint name, never by array order.

    A `position` joint (the default) has a position servo, gain kp and bias [0, -kp, -kv]; a `velocity`
    joint has a velocity servo, gain kv and bias [0, 0, -kv].
    """
    import mujoco

    result = {}
    for name in joint_names:
        control = (controls or {}).get(name, "position")
        joint = model.joint(name)
        matches = np.flatnonzero((model.actuator_trnid[:, 0] == joint.id)
                                 & (model.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT))
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one joint {control} actuator for {name}")
        index = int(matches[0])
        gain = model.actuator_gainprm[index, 0]
        bias = model.actuator_biasprm[index, :3]
        expected = [0, -gain] if control == "position" else [0, 0, -gain]
        if (int(joint.type[0]) not in (mujoco.mjtJoint.mjJNT_SLIDE, mujoco.mjtJoint.mjJNT_HINGE)
                or model.actuator_gaintype[index] != mujoco.mjtGain.mjGAIN_FIXED
                or model.actuator_biastype[index] != mujoco.mjtBias.mjBIAS_AFFINE
                or model.actuator_dyntype[index] != mujoco.mjtDyn.mjDYN_NONE
                or gain <= 0 or not np.array_equal(bias[:len(expected)], expected)
                or not np.array_equal(model.actuator_gear[index], [1, 0, 0, 0, 0, 0])):
            raise ValueError(f"Expected a scalar unit-gear {control} servo for {name}")
        result[name] = index
    return result


MESH_REFERENCE = '"../../../_meshes/'  # How model files in suites/<version>/robot/<name>/ reach the shared meshes.


def robot_source(suite_version, name: str) -> tuple[Path, dict]:
    """The model folder of a suite version's robot and its manifest, checked against its files.

    The folder has the robot's name; its manifest names the arm and the hand model. The manifest pins
    the folder's model files and every file it uses from the shared, add-only suites/_meshes/, so a mesh
    changed in place fails.
    """
    source = suite_version_directory(suite_version) / "robot" / name
    manifest = OmegaConf.to_container(OmegaConf.load(source / "manifest.yaml"), resolve=True)
    if not all(isinstance(manifest.get(key), str) and manifest[key] for key in ("arm", "hand")):
        raise ValueError(f"{suite_version}/robot/{name}/manifest.yaml must name its arm and hand")
    for root, key in ((source, "files_sha256"), (suites_directory() / "_meshes", "shared_files_sha256")):
        for relative, expected in manifest[key].items():
            path = root / relative
            if not path.is_file() or sha256(path) != expected:
                raise ValueError(f"{suite_version}/robot/{name}/manifest.yaml: {key} entry {relative} is missing or changed")
    return source, manifest


def arm_chain(model, wrist_body: int) -> list[str]:
    """Every joint on the path from the world to the wrist body, base first: the serial arm."""
    chain, body = [], wrist_body
    while body:
        first = int(model.body_jntadr[body])
        chain[:0] = [model.joint(first + index).name for index in range(int(model.body_jntnum[body]))]
        body = int(model.body_parentid[body])
    return chain


def _subtree(model, root: int) -> set[int]:
    """The bodies below `root`, excluding it."""
    below = set()
    for body in range(1, model.nbody):
        parent = int(model.body_parentid[body])
        while parent and parent != root:
            parent = int(model.body_parentid[parent])
        if parent == root:
            below.add(body)
    return below


def hand_semantics(model, hands: dict, base=(), body=()) -> dict:
    """Validate each hand's measurement frame, its chain from the world and its finger joints.

    A hand's chain from the world to its wrist body is the `base` joints, then the `body` joints on that
    chain (in `body` order), then the hand's own arm joints. Its finger joints are every joint below the
    wrist body, all hinges.
    """
    import mujoco

    if not hands or not set(hands) <= set(SIDES):
        raise ValueError("Hands must explicitly name left and/or right")
    for side, hand in hands.items():
        if set(hand) != HAND_FIELDS:
            raise ValueError(f"Invalid hand fields: {side}")
        wrist = model.body(hand["wrist_body"]).id
        pose = np.asarray(hand["wrist_frame_in_body"], dtype=float)
        if (pose.shape != (7,) or not np.isfinite(pose).all()
                or not np.isclose(np.linalg.norm(pose[3:]), 1, atol=1e-10, rtol=0)):
            raise ValueError(f"Invalid wrist frame: {side}")
        chain = arm_chain(model, wrist)
        if chain != [*base, *(joint for joint in body if joint in chain), *hand["arm"]["joints"]]:
            raise ValueError(f"The chain from the world to the {side} wrist body must be the base joints, "
                             "the body joints on it and the arm joints, in order")
        below = _subtree(model, wrist)
        fingers = {model.joint(j).name for j in range(model.njnt) if int(model.jnt_bodyid[j]) in below}
        if set(hand["fingers"]["joints"]) != fingers or any(
                model.joint(name).type[0] != mujoco.mjtJoint.mjJNT_HINGE for name in fingers):
            raise ValueError(f"The {side} finger joints must be exactly the hinges below its wrist body")
    return hands


def _pose_semantics(model, side: str, hand: dict) -> int:
    """A pose arm is one free joint on a body that carries only its own mass and the hand.

    The body (a child of the world, as MuJoCo requires of a free joint) has no geometry; its joint has no
    actuator, damping, dry friction or armature; the wrist body is welded to it, frame on frame, so the joint's
    position is the wrist pose. Returns the body id.
    """
    import mujoco

    joints = hand["arm"]["joints"]
    joint = model.joint(joints[0])
    body, dof = int(joint.bodyid[0]), int(joint.dofadr[0])
    wrist = model.body(hand["wrist_body"]).id
    if len(joints) != 1 or int(joint.type[0]) != mujoco.mjtJoint.mjJNT_FREE:
        raise ValueError(f"The {side} pose arm must be one free joint")
    if int(model.body_geomnum[body]) or not model.body_mass[body] > 0:
        raise ValueError(f"The {side} pose joint's body must have mass and no geometry")
    if any(np.any(values[dof:dof + 6]) for values in (model.dof_damping, model.dof_frictionloss, model.dof_armature)):
        raise ValueError(f"The {side} pose joint must have no damping, dry friction or armature")
    if (int(model.body_parentid[wrist]) != body or int(model.body_jntnum[wrist])
            or np.any(model.body_pos[wrist]) or not np.array_equal(model.body_quat[wrist], [1, 0, 0, 0])):
        raise ValueError(f"The {side} wrist body must be welded to its pose joint's body, frame on frame")
    return body


def pose_servos(model, semantics: dict, servo: dict) -> dict:
    """Each pose joint's servo: its body and isotropic gains, kd = 2 dampratio sqrt(kp M).

    M is the mean of the joint's three translational (mass) or three rotational (inertia) reflected inertias
    at the model's zero pose.
    """
    result = {}
    for name in (n for n, control in joint_controls(semantics).items() if control == "pose"):
        joint = model.joint(name)
        dof = int(joint.dofadr[0])
        entry = {"body": model.body(int(joint.bodyid[0])).name}
        for part, dofs in (("translation", slice(dof, dof + 3)), ("rotation", slice(dof + 3, dof + 6))):
            kp, ratio = float(servo[part]["kp"]), float(servo[part]["dampratio"])
            entry[f"kp_{part}"] = kp
            entry[f"kd_{part}"] = 2 * ratio * float(np.sqrt(kp * np.mean(model.dof_M0[dofs])))
        result[name] = entry
    return result


def _base_semantics(model, base: dict) -> None:
    """A planar base moves on the floor: slides along horizontal axes and hinges about the vertical."""
    import mujoco

    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    for name in base["joints"]:
        joint = model.joint(name)
        axis = data.xaxis[joint.id]
        kind = int(joint.type[0])
        if not ((kind == mujoco.mjtJoint.mjJNT_SLIDE and abs(axis[2]) < 1e-9)
                or (kind == mujoco.mjtJoint.mjJNT_HINGE and abs(abs(axis[2]) - 1) < 1e-9)):
            raise ValueError(f"A planar base joint slides horizontally or turns about the vertical: {name}")


def colliding_geoms(model) -> np.ndarray:
    """Geoms that can make contact: nonzero collision masks or an explicit contact pair."""
    enabled = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
    enabled[model.pair_geom1] = enabled[model.pair_geom2] = True
    return enabled


def finger_map(hand: str) -> Path | None:
    """The finger regions of a hand model; an evaluation setting, looked up by hand name."""
    path = config_directory() / "evaluation" / "hands" / hand / "fingers.yaml"
    return path if path.is_file() else None


def finger_regions(model, hand: str, hands: dict) -> dict | None:
    """Ordered finger regions of the given hands, checked against a compiled model that contains them.

    Every body below a wrist body belongs to exactly one finger of that side, so a fixed fingertip
    cannot fall outside its finger. Each region lists its bodies that carry collision geometry, the
    bodies whose contacts the finger reports. Returns None for a hand model without a finger map.
    """
    import mujoco

    path = finger_map(hand)
    if path is None:
        return None
    source = path.relative_to(config_directory()).as_posix()
    data = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    fingers = data.get("fingers") if isinstance(data, dict) and set(data) == {"fingers"} else None
    if (not isinstance(fingers, dict) or not fingers or any(
            not isinstance(names, list) or not names or not all(isinstance(n, str) and "{side}" in n for n in names)
            for names in fingers.values())):
        raise ValueError(f"{source}: fingers must map names to nonempty lists of '{{side}}' body patterns")
    if not hands or not set(hands) <= set(SIDES):
        raise ValueError("Finger regions need the left and/or right hand")
    colliding = set(model.geom_bodyid[colliding_geoms(model)].tolist())
    regions, assigned = [], {}
    for side in (s for s in SIDES if s in hands):
        wrist = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, hands[side]["wrist_body"])
        if wrist < 0:
            raise ValueError(f"Missing wrist body: {hands[side]['wrist_body']}")
        below = _subtree(model, wrist)
        for finger, patterns in fingers.items():
            bodies = []
            for name in (pattern.format(side=side) for pattern in patterns):
                body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
                if body < 0:
                    raise ValueError(f"Finger body missing from the model: {name}")
                if body not in below:
                    raise ValueError(f"Finger body is not below the {side} wrist: {name}")
                if body in assigned:
                    raise ValueError(f"Finger body {name} belongs to both {assigned[body]} and {side}_{finger}")
                assigned[body] = f"{side}_{finger}"
                bodies.append(body)
            touching = [model.body(b).name for b in bodies if b in colliding]
            if not touching:
                raise ValueError(f"Finger {side}_{finger} has no collision geometry")
            regions.append({"name": f"{side}_{finger}", "side": side, "finger": finger, "bodies": touching})
        missing = sorted(model.body(b).name for b in below - set(assigned))
        if missing:
            raise ValueError(f"Hand bodies outside every finger of the {side} hand: {missing}")
    return {"regions": regions, "source": source, "sha256": sha256(path)}


def model_semantics(model, robot: dict, hands: list[str], identity: dict) -> dict:
    """Describe the robot restricted to `hands` from its MJCF, retaining both independent orders.

    `identity` names the arm and hand of the robot's model folder.
    """
    import mujoco

    names = [model.joint(i).name for i in range(model.njnt)]
    groups = {name: robot[name] for name in ("base", "body") if name in robot}
    selected = {side: robot["hands"][side] for side in hands}
    listed = [joint for group in groups.values() for joint in group["joints"]]
    listed += [joint for hand in selected.values() for key in ("arm", "fingers") for joint in hand[key]["joints"]]
    if len(set(listed)) != len(listed) or set(listed) != set(names):
        raise ValueError("The base, body, arm and finger groups must hold every robot joint exactly once")
    # One unit-gear servo per joint, of its group's control; a pose joint has none (UniSim's floating-root
    # servo drives it), and only pose joints are free.
    controls = {joint: group["control"] for group in [*groups.values(), *(hand[key] for hand in selected.values()
                                                                          for key in ("arm", "fingers"))]
                for joint in group["joints"]}
    actuated = [name for name in names if controls[name] != "pose"]
    if not names or model.nu != len(actuated):
        raise ValueError("Every position or velocity joint must have one actuator, and a pose joint none")
    actuator_map(model, actuated, controls)
    pose = [side for side, hand in selected.items() if hand["arm"]["control"] == "pose"]
    for side in pose:
        _pose_semantics(model, side, selected[side])
    free = {name for name in names if model.joint(name).type[0] == mujoco.mjtJoint.mjJNT_FREE}
    if free != {name for name in names if controls[name] == "pose"}:
        raise ValueError("The robot's free joints must be exactly its pose joints")
    if "base" in groups:
        _base_semantics(model, groups["base"])
    hand_semantics(model, selected, groups.get("base", {}).get("joints", []), groups.get("body", {}).get("joints", []))
    units = {int(mujoco.mjtJoint.mjJNT_SLIDE): "m", int(mujoco.mjtJoint.mjJNT_HINGE): "rad",
             int(mujoco.mjtJoint.mjJNT_FREE): POSE_UNIT}
    semantics = {
        "arm": identity["arm"], "hand": identity["hand"],
        "joint_names": names,
        "joint_units": [units[int(model.joint(name).type[0])] for name in names],
        "joint_groups": groups,
        "actuator_names": [model.actuator(i).name for i in range(model.nu)],
        "actuator_joint_names": [model.joint(int(model.actuator_trnid[i, 0])).name
                                 for i in range(model.nu)],
        "body_names": [model.body(i).name for i in range(1, model.nbody)],
        "hands": selected,
    }
    if pose:
        semantics["pose_servos"] = pose_servos(model, semantics, robot["physics"]["pose_servo"])
    if "command_delay_s" in robot.get("physics", {}):
        semantics["command_delay_s"] = robot["physics"]["command_delay_s"]
    return semantics


def compiled_parameters(model, semantics: dict) -> dict:
    """Name-based summary remains comparable after attachment to a base scene."""
    import mujoco

    mapping = actuator_map(model, actuated_joints(semantics), joint_controls(semantics))
    joints = {}
    for name, unit in zip(semantics["joint_names"], semantics["joint_units"]):
        joint = model.joint(name)
        dof = int(joint.dofadr[0])
        if unit == POSE_UNIT:
            # A free joint driven by the floating-root servo: its servo and the reflected inertia it was tuned for.
            servo = semantics["pose_servos"][name]
            reflected = model.dof_M0[dof:dof + 6]
            joints[name] = {
                "unit": unit, "body": model.body(int(joint.bodyid[0])).name, "type": int(joint.type[0]),
                "servo": servo, "dof_M0": reflected.tolist(),
                "damping_ratio": [servo[f"kd_{part}"] / (2 * float(np.sqrt(servo[f"kp_{part}"] * m)))
                                  for part, m in zip(["translation"] * 3 + ["rotation"] * 3, reflected)],
                **{field: model_field[dof:dof + 6].tolist() for field, model_field in (
                    ("friction", model.dof_frictionloss), ("damping", model.dof_damping),
                    ("armature", model.dof_armature))}}
            continue
        actuator = model.actuator(mapping[name])
        joints[name] = {
            "unit": unit, "body": model.body(int(joint.bodyid[0])).name,
            "type": int(joint.type[0]), "axis": joint.axis.tolist(), "pos": joint.pos.tolist(),
            "limited": bool(joint.limited[0]), "range": joint.range.tolist(),
            "actuator": actuator.name, "ctrl_limited": bool(actuator.ctrllimited[0]),
            "ctrlrange": actuator.ctrlrange.tolist(),
            "force_limited": bool(actuator.forcelimited[0]), "forcerange": actuator.forcerange.tolist(),
            "joint_force_limited": bool(model.jnt_actfrclimited[joint.id]),
            "joint_forcerange": model.jnt_actfrcrange[joint.id].tolist(),
            "actgravcomp": bool(model.jnt_actgravcomp[joint.id]),
            # Position stiffness (zero for a velocity servo) and velocity gain.
            "kp": float(-actuator.biasprm[1]), "kv": float(-actuator.biasprm[2]),
            "friction": float(model.dof_frictionloss[dof]), "damping": float(model.dof_damping[dof]),
            "armature": float(model.dof_armature[dof]),
        }
    bodies, geoms, meshes = {}, {}, {}
    for name in semantics["body_names"]:
        body = model.body(name)
        bodies[name] = {"parent": model.body(int(body.parentid[0])).name,
                        **{field: np.asarray(getattr(model, "body_" + field)[body.id]).tolist() for field in
                           ("pos", "quat", "mass", "ipos", "iquat", "inertia", "gravcomp")}}
        for local_index, index in enumerate(np.flatnonzero(model.geom_bodyid == body.id)):
            geom = model.geom(int(index))
            mesh_id = int(geom.dataid[0]) if geom.type[0] == mujoco.mjtGeom.mjGEOM_MESH else -1
            mesh_name = model.mesh(mesh_id).name if mesh_id >= 0 else None
            geoms[f"{name}/{local_index}"] = {
                "name": geom.name, "body": name, "mesh": mesh_name,
                **{field: np.asarray(getattr(model, "geom_" + field)[index]).tolist() for field in
                   ("type", "pos", "quat", "size", "contype", "conaffinity", "group", "condim",
                    "friction", "solref", "solimp", "margin", "gap", "priority", "solmix")}}
            if mesh_name is not None:
                address = int(model.mesh_graphadr[mesh_id])
                meshes[mesh_name] = {"vertices": int(model.mesh_vertnum[mesh_id]),
                                     "hull_vertices": int(model.mesh_graph[address]) if address >= 0 else None}
    excluded = []
    for signature in model.exclude_signature:
        pair = [model.body(int(signature) >> 16).name, model.body(int(signature) & 65535).name]
        if all(name in bodies for name in pair):
            excluded.append(pair)
    return {"mujoco_version": mujoco.__version__, "joint_order": list(joints),
            "actuator_order": [model.actuator(i).name for i in sorted(mapping.values())],
            "joints": joints, "bodies": bodies, "geoms": geoms, "meshes": meshes,
            "excluded_body_pairs": excluded}


def preserve_inertials(source: ET.Element, destination: ET.Element) -> None:
    """Keep explicit body inertials across MjSpec's rounded XML serialization.

    Both trees must use the same body names and inertial coordinate conventions.
    Bodies whose inertia is inferred from geometry are left to the compiler.
    """
    bodies = {body.get("name"): body for body in destination.findall(".//body")}
    for body in source.findall(".//body"):
        inertial = body.find("inertial")
        if inertial is None:
            continue
        target = bodies[body.get("name")]
        current = target.find("inertial")
        if current is not None:
            target.remove(current)
        target.insert(0, deepcopy(inertial))


# A mesh geom's compiled frame combines its authored frame, which MJCF serialization rounds, with the mesh's
# own inertial frame. For a mesh whose vertices lie far from its file origin (vendor arm and torso meshes: over 1 m) that
# rounding moves the compiled frame by a few micrometres between the package and the assembled task.
MESH_FRAME = re.compile(r"\.geoms\.[^.]+\.(pos|quat)\[")


def verify_parameters(actual, expected, path="robot") -> None:
    """Allow MJCF serializer precision, but reject changed compiled semantics."""
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or actual.keys() != expected.keys():
            raise ValueError(f"Compiled fields changed: {path}")
        for key in expected:
            verify_parameters(actual[key], expected[key], f"{path}.{key}")
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            raise ValueError(f"Compiled shape changed: {path}")
        for index, value in enumerate(expected):
            verify_parameters(actual[index], value, f"{path}[{index}]")
    elif isinstance(expected, float):
        if not np.isclose(actual, expected, rtol=2e-5, atol=1e-5 if MESH_FRAME.search(path) else 1e-9):
            raise ValueError(f"Compiled parameter changed: {path}: {expected} -> {actual}")
    elif actual != expected:
        raise ValueError(f"Compiled parameter changed: {path}: {expected} -> {actual}")


def select_hands(root: ET.Element, robot: dict, hands: list[str]) -> None:
    """Remove the other hands from a bimanual MJCF: their bodies, actuators, contact rules and meshes."""
    dropped = {joint for side, hand in robot["hands"].items() if side not in hands
               for key in ("arm", "fingers") for joint in hand[key]["joints"]}
    if not dropped:
        return
    removed = set()
    parents = {child: parent for parent in root.iter() for child in parent}
    for body in list(root.find("worldbody").iter("body")):
        joints = {joint.get("name") for joint in body.iter("joint")}
        # The topmost body whose joints all belong to dropped hands is one whole hand.
        if joints and joints <= dropped and body.get("name") not in removed:
            removed.update(child.get("name") for child in body.iter("body"))
            parents[body].remove(body)
    for group, attributes in (("actuator", ("joint",)), ("contact", ("body1", "body2"))):
        section = root.find(group)
        for node in list(section if section is not None else ()):
            if any(node.get(key) in dropped | removed for key in attributes):
                section.remove(node)
    used = {geom.get("mesh") for geom in root.find("worldbody").iter("geom")}
    for mesh in list(root.findall("asset/mesh")):
        if mesh.get("name") not in used:
            root.find("asset").remove(mesh)


def _effective_xml(source: Path, destination: Path, robot: dict, hands: list[str], asset_root: Path, identity: dict):
    """Write the selected hands with the configured physics; returns the compiled model."""
    import mujoco

    tree = ET.parse(source)
    root = tree.getroot()
    select_hands(root, robot, hands)
    selected = source.with_name("selected.xml")  # Next to the source, so its relative mesh paths still resolve.
    tree.write(selected, encoding="unicode")
    model = mujoco.MjModel.from_xml_path(str(selected))
    selected.unlink()
    semantics = model_semantics(model, robot, hands, identity)
    mapping = actuator_map(model, actuated_joints(semantics), joint_controls(semantics))
    joints = {j.get("name"): j for j in root.findall(".//worldbody//joint")}
    actuators = {a.get("joint"): a for a in root.find("actuator")}
    physics = robot["physics"]
    # A pose joint's body carries the servo's mass and inertia.
    bodies = {joint.get("name"): body for body in root.iter("body") for joint in body.findall("joint")}
    for name in semantics.get("pose_servos", {}):
        inertial = bodies[name].find("inertial")
        inertial.set("mass", repr(float(physics["pose_servo"]["translation"]["mass"])))
        inertial.set("diaginertia", " ".join([repr(float(physics["pose_servo"]["rotation"]["inertia"]))] * 3))
    for group in physics["position_actuator_overrides"].values():
        if group["enabled"]:
            for name in (joint for joint in group["joints"] if joint in semantics["joint_names"]):
                actuator = actuators[name]
                actuator.attrib.pop("kv", None)
                actuator.set("kp", str(group["kp"]))
                actuator.set("dampratio", str(group["dampratio"]))
                if group["armature"] is not None:  # dampratio is converted with the new reflected inertia.
                    joints[name].set("armature", str(group["armature"]))
    hand = {key: value for key, value in physics["finger_joints"].items() if value is not None}
    for name in (joint for side in semantics["hands"].values() for joint in side["fingers"]["joints"]):
        if not hand:
            continue
        joint, actuator = joints[name], actuators[name]
        for field, attribute in (("friction", "frictionloss"), ("damping", "damping"),
                                 ("armature", "armature"), ("actgravcomp", "actuatorgravcomp")):
            if field in hand:
                joint.set(attribute, str(hand[field]).lower())
        actuator.set("kp", str(hand.get("kp", model.actuator_gainprm[mapping[name], 0])))
        actuator.attrib.pop("dampratio", None)
        actuator.attrib.pop("kv", None)
        if "dampratio" in hand:
            actuator.set("dampratio", str(hand["dampratio"]))
        else:
            actuator.set("kv", str(hand.get("kv", -model.actuator_biasprm[mapping[name], 2])))
        if "max_torque_nm" in hand:
            limits = f"{-hand['max_torque_nm']} {hand['max_torque_nm']}"
            actuator.set("forcerange", limits)
            actuator.set("forcelimited", "true")
            joint.set("actuatorfrcrange", limits)
            joint.set("actuatorfrclimited", "true")
    for actuator in actuators.values():
        actuator.set("ctrllimited", str(physics["actuator_ctrl_limited"]).lower())
    # Colliding geoms carry the robot's own friction explicitly. MuJoCo numbers geoms body by body, bodies
    # depth first in document order, so a body's geoms come before its children's even where the XML lists
    # them after a child body (as vendor models may). The compiled collision masks (including class
    # defaults) then select the XML elements.
    world = root.find("worldbody")
    geoms = [geom for body in (world, *world.iter("body")) for geom in body.findall("geom")]
    if len(geoms) != model.ngeom or any(
            geom.get("name") and geom.get("name") != model.geom(index).name for index, geom in enumerate(geoms)):
        raise ValueError("Robot MJCF geoms do not match the compiled model")
    for index, geom in enumerate(geoms):
        if model.geom_contype[index] or model.geom_conaffinity[index]:
            geom.set("friction", " ".join(repr(float(v)) for v in physics["contact_friction"]))
    # Simplification covers every colliding mesh of the robot (hands, arms and torso): each convex piece of a
    # source decomposition gets its own hull limit. Visual-only meshes keep the source hull.
    collision_meshes = {model.mesh(int(model.geom_dataid[i])).name for i in range(model.ngeom)
                        if model.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH
                        and (model.geom_contype[i] or model.geom_conaffinity[i])}
    mesh_settings = physics["collision_mesh_simplification"]
    compiler = root.find("compiler")
    meshdir = compiler.get("meshdir", "")
    for mesh in root.findall("asset/mesh"):
        relative = (source.parent / meshdir / mesh.get("file")).resolve().relative_to(asset_root.resolve())
        mesh.set("file", f"assets/{relative.as_posix()}")
        if mesh_settings["enabled"] and mesh.get("name") in collision_meshes:
            mesh.set("maxhullvert", str(mesh_settings["maxhullvert"]))
    if meshdir:
        compiler.set("meshdir", "")
    tree.write(destination, encoding="unicode")
    return mujoco.MjModel.from_xml_path(str(destination))


def _keep_referenced_assets(output: Path, model: str, entry: dict, hands: list[str], whole: bool) -> tuple[str, dict]:
    """Drop the MJCF source, other hands' URDFs and unreferenced meshes; return the package URDFs.

    A package of the `whole` robot keeps the robot URDF; a single-hand package of a virtual wrist uses
    that hand's URDF. A robot without single-hand URDFs (hand_urdfs: {}) is only packaged whole.
    """
    assets = output / "assets"
    hand_urdfs = {side: f"assets/{model}/{entry['hand_urdfs'][side]}" for side in hands if side in entry["hand_urdfs"]}
    urdf = f"assets/{model}/{entry['urdf']}" if whole else hand_urdfs[hands[0]]
    keep = {(output / name).resolve() for name in (urdf, *hand_urdfs.values())}
    for name in list(keep) + [output / "robot.xml"]:
        for node in ET.parse(name).getroot().iter("mesh"):
            reference = node.get("file") or node.get("filename")
            if reference:
                base = output if Path(name).name == "robot.xml" else Path(name).parent
                keep.add((base / reference.removeprefix("package://")).resolve())
    for path in sorted(assets.rglob("*")):
        described = path.suffix in (".xml", ".urdf") or path.relative_to(assets).parts[1:2] == ("meshes",)
        if path.is_file() and described and path.resolve() not in keep:
            path.unlink()
    for path in sorted(assets.rglob("*"), reverse=True):
        if path.is_dir() and not any(path.iterdir()):
            path.rmdir()
    return urdf, hand_urdfs


def prepare_robot(config: dict) -> Path:
    """Create or reuse the package of one robot: the requested hands, or every hand (hand_selection: all)."""
    if set(config) != {"suite_version", "robot", "hands", "output_root"}:
        raise ValueError("prepare-robot accepts suite_version, robot, hands and output_root")
    robot = config["robot"]
    validate_robot(robot, config["suite_version"])
    hands = selected_hands(robot, config["hands"])
    source, manifest = robot_source(config["suite_version"], robot["name"])
    identity = {"arm": manifest["arm"], "hand": manifest["hand"]}
    output_root = Path(config["output_root"]).resolve()
    if output_root.is_relative_to(suites_directory().resolve()):
        raise ValueError("Robot output must be outside the suite versions")
    # The recipe is the identity of the package (h2r_io.robot): the configuration and the model files, which
    # the manifest pins. The suite version only locates the files, so the same robot in two versions is the
    # same package.
    recipe = content_hash({"format": h2r_io.robot.FORMAT, "revision": REVISION, "robot": robot, "hands": hands,
                           "source_manifest_sha256": sha256(source / "manifest.yaml")})
    # How it is built decides when a cached package is stale. The directory name is this key, so an existing
    # package is found by path alone.
    key = content_hash({"recipe": recipe, "implementation": sha256(Path(__file__)), "mujoco": version("mujoco")})
    output = output_root / f"{robot['name']}-{'-'.join(hands)}" / key[:12]
    if output.exists():
        h2r_io.load_robot(output)
        return output
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".prepare-", dir=output.parent) as temporary:
        staging = Path(temporary) / "ready"
        # Package layout: assets/<arm>_<hand>/ holds the model files, assets/<hand>/ the shared files it uses.
        shutil.copytree(source, staging / "assets" / source.name)
        for relative in manifest["shared_files_sha256"]:
            target = staging / "assets" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(suites_directory() / "_meshes" / relative, target)
        for name in [manifest["mjcf"], manifest["urdf"], *manifest["hand_urdfs"].values()]:
            path = staging / "assets" / source.name / name
            path.write_text(path.read_text().replace(MESH_REFERENCE, '"../'))
        model = _effective_xml(staging / "assets" / source.name / manifest["mjcf"], staging / "robot.xml", robot, hands,
                               asset_root=staging / "assets", identity=identity)
        semantics = model_semantics(model, robot, hands, identity)
        # Checked here, not stored: tasks bind the regions in their metric specifications.
        finger_regions(model, semantics["hand"], semantics["hands"])
        urdf, hand_urdfs = _keep_referenced_assets(staging, source.name, manifest, hands,
                                                   whole=len(hands) == len(robot["hands"]))
        write_json(staging / "semantics.json", semantics)
        write_json(staging / "compiled.json", compiled_parameters(model, semantics))
        seal_robot(staging, robot["name"], hands, input_key=recipe, mjcf="robot.xml", urdf=urdf,
                   hand_urdfs=hand_urdfs)
        earlier = [path for path in sorted(output.parent.iterdir()) if (path / "robot.json").is_file()
                   and read_json(path / "robot.json").get("input_key") == recipe]
        equivalence.check_unchanged(staging, earlier, equivalence.robot_changes, "REVISION (robots/model.py)")
        staging.rename(output)
    return output


USAGE = ("Usage: h2r-bench prepare-robot suite_version=<version> [robot=<name>] [overrides]; "
         "add --cfg job [--resolve] to print the composed configuration instead of running")


def main(arguments: list[str]) -> None:
    import hydra

    @hydra.main(config_path=str(config_directory()), config_name="prepare_robot", version_base="1.3")
    def run(cfg):
        with stdout_to_stderr():  # Library output; stdout holds only the package directory.
            path = prepare_robot(OmegaConf.to_container(cfg, resolve=True))
        print(path)

    if {"-h", "--help"} & set(arguments):
        print(USAGE)
        return
    try:
        arguments = hydra_overrides(arguments)
    except ValueError as error:
        raise SystemExit(f"{error}\n{USAGE}") from None
    original = sys.argv
    try:
        sys.argv = [original[0], *arguments]
        run()
    finally:
        sys.argv = original
