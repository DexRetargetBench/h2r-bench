"""A robot package: the hands of one task, or every hand of a robot packaged whole."""

from dataclasses import dataclass
from pathlib import Path

from .files import content_identity, file_hashes, read_json, read_manifest, recipe_identity, seal, verify_files

FORMAT = "h2r-robot-v3"
IDENTITIES = {FORMAT: recipe_identity, "h2r-robot-v2": content_identity("robot_id")}
MANIFEST = "robot.json"


@dataclass(frozen=True)
class Robot:
    path: Path
    robot_id: str
    name: str                 # robot name <arm>_<hand>, e.g. "vw_free_sharpa_wave"
    hands: tuple              # sides present in this package
    semantics: dict           # semantics.json: joint names, units, joint groups and per-hand frames
    compiled: dict            # compiled.json: compiled physical parameters by name
    mjcf: Path
    urdf: Path                # the whole package as one URDF
    hand_urdfs: dict          # side -> single-hand URDF


def load_robot(path):
    path = Path(path).resolve()
    manifest = read_manifest(path, MANIFEST, IDENTITIES)
    verify_files(path, manifest["files"])
    semantics = read_json(path / "semantics.json")
    if set(semantics["hands"]) != set(manifest["hands"]):
        raise ValueError("Robot hands differ from its semantics")
    return Robot(path, manifest["robot_id"], manifest["name"], tuple(manifest["hands"]), semantics,
                 read_json(path / "compiled.json"), path / manifest["mjcf"], path / manifest["urdf"],
                 {side: path / name for side, name in manifest["hand_urdfs"].items()})


def joint_roles(semantics):
    """The group, side and control of every robot joint, in `joint_names` order.

    Groups: `base` (the robot's connection to the world), `body` (joints of no single hand: torso,
    waist, legs), and each hand's `arm` (its own chain up to the wrist body) and `fingers`. `side` is
    the hand's side for `arm` and `fingers`, otherwise None. `control` is how a method commands the
    joint; `position` is a named joint position target.
    """
    roles = []
    for group, entry in semantics["joint_groups"].items():
        roles += [(name, {"group": group, "side": None, "control": entry["control"]}) for name in entry["joints"]]
    for side, hand in semantics["hands"].items():
        for group in ("arm", "fingers"):
            roles += [(name, {"group": group, "side": side, "control": hand[group]["control"]})
                      for name in hand[group]["joints"]]
    named = dict(roles)
    if len(named) != len(roles) or set(named) != set(semantics["joint_names"]):
        raise ValueError("Robot joint groups must hold every joint exactly once")
    return {name: named[name] for name in semantics["joint_names"]}


def command_delays(semantics):
    """Nominal command delay in seconds by joint, in joint_names order. Unspecified delays are zero."""
    delays = semantics.get("command_delay_s", {})
    return {name: delays.get(role["group"], 0.0) for name, role in joint_roles(semantics).items()}


POSE_UNIT = "pose_wxyz"  # A free joint commanded by its world pose (control: pose).
WIDTHS = {POSE_UNIT: (7, 6)}  # Columns in the q and v layouts; a scalar joint (m, rad) takes one of each.


def joint_layout(semantics):
    """The columns of every robot joint, in `joint_names` order, as {joint: (q slice, v slice)}.

    The q layout holds positions and targets (`robot_q`, `joint_targets`, `effective_target`), the v layout
    velocities and forces (`robot_dq`, `actuator_force`). A scalar joint (unit `m` or `rad`) takes one
    column of each. A pose joint (unit `pose_wxyz`) takes seven q columns, its world pose x, y, z, qw, qx,
    qy, qz, and six v columns, the world linear velocity of its body origin and the body-frame angular
    velocity: MuJoCo's qpos and qvel of a free joint.
    """
    layout, q, v = {}, 0, 0
    for name, unit in zip(semantics["joint_names"], semantics["joint_units"], strict=True):
        width_q, width_v = WIDTHS.get(unit, (1, 1))
        layout[name] = (slice(q, q + width_q), slice(v, v + width_v))
        q, v = q + width_q, v + width_v
    return layout


def seal_robot(path, name, hands, *, input_key, mjcf, urdf, hand_urdfs):
    """Write robot.json over the finished directory; `input_key` is the hash of the robot's recipe."""
    path = Path(path)
    return seal(path, MANIFEST, {"format": FORMAT, "input_key": input_key, "name": name, "hands": list(hands),
                                 "mjcf": mjcf, "urdf": urdf, "hand_urdfs": hand_urdfs,
                                 "files": file_hashes(path, exclude=(MANIFEST,))}, recipe_identity)
