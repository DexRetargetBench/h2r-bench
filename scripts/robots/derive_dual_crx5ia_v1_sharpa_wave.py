"""Derive the dual CRX-5iA + Sharpa Wave robot as physically installed from dual_crx5ia_v2_sharpa_wave.

Usage: python scripts/robots/derive_dual_crx5ia_v1_sharpa_wave.py <suite version>

Reads `suites/<version>/robot/dual_crx5ia_v2_sharpa_wave/` and writes
`suites/<version>/robot/dual_crx5ia_v1_sharpa_wave/`. Links, joints, inertias, hands and meshes stay the
same; the installation changes:

- Arm bases: the calibration of the physical arms in dual_crx_control (`urdf/dual_crx.urdf.xacro`, right arm
  relative to the left, after the right arm was relocated on 2026-11-20). The left base keeps the world axes;
  the origin lies halfway between the two bases, and the left base stands at the version's table top height.
- Hand mounts on `fanuc_flange`: left turned 180 degrees about the flange axis, right not turned, as in
  `configs/sharpa_mounts.yaml` of MSC-UCB/retargeting_crx_sharpa (commit 6a2bbe6). The source turns the right
  hand instead. With these mounts the right hand's centre of mass in the flange frame, (0.078, 0.848, 8.944)
  cm, equals the payload set on the right controller (dual_crx_control `config/payload.yaml`).

One fix to the left hand: the inertial of `left_pinky_MC` (0.125 kg) is the right hand's, copied without the
mirror of the left link frame, which puts its centre of mass 67 mm out along the fingers, beyond its own mesh.
It is replaced by the mirror image of `right_pinky_MC` (same mass, centre of mass and inertia mirrored across
the hand's sagittal plane), so both hands have the same mass distribution up to that mirror.

One change to the arm joints' torque limits, in the MJCF: the source clamps each arm position servo's own
output to the FANUC effort limit, while gravity compensation is a passive force outside that limit. Here the
limit moves to the joint (`actuatorfrcrange`) and gravity compensation counts as actuator force
(`actuatorgravcomp`), so the limit bounds the torque the motor delivers, servo plus gravity, as on the arm.
The values are the same. Nothing changes until a servo saturates.
"""

from hashlib import sha256
import math
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
import yaml

SOURCE = "dual_crx5ia_v2_sharpa_wave"
ROBOT = "dual_crx5ia_v1_sharpa_wave"
REPOSITORY = Path(__file__).resolve().parents[2]
# Right arm base in the left arm base frame: xyz [m], URDF rpy [rad].
RIGHT_XYZ = (0.03340744, -0.99546257, 0.01093060)
RIGHT_RPY = (0.01335405, -0.02065696, -1.54875984)
# Hand mount on fanuc_flange per side, URDF rpy [rad].
MOUNT_RPY = {"left": (0.0, 0.0, math.pi), "right": (0.0, 0.0, 0.0)}


ARM_JOINTS = tuple(f"{side}_J{i}" for side in ("left", "right") for i in range(1, 7))

# Links from the hand flange to the pinky metacarpal, and the mirror between the two hand flange frames.
PINKY_CHAIN = ("hand_flange", "hand_wrist", "hand_C_MC", "pinky_MC")
MIRROR = np.diag([1.0, -1.0, 1.0])


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def quaternion(roll: float, pitch: float, yaw: float) -> tuple[float, float, float, float]:
    """MuJoCo quaternion (w, x, y, z) of a URDF rpy rotation, Rz(yaw) Ry(pitch) Rx(roll)."""
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return (cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy)


def text(values) -> str:
    return " ".join(repr(float(v)) for v in values)


def rotation(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = (math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch),
                              math.cos(yaw), math.sin(yaw))
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def link_frame(joints: dict, side: str) -> tuple[np.ndarray, np.ndarray]:
    """(R, p) of the side's pinky_MC link in its hand_flange frame at zero joints, from the URDF joints."""
    child = {joint.find("parent").get("link"): joint for joint in joints.values()}
    R, p = np.eye(3), np.zeros(3)
    for parent in PINKY_CHAIN[:-1]:
        joint = child[f"{side}_{parent}"]
        if joint.find("child").get("link") not in (f"{side}_{name}" for name in PINKY_CHAIN):
            raise ValueError(f"Unexpected link after {side}_{parent}")
        origin = joint.find("origin")
        p = p + R @ np.array([float(v) for v in origin.get("xyz").split()])
        R = R @ rotation(*(float(v) for v in origin.get("rpy", "0 0 0").split()))
    return R, p


def mirrored_pinky(urdf: ET.Element) -> tuple[np.ndarray, np.ndarray]:
    """Centre of mass and inertia tensor of left_pinky_MC, in its link frame, mirrored from right_pinky_MC."""
    joints = {joint.get("name"): joint for joint in urdf.findall("joint")}
    links = {link.get("name"): link for link in urdf.findall("link")}
    inertial = links["right_pinky_MC"].find("inertial")
    origin = inertial.find("origin")
    if any(float(v) for v in origin.get("rpy", "0 0 0").split()):
        raise ValueError("Expected the right pinky inertia in the link axes")
    c = np.array([float(v) for v in origin.get("xyz").split()])
    i = {k: float(v) for k, v in inertial.find("inertia").attrib.items()}
    inertia = np.array([[i["ixx"], i["ixy"], i["ixz"]], [i["ixy"], i["iyy"], i["iyz"]], [i["ixz"], i["iyz"], i["izz"]]])
    right_R, right_p = link_frame(joints, "right")
    left_R, left_p = link_frame(joints, "left")
    centre = left_R.T @ (MIRROR @ (right_R @ c + right_p) - left_p)
    turn = left_R.T @ MIRROR @ right_R
    return centre, turn @ inertia @ turn.T


def fix_left_pinky(mjcf: ET.Element | None, urdf: ET.Element, centre: np.ndarray, inertia: np.ndarray) -> None:
    """Write the mirrored inertial of left_pinky_MC into the MJCF body (pos, fullinertia) or the URDF link."""
    if mjcf is not None:
        body = next(b for b in mjcf.iter("body") if b.get("name") == "left_pinky_MC")
        inertial = body.find("inertial")
        for name in ("quat", "diaginertia"):
            inertial.attrib.pop(name, None)
        inertial.set("pos", text(centre))
        full = (inertia[0, 0], inertia[1, 1], inertia[2, 2], inertia[0, 1], inertia[0, 2], inertia[1, 2])
        inertial.set("fullinertia", text(full))
        return
    link = next(link for link in urdf.findall("link") if link.get("name") == "left_pinky_MC")
    inertial = link.find("inertial")
    inertial.find("origin").set("xyz", text(centre))
    inertial.find("origin").set("rpy", "0 0 0")
    for key, (r, c) in {"ixx": (0, 0), "ixy": (0, 1), "ixz": (0, 2), "iyy": (1, 1), "iyz": (1, 2), "izz": (2, 2)}.items():
        inertial.find("inertia").set(key, repr(float(inertia[r, c])))


def limit_motor_torque(mjcf: ET.Element) -> None:
    """Move each arm servo's force range to its joint and count gravity compensation against it."""
    joints = {joint.get("name"): joint for joint in mjcf.iter("joint")}
    servos = {servo.get("joint"): servo for servo in mjcf.find("actuator").findall("position")}
    for name in ARM_JOINTS:
        joint, servo = joints[name], servos[name]
        if servo.attrib.pop("forcelimited", "true") != "true" or "actuatorfrcrange" in joint.attrib:
            raise ValueError(f"Expected {name} with a torque limit on its servo only")
        joint.set("actuatorfrcrange", servo.attrib.pop("forcerange"))
        joint.set("actuatorfrclimited", "true")
        joint.set("actuatorgravcomp", "true")


def placements(height: float) -> dict[str, tuple[tuple[float, ...], tuple[float, ...]]]:
    """{side: (xyz, rpy)} of the arm bases in task coordinates."""
    dx, dy = RIGHT_XYZ[0] / 2, RIGHT_XYZ[1] / 2
    return {"left": ((-dx, -dy, height), (0.0, 0.0, 0.0)),
            "right": ((RIGHT_XYZ[0] - dx, RIGHT_XYZ[1] - dy, height + RIGHT_XYZ[2]), RIGHT_RPY)}


def derive_mjcf(source: Path, urdf_source: Path, height: float) -> str:
    root = ET.parse(source).getroot()
    fix_left_pinky(root, None, *mirrored_pinky(ET.parse(urdf_source).getroot()))
    root.set("model", ROBOT)
    bodies = {body.get("name"): body for body in root.iter("body")}
    for side, (xyz, rpy) in placements(height).items():
        bodies[f"{side}_base_link"].set("pos", text(xyz))
        bodies[f"{side}_base_link"].set("quat", text(quaternion(*rpy)))
        bodies[f"{side}_hand_flange"].set("quat", text(quaternion(*MOUNT_RPY[side])))
    limit_motor_torque(root)
    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="unicode") + "\n"


def derive_urdf(source: Path, height: float) -> str:
    root = ET.parse(source).getroot()
    root.set("name", ROBOT)
    joints = {joint.get("name"): joint for joint in root.findall("joint")}
    for side, (xyz, rpy) in placements(height).items():
        origin = joints[f"{side}_base_joint"].find("origin")
        origin.set("xyz", text(xyz))
        origin.set("rpy", text(rpy))
        joints[f"{side}_sharpa_mount"].find("origin").set("rpy", text(MOUNT_RPY[side]))
    fix_left_pinky(None, root, *mirrored_pinky(root))
    ET.indent(root, space="  ")
    return '<?xml version="1.0"?>\n' + ET.tostring(root, encoding="unicode") + "\n"


def main(version: str) -> None:
    defaults = yaml.safe_load((REPOSITORY / "suites" / version / "preprocess" / "scene_defaults.yaml").read_text())
    height = float(defaults["scene"]["table"]["top_height_m"])
    source = REPOSITORY / "suites" / version / "robot" / SOURCE
    manifest = yaml.safe_load((source / "manifest.yaml").read_text())
    files = {f"{ROBOT}.xml": derive_mjcf(source / manifest["mjcf"], source / manifest["urdf"], height),
             f"{ROBOT}.urdf": derive_urdf(source / manifest["urdf"], height)}
    output = REPOSITORY / "suites" / version / "robot" / ROBOT
    output.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        (output / name).write_text(content)
    pins = {name: digest(output / name) for name in files}
    lines = [
        "arm: dual_crx5ia_v1",
        "hand: sharpa_wave",
        f"mjcf: {ROBOT}.xml",
        f"urdf: {ROBOT}.urdf",
        "hand_urdfs: {}  # both arms and hands are one robot, packaged whole",
        f"# Derived by scripts/robots/derive_{ROBOT}.py from {SOURCE}:",
        "# the same links, hands and meshes with the arm bases and hand mounts of the physical installation,",
        "# the left pinky metacarpal's inertial mirrored from the right hand, and the arm torque limits on the",
        "# joints (actuatorfrcrange, with gravity compensation counted against them) instead of the servos.",
        "files_sha256:",
        *(f"  {name}: {value}" for name, value in pins.items()),
        "# Files of the shared, add-only suites/_meshes/ that this model uses, by path relative to it:",
        "# meshes and their attribution, license and notice files. prepare-robot copies exactly these.",
        "shared_files_sha256:",
        *(f"  {name}: {value}" for name, value in manifest["shared_files_sha256"].items()),
    ]
    (output / "manifest.yaml").write_text("\n".join(lines) + "\n")
    print(output)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__.split("\n\n")[1])
    main(sys.argv[1])
