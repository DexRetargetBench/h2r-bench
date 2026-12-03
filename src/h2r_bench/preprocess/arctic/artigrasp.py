"""Read the two-part ArtiGrasp inertials without changing ARCTIC coordinates."""

from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from h2r_io.files import sha256
from ..physics import vector


def origin(element):
    node = element.find("origin")
    attrs = {} if node is None else node.attrib
    pos = vector(np.fromstring(attrs.get("xyz", "0 0 0"), sep=" "), 3, "URDF origin")
    rpy = vector(np.fromstring(attrs.get("rpy", "0 0 0"), sep=" "), 3, "URDF orientation")
    return pos, Rotation.from_euler("xyz", rpy).as_matrix()


def read_physics(path: Path) -> tuple[dict, dict, dict]:
    """Only the verified bottom/top hinge convention is accepted.

    Frame and inertia conversion follows the original prbench ArtiGrasp reader.
    Geometry remains the original ARCTIC meshes, not the URDF visual meshes.
    """
    root = ET.parse(path).getroot()
    links = {node.attrib["name"]: node for node in root.findall("link")}
    if root.tag != "robot" or set(links) != {"bottom", "top"} or len(root.findall("link")) != 2:
        raise ValueError("Expected the ArtiGrasp bottom/top object tree")
    joints = root.findall("joint")
    if len(joints) != 1:
        raise ValueError("Expected one ArtiGrasp articulation")
    joint = joints[0]
    pos, rotation = origin(joint)
    if (joint.get("type") != "revolute" or joint.find("parent").get("link") != "bottom"
            or joint.find("child").get("link") != "top"
            or not np.allclose(pos, 0, atol=1e-8)
            or not np.allclose(rotation, np.eye(3), atol=1e-8)):
        raise ValueError("ArtiGrasp link frames require an explicit mapping to ARCTIC")
    axis = vector(np.fromstring(joint.find("axis").get("xyz"), sep=" "), 3, "hinge axis")
    if np.allclose(axis, [0, 0, -1], atol=1e-8):
        sign = 1
    elif np.allclose(axis, [0, 0, 1], atol=1e-8):
        sign = -1
    else:
        raise ValueError("ArtiGrasp hinge axis differs from canonical ARCTIC -Z")
    limit = joint.find("limit")
    if limit is None or not {"lower", "upper"} <= limit.attrib.keys():
        raise ValueError("ArtiGrasp joint limits are required")
    lower, upper = float(limit.get("lower")), float(limit.get("upper"))
    dynamics = joint.find("dynamics")
    dynamics = {} if dynamics is None else dynamics.attrib
    joint_physics = {"name": "object_hinge", "source_name": joint.get("name"),
                     "axis": [0., 0., -1.], "origin_m": [0., 0., 0.],
                     "limits_rad": [lower, upper] if sign == 1 else [-upper, -lower],
                     "damping": float(dynamics.get("damping", 0)),
                     "friction": float(dynamics.get("friction", 0)),
                     "source_effort": float(limit.get("effort", 0)),
                     "source_velocity": float(limit.get("velocity", 0)),
                     "actuated": False, "effort_velocity_limits_enforced": False}
    parts = {}
    for name, link in links.items():
        inertial = link.find("inertial")
        if inertial is None:
            raise ValueError(f"ArtiGrasp is missing inertial properties for {name}")
        com, rotation = origin(inertial)
        mass, node = inertial.find("mass"), inertial.find("inertia")
        if mass is None or node is None:
            raise ValueError(f"Incomplete ArtiGrasp mass/inertia for {name}")
        a = {key: float(value) for key, value in node.attrib.items()}
        tensor = np.array([[a["ixx"], a["ixy"], a["ixz"]],
                           [a["ixy"], a["iyy"], a["iyz"]],
                           [a["ixz"], a["iyz"], a["izz"]]])
        parts[name] = {"mass_kg": float(mass.get("value")), "com_m": com.tolist(),
                       "inertia_kg_m2": (rotation @ tensor @ rotation.T).tolist()}
    provenance = {"source": "external_asset", "provider": "ArtiGrasp",
                  "file": str(path), "sha256": sha256(path),
                  "frame_mapping": "identity_link_frames_verified", "joint_sign": sign,
                  "inertia_frame": "about_COM_in_part_local_axes"}
    return parts, joint_physics, provenance


def physical_profile(config: dict, sources: dict) -> dict:
    """ARCTIC's bottom/top bodies and their hinge as a physical scene profile.

    Inertials come from the ArtiGrasp URDF, or from complete nominal values authored in the
    sequence configuration; the `hinge` configuration overrides the hinge parameters.
    """
    from ..physics import validate_inertia

    source = config["input"]["physics_source"]
    if source == "artigrasp":
        if config.get("physical") is not None:
            raise ValueError("physical requires input.physics_source=benchmark_nominal")
        root = config["input"]["artigrasp_root"]
        if not root:
            raise ValueError("Set input.artigrasp_root or H2R_ARTIGRASP_ROOT")
        name = config["sequence"].split("_")[0]
        urdf = Path(root).expanduser().resolve() / name / f"{name}.urdf"
        sources["artigrasp"] = {"path": str(urdf), "sha256": sha256(urdf)}
        parts, joint, basis = read_physics(urdf)
        basis.pop("file")
        bodies = {part: {"source_id": part, **parts[part], "provenance": "artigrasp",
                         "basis": "ArtiGrasp inertials in identity link frames; not ARCTIC measurements"}
                  for part in ("bottom", "top")}  # The root first, as in the reference columns.
    elif source == "benchmark_nominal":
        physical = config.get("physical")
        if not isinstance(physical, dict) or set(physical) != {"bodies"} or set(physical["bodies"]) != {"bottom", "top"}:
            raise ValueError("ARCTIC benchmark_nominal requires explicit physical.bodies for bottom and top")
        fields = {"mass_kg", "com_m", "inertia_kg_m2", "provenance", "basis"}
        for part, values in physical["bodies"].items():
            if (not isinstance(values, dict) or set(values) != fields or values["provenance"] != "benchmark_nominal"
                    or not isinstance(values["basis"], str) or not values["basis"].strip()):
                raise ValueError(f"Nominal {part} requires complete mass, COM, inertia, benchmark_nominal provenance and a basis")
            validate_inertia(values)
        bodies = {part: {"source_id": part, **physical["bodies"][part]} for part in ("bottom", "top")}
        joint = {"axis": [0., 0., -1.], "origin_m": [0., 0., 0.], "actuated": False}
        basis = {"source": "benchmark_nominal", "provider": "sequence_profile",
                 "inertia_frame": "about_COM_in_part_local_axes"}
    else:
        raise ValueError("ARCTIC physics_source must be artigrasp or benchmark_nominal")
    joint = {key: value for key, value in joint.items() if key != "name"}
    joint.update(type="hinge", parent="bottom", child="top", rest_pos_m=[0., 0., 0.], rest_quat_wxyz=[1., 0., 0., 0.])
    joint.update({key: value for key, value in config["hinge"].items() if value is not None})
    if any(joint.get(key) is None for key in ("limits_rad", "friction", "damping", "armature")):
        raise ValueError("The ARCTIC hinge requires limits, friction, damping and armature")
    return {"bodies": bodies, "roots": ["bottom"], "joints": {"hinge": joint}, "scoring_parts": ["bottom", "top"],
            "excluded_source_ids": [], "basis": basis,
            # The hinge angle is derived from the two part poses, which the dataset defines by this hinge.
            "validation": {"max_fk_position_m": 1e-6, "max_fk_rotation_deg": 1e-4, "max_table_penetration_m": 0.01}}
