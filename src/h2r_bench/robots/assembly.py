"""Attach a robot package to a demo scene: the complete physical model of one task."""

from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
import warnings
import xml.etree.ElementTree as ET

from h2r_io.files import write_json

from .model import compiled_parameters, preserve_inertials, verify_parameters

EMPTY_PREFIX = "Attaching a spec with an empty prefix"


@contextmanager
def _unprefixed_attachment():
    """Silence MuJoCo's warning about attaching without a prefix, and only that warning.

    The robot keeps its own names in the task on purpose. MuJoCo prints the warning and appends it to
    MUJOCO_LOG.TXT when attaching, and repeats it as a Python warning on every compile and export of the spec.
    """
    import mujoco

    previous = mujoco.get_mju_user_warning()

    def warning(message):
        if not message.startswith(EMPTY_PREFIX):
            warnings.warn(f"MuJoCo: {message}", RuntimeWarning, stacklevel=2)

    mujoco.set_mju_user_warning(warning)
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=EMPTY_PREFIX)
            yield
    finally:
        mujoco.set_mju_user_warning(previous)


# Part of every task identity (h2r_io.task). Raise it when a code change makes assemble_scene join the same
# demo and robot into a different scene, so that the result gets a new task_id.
REVISION = 1


def assemble_scene(demo, robot, output: Path, demo_reference: str, robot_reference: str) -> None:
    """Write `output/scene.xml` and `output/compiled.json` for an h2r_io demo and robot.

    The demo and robot must already be reachable from `output` under the two relative references;
    every resource path in scene.xml starts with one of them. Base-scene contact settings other than
    friction override colliding robot geoms; the robot package's friction and all other robot
    parameters must survive attachment. The reference
    keyframe retains the object state and zero robot joints.
    """
    import mujoco
    from ..preprocess.scene import compiled_parameters as base_parameters

    semantics, expected_robot = robot.semantics, deepcopy(robot.compiled)
    parent = mujoco.MjSpec.from_file(str(demo.scene_xml))
    child = mujoco.MjSpec.from_file(str(robot.mjcf))
    # An unnamed attached root default cannot be reloaded from MuJoCo XML.
    child.default.name = "h2r_robot"
    mesh_content_types = {mesh.name: mesh.content_type for spec in (parent, child) for mesh in spec.meshes}
    for spec, directory in ((parent, demo.path), (child, robot.path)):
        # MjSpec attachment preserves the child mesh paths verbatim.
        for mesh in spec.meshes:
            mesh.file = str((directory / mesh.file).resolve())
    with _unprefixed_attachment():
        parent.attach(child, prefix="", frame=parent.worldbody.add_frame())
        verify_parameters(compiled_parameters(parent.compile(), semantics), expected_robot)

    contact = demo.settings["contact"]
    # Friction is a material property of the robot package; the other contact settings are the scene's.
    overrides = {key: contact[key] for key in ("condim", "solref", "solimp")}
    overrides.update(margin=contact["margin_m"], gap=contact["gap_m"])
    robot_bodies = set(semantics["body_names"])
    for geom in parent.geoms:
        if geom.parent.name in robot_bodies and (geom.contype or geom.conaffinity):
            for key, value in overrides.items():
                setattr(geom, key, value)
    for geom in expected_robot["geoms"].values():
        if geom["contype"] or geom["conaffinity"]:
            geom.update(overrides)

    with _unprefixed_attachment():
        parent.compile()
        xml = ET.fromstring(parent.to_xml())
    preserve_inertials(ET.parse(demo.scene_xml).getroot(), xml)
    preserve_inertials(ET.parse(robot.mjcf).getroot(), xml)
    # Keep the demo scene's clock and solver inputs at their authored precision.
    option = xml.find("option")
    if option is not None:
        xml.remove(option)
    xml.insert(1, ET.parse(demo.scene_xml).getroot().find("option"))
    xml.find("compiler").attrib.pop("meshdir", None)
    references = ((demo.path, demo_reference), (robot.path, robot_reference))
    for mesh in xml.findall("asset/mesh"):
        file = Path(mesh.get("file"))
        root, reference = next(pair for pair in references if file.is_relative_to(pair[0]))
        mesh.set("file", f"{reference}/{file.relative_to(root).as_posix()}")
        # MuJoCo may serialize an inferred MIME type depending on its asset
        # cache. Preserve authored metadata so identical tasks hash alike.
        content_type = mesh_content_types[mesh.get("name")]
        if content_type:
            mesh.set("content_type", content_type)
        else:
            mesh.attrib.pop("content_type", None)
        # MuJoCo's to_xml() omits this compiler input.
        limit = parent.mesh(mesh.get("name")).maxhullvert
        if limit >= 4:
            mesh.set("maxhullvert", str(limit))
    ET.ElementTree(xml).write(output / "scene.xml", encoding="unicode")
    # Reopen the actual exported file: successful attachment alone is insufficient.
    model = mujoco.MjModel.from_xml_path(str(output / "scene.xml"))
    compiled_robot = compiled_parameters(model, semantics)
    verify_parameters(compiled_robot, expected_robot)
    # Audit the complete compiled inventory, including static mesh bodies.
    compiled_base = base_parameters(model, demo.scene["compiled"]["structure"])
    compiled_base["geoms"] = {name: compiled_base["geoms"][name] for name in demo.scene["compiled"]["geoms"]}
    verify_parameters(compiled_base, demo.scene["compiled"], "base_scene")
    write_json(output / "compiled.json", {
        "demo_id": demo.demo_id, "robot_id": robot.robot_id,
        "robot": compiled_robot, "base_scene": compiled_base, "robot_contact_overrides": overrides,
        "scope": "Asset assembly only; no method adaptation or evaluation."})
