"""Import the dual CRX-5iA + Sharpa Wave robot into a suite version.

Usage: python scripts/robots/import_dual_crx5ia_v2_sharpa_wave.py <robot_assets package dir> <suite version>

The source is the generated bundle (`assets/`) of the robot_assets package `dual_crx5ia_v2_sharpa_wave`. The
model files go to `suites/<version>/robot/dual_crx5ia_v2_sharpa_wave/`; the meshes they use go to the shared,
add-only `suites/_meshes/` (FANUC meshes under `fanuc_crx5ia/`, hand meshes under `sharpa_wave/`). An existing
mesh with other content is an error. Changes to the source models:

- The robot stands on the table: everything welded to the world moves up by the version's
  `scene.table.top_height_m`, so the source origin (the center of the table top) lies at that height.
- The right hand's MCP VL collision geoms use the right-side mesh, as in the bench's other Wave hands.
- The MJCF home keyframe and simulation options are dropped: methods choose the initial robot state, and the task
  scene sets the timestep and solver.
"""

from hashlib import sha256
from pathlib import Path
import shutil
import sys
import xml.etree.ElementTree as ET

import yaml

ROBOT = "dual_crx5ia_v2_sharpa_wave"
REPOSITORY = Path(__file__).resolve().parents[2]
MESHES = REPOSITORY / "suites" / "_meshes"
REFERENCE = "../../../_meshes/"  # From suites/<version>/robot/<robot>/ to the shared meshes.
FOLDERS = {"../meshes/crx5ia/": "fanuc_crx5ia/meshes/", "../meshes/sharpa_wave/": "sharpa_wave/meshes/"}
SHARED_RECORDS = ["fanuc_crx5ia/ATTRIBUTION.md", "fanuc_crx5ia/LICENSE.fanuc",
                  "sharpa_wave/ATTRIBUTION.md", "sharpa_wave/LICENSE.sharpa", "sharpa_wave/NOTICE.sharpa"]


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def shared(reference: str) -> str:
    """The shared-mesh path of a bundle mesh reference."""
    for prefix, folder in FOLDERS.items():
        if reference.startswith(prefix):
            return folder + reference.removeprefix(prefix)
    raise ValueError(f"Unexpected mesh reference: {reference}")


def lift(text: str) -> str:
    """Parse an `x y z` attribute and return it moved up by the table top height."""
    x, y, z = (float(v) for v in text.split())
    return f"{x!r} {y!r} {z + HEIGHT!r}"


def import_mjcf(source: Path, used: set[str]) -> str:
    root = ET.parse(source).getroot()
    world = root.find("worldbody")
    if world.findall("geom") or world.findall("site") or world.findall("frame"):
        raise ValueError("Only bodies are expected directly in the world")
    for body in world.findall("body"):
        body.set("pos", lift(body.get("pos", "0 0 0")))
    root.remove(root.find("keyframe"))
    root.remove(root.find("option"))
    assets = root.find("asset")
    left = next(mesh for mesh in assets.iter("mesh") if mesh.get("name") == "MCP_VL")
    if left.get("file") != "../meshes/sharpa_wave/left/MCP_VL.STL":
        raise ValueError("Expected the template's MCP_VL mesh on the left side")
    right = ET.Element("mesh", {"name": "right_MCP_VL", "file": "../meshes/sharpa_wave/right/MCP_VL.STL"})
    assets.insert(list(assets).index(left) + 1, right)
    for body in world.iter("body"):
        if body.get("name", "").startswith("right_"):
            for geom in body.findall("geom"):
                if geom.get("mesh") == "MCP_VL":
                    geom.set("mesh", "right_MCP_VL")
    for mesh in assets.iter("mesh"):
        used.add(shared(mesh.get("file")))
        mesh.set("file", REFERENCE + shared(mesh.get("file")))
    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="unicode") + "\n"


def import_urdf(source: Path, used: set[str]) -> str:
    root = ET.parse(source).getroot()
    for joint in root.findall("joint"):
        if joint.find("parent").get("link") == "world":
            origin = joint.find("origin")
            origin.set("xyz", lift(origin.get("xyz", "0 0 0")))
    for mesh in root.iter("mesh"):
        used.add(shared(mesh.get("filename")))
        mesh.set("filename", REFERENCE + shared(mesh.get("filename")))
    ET.indent(root, space="  ")
    return '<?xml version="1.0"?>\n' + ET.tostring(root, encoding="unicode") + "\n"


def copy_mesh(bundle: Path, relative: str) -> None:
    """Add one mesh to the shared folder, or check that the existing file has the same bytes."""
    folder, rest = relative.split("/meshes/", 1)
    source = bundle / "meshes" / {"fanuc_crx5ia": "crx5ia", "sharpa_wave": "sharpa_wave"}[folder] / rest
    target = MESHES / relative
    if target.is_file():
        if target.read_bytes() != source.read_bytes():
            raise ValueError(f"suites/_meshes/{relative} exists with other content; add the mesh under a new name")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)


def main(package: Path, version: str) -> None:
    global HEIGHT
    defaults = yaml.safe_load((REPOSITORY / "suites" / version / "preprocess" / "scene_defaults.yaml").read_text())
    HEIGHT = float(defaults["scene"]["table"]["top_height_m"])
    bundle = package / "assets"
    manifest = yaml.safe_load((bundle / "manifest.yaml").read_text())
    if manifest["robot"] != ROBOT:
        raise ValueError(f"Not the {ROBOT} bundle: {bundle}")
    (MESHES / "fanuc_crx5ia").mkdir(exist_ok=True)
    shutil.copyfile(package / "LICENSE.fanuc", MESHES / "fanuc_crx5ia" / "LICENSE.fanuc")
    used: set[str] = set()
    files = {f"{ROBOT}.xml": import_mjcf(bundle / manifest["entrypoints"]["mjcf"], used),
             f"{ROBOT}.urdf": import_urdf(bundle / manifest["entrypoints"]["urdf"], used)}
    for relative in sorted(used):
        copy_mesh(bundle, relative)
    output = REPOSITORY / "suites" / version / "robot" / ROBOT
    output.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (output / name).write_text(text)
    pins = {name: digest(output / name) for name in files}
    shared_pins = {relative: digest(MESHES / relative) for relative in sorted({*SHARED_RECORDS, *used})}
    lines = [
        "arm: dual_crx5ia_v2",
        "hand: sharpa_wave",
        f"mjcf: {ROBOT}.xml",
        f"urdf: {ROBOT}.urdf",
        "hand_urdfs: {}  # both arms and hands are one robot, packaged whole",
        "# Imported by scripts/robots/import_dual_crx5ia_v2_sharpa_wave.py from the robot_assets bundle of the same",
        "# name (sources and licenses in suites/_meshes/fanuc_crx5ia/ATTRIBUTION.md). The arm bases stand on the",
        f"# table top: the source moved up by {HEIGHT!r} m, the version's table top height.",
        "files_sha256:",
        *(f"  {name}: {value}" for name, value in pins.items()),
        "# Files of the shared, add-only suites/_meshes/ that this model uses, by path relative to it:",
        "# meshes and their attribution, license and notice files. prepare-robot copies exactly these.",
        "shared_files_sha256:",
        *(f"  {name}: {value}" for name, value in shared_pins.items()),
    ]
    (output / "manifest.yaml").write_text("\n".join(lines) + "\n")
    print(output)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__.split("\n\n")[1])
    main(Path(sys.argv[1]).resolve(), sys.argv[2])
