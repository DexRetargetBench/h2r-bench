"""ARCTIC bimanual sequences with one two-part articulated object."""

from ..appearance import appearance_inputs, export_appearance
from ..datasets import roots as shared_roots
from .artigrasp import physical_profile
from .dataset import PARTS, read_sequence


def roots(config):
    """The documented dataset root, or the directory the official download extracts into."""
    root, mano = shared_roots(config)
    if not (root / "raw_seqs").is_dir():
        root = root / "unpack/arctic_data/data"
    if not (root / "raw_seqs").is_dir():
        raise ValueError(f"ARCTIC raw_seqs not found under H2R_ARCTIC_ROOT: {config['input']['arctic_root']}")
    return root, mano


def mesh_paths(root, reference):
    directory = root / "meta/object_vtemplates" / reference["object_geometry"]["articulated_object"]
    return {part: directory / f"{part}.obj" for part in PARTS}


def load_mesh(path):
    import trimesh

    mesh = trimesh.load_mesh(path, process=False, skip_materials=True)
    mesh.apply_scale(.001)  # ARCTIC meshes are in millimetres.
    return mesh


def export_visual(source, mesh, path, *, scale=1.0, fallback=None):
    mesh.export(path)
    export_appearance(source, path, .001 * scale, fallback=fallback)


def extra_inputs(root, source_paths):
    return appearance_inputs(source_paths)
