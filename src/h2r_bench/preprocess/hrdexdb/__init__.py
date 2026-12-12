"""HRDexDB human grasping sequences (right hand, 30 fps) and their v2 object meshes."""

from ..datasets import configured_profile as physical_profile, roots
from .assets import export_visual, extra_inputs, load_mesh, mesh_path
from .dataset import read_sequence


def mesh_paths(root, reference):
    return {uid: mesh_path(root, uid) for uid in reference["object_geometry"]["part_order"]}
