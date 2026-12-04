"""DexterHand left-hand in-hand manipulation of rigid primitives."""

from ..datasets import configured_profile as physical_profile, roots
from .assets import export_visual, extra_inputs, load_mesh
from .dataset import read_sequence, session_path


def mesh_paths(root, reference):
    """Each primitive is defined by its session file's metadata."""
    return {uid: session_path(root, uid) for uid in reference["object_geometry"]["part_order"]}
