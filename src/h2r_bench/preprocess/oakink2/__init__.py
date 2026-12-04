"""OakInk2 source adapters; no retargeting or method-specific control."""

from ..datasets import configured_profile as physical_profile, roots
from . import dataset
from .assets import export_visual, extra_inputs, load_mesh, mesh_path


def read_sequence(root, config, mano_dir):
    return dataset.read_sequence(root, config["seq_key"], config["start"], config["end"],
                                 validity=config["quality"]["validity"])


def mesh_paths(root, reference):
    return {uid: mesh_path(root, uid) for uid in reference["object_geometry"]["part_order"]}
