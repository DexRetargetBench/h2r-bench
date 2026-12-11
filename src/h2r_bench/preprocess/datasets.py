"""Dataset adapters.

Each dataset package under preprocess/ provides the same small interface; everything after
reading the source is shared (pipeline.py). Adding a dataset means adding such a package, a
suites/<version>/preprocess/<name>/ directory in the versions that use it, and its name below.

    roots(config) -> (dataset root, MANO model directory)
    read_sequence(root, config, mano_dir) -> (source reference, source arrays) of the configured window,
        with MANO parameters already in the common convention (mano.py)
    mesh_paths(root, reference) -> {source object id: mesh file}
    load_mesh(path) -> trimesh mesh in metres
    export_visual(source, mesh, destination, *, scale, fallback=None)
    extra_inputs(root, mesh_paths) -> further source files as {name: {"path", "sha256"}}
    physical_profile(config, sources) -> bodies, roots, joints and scoring parts of the physical scene
"""

from importlib import import_module
from pathlib import Path

NAMES = ("arctic", "oakink2", "hot3d", "taco", "dexterhand", "hrdexdb", "dexcanvas", "hoi4d")
MANO_FILES = ("MANO_LEFT.pkl", "MANO_RIGHT.pkl")


def adapter(name):
    if name not in NAMES:
        raise ValueError(f"Unknown preprocessing dataset: {name}")
    return import_module(f"{__package__}.{name}")


def roots(config):
    """Dataset and MANO directories from the configuration or the H2R_*_ROOT environment, checked up front."""
    dataset = config["dataset"]
    variable = f"H2R_{dataset.upper()}_ROOT"
    root, mano = config["input"][f"{dataset}_root"], config["input"]["mano_root"]
    if not root or not mano:
        raise ValueError(f"Set {variable} and H2R_MANO_ROOT (or input.{dataset}_root and input.mano_root)")
    root, mano = Path(root).expanduser().resolve(), Path(mano).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"{variable} is not a directory: {root}")
    missing = [name for name in MANO_FILES if not (mano / name).is_file()]
    if missing:
        raise ValueError(f"H2R_MANO_ROOT must directly contain {' and '.join(MANO_FILES)}; "
                         f"{', '.join(missing)} not found in {mano}")
    return root, mano


def configured_profile(config, sources):
    """The physical scene authored in the sequence and object configuration."""
    from .scene import validate_structure

    dataset = config["dataset"]
    if config["input"]["physics_source"] != "benchmark_nominal":
        raise ValueError(f"{dataset} requires explicit benchmark_nominal physics")
    profile = config["physical"]
    if profile is None:
        raise ValueError("A physical bundle requires an explicit object profile")
    validate_structure(profile)
    for part in profile["bodies"].values():
        expected = part.get("source_mesh_sha256")
        if expected is not None and expected != sources[f"mesh_{part['source_id']}"]["sha256"]:
            raise ValueError("Physical properties refer to a different source mesh")
    return profile
