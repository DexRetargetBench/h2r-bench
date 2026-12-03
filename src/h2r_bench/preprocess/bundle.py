"""Bench-side access to sealed preprocessing results; loading never imports a simulator or dataset."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Bundle:
    """A sealed preprocessing result as the bench reads it: a demo, or a source-only reference."""
    path: Path
    manifest: dict
    reference: dict
    scene: dict
    arrays: dict[str, np.ndarray]


def load_bundle(path: Path) -> Bundle:
    """Verify the file closure, then load. Demos go through h2r_io and its format contract."""
    import h2r_io
    from h2r_io.files import read_json, verify_files

    from .export import SOURCE_FORMAT, SOURCE_MANIFEST

    path = Path(path).expanduser().resolve()
    if (path / "demo.json").is_file():
        demo = h2r_io.load_demo(path)
        return Bundle(demo.path, read_json(path / "demo.json"), demo.reference, demo.scene, demo.arrays)
    manifest = read_json(path / SOURCE_MANIFEST)
    if manifest["format"] != SOURCE_FORMAT:
        raise ValueError("Unsupported preprocessing package")
    verify_files(path, manifest["files"])
    with np.load(path / "reference.npz", allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    return Bundle(path, manifest, read_json(path / "reference.json"), {}, arrays)


def static_array(name: str, values: np.ndarray) -> bool:
    return name.endswith("_faces") or (name.endswith("_mano_shape") and values.ndim == 1)


def frame_window(start: int, end: int | None, count: int) -> tuple[int, int]:
    end = count if end is None else end
    if (type(start) is not int or type(end) is not int
            or not 0 <= start < end <= count or end - start < 2):
        raise ValueError(f"Require at least two source frames in [start,end), within [0,{count})")
    return start, end
