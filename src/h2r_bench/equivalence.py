"""Whether two builds of one recipe hold the same content.

A package id names its recipe, not the bytes of its files, so the code must not start to build something
else for a recipe it built before. Every builder therefore compares its result with the earlier builds of
the same recipe it finds beside it. Builds on other processors or library versions differ in the last
digits and in the order of equal elements, hence the tolerance and the choice of what is compared.
"""

import json
from pathlib import Path
import re

import numpy as np

TOLERANCE = 1e-6  # Relative and absolute; float32 positions in metres differ by 1e-7 between processors.
NUMBER = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def _close(a, b) -> bool:
    return bool(np.allclose(a, b, rtol=TOLERANCE, atol=TOLERANCE))


def same_text(a: str, b: str) -> bool:
    """Equal text once its numbers are compared within the tolerance."""
    x, y = NUMBER.findall(a), NUMBER.findall(b)
    return NUMBER.sub("#", a) == NUMBER.sub("#", b) and _close(np.array(x, float), np.array(y, float))


def same_json(a, b) -> bool:
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same_json(a[key], b[key]) for key in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same_json(x, y) for x, y in zip(a, b))
    if isinstance(a, float) or isinstance(b, float):
        return isinstance(a, (int, float)) and isinstance(b, (int, float)) and _close(a, b)
    return a == b


def same_arrays(a: Path, b: Path) -> bool:
    with np.load(a, allow_pickle=False) as x, np.load(b, allow_pickle=False) as y:
        return set(x.files) == set(y.files) and all(
            x[name].shape == y[name].shape
            and (_close(x[name], y[name]) if x[name].dtype.kind == "f" else np.array_equal(x[name], y[name]))
            for name in x.files)


def _vertices(path: Path) -> str:
    """The vertex positions of an OBJ; its faces may number vertices of equal position differently."""
    return "".join(line for line in path.read_text().splitlines(keepends=True) if line.startswith("v "))


def demo_changes(a: Path, b: Path) -> list[str]:
    """Files in which two demos differ: the reference, the scene and its meshes. Reports are not compared."""
    a, b = Path(a), Path(b)
    files = [json.loads((path / "demo.json").read_text())["files"] for path in (a, b)]
    if files[0].keys() != files[1].keys():
        return sorted(files[0].keys() ^ files[1].keys())
    changed = [] if same_arrays(a / "reference.npz", b / "reference.npz") else ["reference.npz"]
    if not same_text((a / "scene.xml").read_text(), (b / "scene.xml").read_text()):
        changed.append("scene.xml")
    for name in sorted(name for name in files[0] if name.endswith(".obj") and files[0][name] != files[1][name]):
        # Collision pieces are compared exactly; a visual mesh by its vertices.
        if "_visual" not in name or not same_text(_vertices(a / name), _vertices(b / name)):
            changed.append(name)
    return changed


def robot_changes(a: Path, b: Path) -> list[str]:
    """Files in which two robot packages differ; only the compiled values may differ in their last digits."""
    a, b = Path(a), Path(b)
    files = [json.loads((path / "robot.json").read_text())["files"] for path in (a, b)]
    if files[0].keys() != files[1].keys():
        return sorted(files[0].keys() ^ files[1].keys())
    changed = []
    for name in sorted(name for name in files[0] if files[0][name] != files[1][name]):
        if name == "compiled.json":
            same = same_json(json.loads((a / name).read_text()), json.loads((b / name).read_text()))
        else:
            same = name == "robot.xml" and same_text((a / name).read_text(), (b / name).read_text())
        if not same:
            changed.append(name)
    return changed


def check_unchanged(package: Path, earlier: list[Path], changes, revision: str) -> None:
    """Refuse a build whose content differs from an earlier build of the same recipe."""
    for other in earlier:
        changed = changes(package, other)
        if changed:
            raise ValueError(
                f"This recipe was built before as {other}, with different {', '.join(changed)}. If the code is "
                f"meant to build something else now, raise {revision} so that the result gets a new id; if the "
                f"earlier build is the wrong one, delete it")
