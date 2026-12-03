"""The content-addressed manifest shared by the download CLI and the publishing script."""

import hashlib
import json
from pathlib import Path

FORMAT = "h2r-bench-data-v1"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_manifest(root: Path) -> dict:
    """Hash every file under `root`, manifest excluded; paths are POSIX relative paths."""
    root = Path(root)
    files = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.parent == root and path.name == "manifest.json":
            continue
        files[path.relative_to(root).as_posix()] = {"sha256": sha256_file(path), "bytes": path.stat().st_size}
    return {"format": FORMAT, "files": files}


def write_manifest(root: Path) -> Path:
    destination = Path(root) / "manifest.json"
    destination.write_text(json.dumps(build_manifest(root), indent=1, sort_keys=True) + "\n")
    return destination


def verify_manifest(manifest_path: Path, root: Path | None = None) -> tuple[list[str], list[str]]:
    """Check downloaded files against the manifest.

    Returns (errors, skipped): a hash/size mismatch or an unreadable file is an error; a listed file
    that is absent from `root` is skipped (the download may have selected a subset). With
    `root=None`, the manifest directory is the root.
    """
    manifest_path = Path(manifest_path)
    root = Path(root) if root is not None else manifest_path.parent
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("format") != FORMAT:
        return [f"{manifest_path}: unknown format {manifest.get('format')!r}"], []
    errors, skipped = [], []
    for name, entry in sorted(manifest.get("files", {}).items()):
        path = root / name
        if not path.is_file():
            skipped.append(name)
            continue
        if path.stat().st_size != entry["bytes"]:
            errors.append(f"{name}: size {path.stat().st_size} != {entry['bytes']}")
            continue
        if sha256_file(path) != entry["sha256"]:
            errors.append(f"{name}: sha256 mismatch")
    return errors, skipped
