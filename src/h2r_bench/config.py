"""Locate the tool configuration and the suite versions in a checkout or installed package.

`conf/` holds tool settings and the evaluation protocol. Everything that decides task content
belongs to one suite version, `suites/<version>/`; `suites/_meshes/` holds the meshes the
versions share (docs/suites.md).
"""

from pathlib import Path

from h2r_io.files import content_hash, sha256

RELEASE = "release.json"


def _source(name: str, installed: str) -> Path:
    package = Path(__file__).resolve().parent
    source = package.parents[1] / name
    return source if source.is_dir() else package / installed


def config_directory() -> Path:
    return _source("conf", "_conf")


def suites_directory() -> Path:
    return _source("suites", "_suites")


def suite_versions() -> list[str]:
    """Every suite version directory; names starting with `_` are shared resources, not versions."""
    root = suites_directory()
    return sorted(path.name for path in root.iterdir() if path.is_dir() and not path.name.startswith(("_", ".")))


def suite_version_directory(version) -> Path:
    """The directory of one suite version; commands name their version explicitly, there is no default."""
    versions = suite_versions()
    if not isinstance(version, str) or version not in versions:
        given = "No suite version given" if version is None else f"Unknown suite version {version!r}"
        raise ValueError(f"{given}; name one with suite_version=<version>. Available: {', '.join(versions)}")
    return suites_directory() / version


def hydra_overrides(arguments) -> list[str]:
    """Hydra overrides for an entry configuration in conf/ whose groups come from the named suite version.

    The command line must hold `suite_version=<version>`; that version's directory joins the search path.
    """
    named = [a.split("=", 1)[1] for a in arguments if a.split("=", 1)[0] == "suite_version"]
    directory = suite_version_directory(named[-1] if named else None)
    return [*arguments, f"hydra.searchpath=['file://{directory}']"]


def suite_version_sha256(version: str) -> str:
    """Content hash of a version directory: every file except release.json, by relative path.

    Shared meshes are covered through the robot manifests, which pin each one by SHA-256.
    """
    root = suite_version_directory(version)
    files = {path.relative_to(root).as_posix(): sha256(path) for path in sorted(root.rglob("*"))
             if path.is_file() and path.relative_to(root).as_posix() != RELEASE and "__pycache__" not in path.parts}
    return content_hash({"format": "h2r-suite-version-v1", "files": files})
