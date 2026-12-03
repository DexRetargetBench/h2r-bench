"""Download raw dataset sources and preprocessed benchmark packages.

Raw recordings come from their official Hugging Face repos at pinned revisions — the bench does not
re-mirror them. Preprocessed demo packages and the hand-motion training corpus live in the bench's
own data repo (`DATA_REPO`).

    uv run --extra data h2r-bench download-data                       # every preprocessed demo
    uv run --extra data h2r-bench download-data --kind raw --dataset taco
    uv run --extra data h2r-bench download-data --kind hand-corpus
"""

import argparse
from dataclasses import dataclass
from pathlib import Path
import shutil
import sys
import tarfile
import zipfile

from .manifest import verify_manifest

DATA_REPO = "tatp/h2r-bench-data"
MANIFEST_NAME = "manifest.json"
BUILT_KINDS = ("demos", "hand-corpus")


@dataclass(frozen=True)
class RawSource:
    dataset: str
    repo: str
    revision: str
    patterns: tuple[str, ...]
    size: str
    license: str


RAW_SOURCES = {
    "taco": RawSource(
        "taco", "leolyliu/TACO", "fa8ed8b4cf5d46949b90ef852128811a2854066a",
        ("Hand_Poses.zip", "Object_Poses.zip", "Object_Models.zip",
         "Allocentric_Camera_Parameters.zip", "Egocentric_Camera_Parameters.zip"),
        "~14.6 GiB", "CC BY 4.0"),
    "oakink2": RawSource(
        "oakink2", "kelvin34501/OakInk-v2", "21705616140d726607027e70d58b7837f442ffd8",
        ("anno_preview/**", "object_repair.tar", "object_affordance.tar", "program.tar"),
        "~34.4 GiB", "CC BY-SA 4.0"),
    "dexterhand": RawSource(
        "dexterhand", "pku-mocca/DexterHand", "b396b1356f2c786054e41391291172cf5d1e960d",
        ("Cuboid_00-fps_20.npz", "Cuboid_00-fps_60.npz", "Cuboid_01-fps_20.npz", "Cuboid_01-fps_60.npz",
         "Cuboid_02-fps_20.npz", "Cuboid_02-fps_60.npz", "Cylinder_00-fps_20.npz", "Cylinder_00-fps_60.npz",
         "Plate_00-fps_20.npz", "Plate_00-fps_60.npz", "Prism_00-fps_20.npz", "Prism_00-fps_60.npz",
         "Ring_00-fps_20.npz", "Ring_00-fps_60.npz", "README.md"),
        "~182 MB", "Apache-2.0"),
}

ARCHIVE_SUFFIXES = (".zip", ".tar")


def resolve_datasets(names: list[str]) -> list[str]:
    if "all" in names:
        names = sorted(RAW_SOURCES)
    selected = []
    for name in names:
        if name not in RAW_SOURCES:
            raise SystemExit(f"unknown dataset {name!r}; choices: all, {', '.join(sorted(RAW_SOURCES))}")
        if name not in selected:
            selected.append(name)
    return selected


def _hub():
    try:
        import huggingface_hub
    except ImportError:
        raise SystemExit("download-data needs huggingface_hub: uv sync --extra data, or uv tool install huggingface_hub")
    return huggingface_hub


def _snapshot(repo: str, revision: str | None, patterns: tuple[str, ...], destination: Path):
    _hub().snapshot_download(repo, repo_type="dataset", revision=revision, allow_patterns=patterns,
                             local_dir=destination)
    leftovers = destination / ".cache"
    if leftovers.is_dir():
        shutil.rmtree(leftovers)


def _extract_archives(target: Path) -> None:
    for archive in sorted(target.iterdir()):
        if not archive.is_file() or not archive.name.endswith(ARCHIVE_SUFFIXES):
            continue
        if archive.name.endswith(".zip"):
            with zipfile.ZipFile(archive) as bundle:
                bundle.extractall(target)
        else:
            with tarfile.open(archive) as bundle:
                bundle.extractall(target, filter="data")
        archive.unlink()


def download_raw(dest: Path, datasets: list[str]) -> None:
    for name in datasets:
        source = RAW_SOURCES[name]
        target = dest / "raw" / name
        print(f"Downloading {name} raw data ({source.size}, {source.license}): {source.repo}@{source.revision[:12]}")
        _snapshot(source.repo, source.revision, source.patterns, target)
        archives = [path.name for path in target.iterdir()
                    if path.is_file() and path.name.endswith(ARCHIVE_SUFFIXES)]
        if archives:
            _extract_archives(target)
            print(f"  extracted and removed archives: {', '.join(archives)}")
        print(f"  done -> {target}")


def download_built(dest: Path, kinds: list[str], datasets: list[str], repo: str, revision: str | None) -> None:
    patterns = []
    for kind in kinds:
        patterns += [f"demos/{name}/**" for name in datasets] if kind == "demos" else [f"{kind}/**"]
    patterns += [MANIFEST_NAME, "README.md"]
    print(f"Downloading preprocessed data: {repo}" + (f"@{revision}" if revision else ""))
    _snapshot(repo, revision, tuple(patterns), dest)
    manifest = dest / MANIFEST_NAME
    if manifest.is_file():
        errors, skipped = verify_manifest(manifest, dest)
        for error in errors:
            print(f"verification failed: {error}", file=sys.stderr)
        if errors:
            raise SystemExit(f"{len(errors)} files do not match the manifest; delete them and retry")
        print(f"manifest verified ({len(skipped)} not-downloaded files skipped)")
    else:
        print(f"warning: {repo} has no {MANIFEST_NAME}; skipped integrity verification", file=sys.stderr)


def environment_hints(dest: Path, datasets: list[str], raw: bool) -> str:
    lines = ["\nBefore use:"]
    for name in datasets:
        if raw:
            lines.append(f"  export H2R_{name.upper()}_ROOT={dest}/raw/{name}")
    if raw:
        lines.append("  export H2R_MANO_ROOT=<mano model directory>   # register at https://mano.is.tue.mpg.de/")
    lines.append(f"  # preprocessed demos: {dest}/demos/<dataset>/<profile>/<recipe>/ (read with h2r_io.load_demo)")
    return "\n".join(lines)


def main(arguments: list[str]) -> None:
    parser = argparse.ArgumentParser(prog="h2r-bench download-data", description=__doc__.splitlines()[0])
    choices = ["all", *sorted(RAW_SOURCES)]
    parser.add_argument("--dataset", nargs="+", default=["all"], choices=choices, metavar="NAME",
                        help="datasets (default: all)")
    parser.add_argument("--kind", nargs="+", default=["demos"], choices=("raw", *BUILT_KINDS), metavar="KIND",
                        help="raw=official raw data; demos=preprocessed demo packages; "
                             "hand-corpus=hand motions for training (default: demos)")
    parser.add_argument("--dest", type=Path, default=Path("h2r-data"), help="download root (default: ./h2r-data)")
    parser.add_argument("--repo", default=DATA_REPO, help=f"data repo for preprocessed data (default {DATA_REPO})")
    parser.add_argument("--revision", help="commit or tag of the data repo (default: latest)")
    args = parser.parse_args(arguments)

    datasets = resolve_datasets(args.dataset)
    args.dest = args.dest.expanduser().resolve()
    args.dest.mkdir(parents=True, exist_ok=True)
    if "raw" in args.kind:
        download_raw(args.dest, datasets)
    built = [kind for kind in BUILT_KINDS if kind in args.kind]
    if built:
        download_built(args.dest, built, datasets, args.repo, args.revision)
    print(environment_hints(args.dest, datasets, raw="raw" in args.kind))


if __name__ == "__main__":
    main(sys.argv[1:])
