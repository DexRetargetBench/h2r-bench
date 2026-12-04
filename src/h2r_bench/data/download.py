"""Download raw dataset sources and hosted demo packages.

Raw recordings come from their official Hugging Face repos at pinned revisions — the bench does not
re-mirror them. Demo packages live in the bench's own data repo (`DATA_REPO`).

    uv run --extra data h2r-bench download-data --dataset taco               # raw data
    uv run --extra data h2r-bench download-data --kind demos --dataset taco  # hosted demo packages
"""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import shutil
import sys
import tarfile
import zipfile

from .manifest import verify_manifest

DATA_REPO = "tatp/h2r-bench-data"
MANIFEST_NAME = "manifest.json"
KINDS = ("raw", "demos")
# Written into a raw dataset directory once its archives are downloaded and extracted.
COMPLETE_NAME = ".h2r-download.json"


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
        ("Hand_Poses.zip", "Object_Poses.zip", "Object_Models.zip"),
        "~14.6 GiB", "CC BY 4.0 per the TACO-Instructions README"),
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
        raise SystemExit("download-data needs huggingface_hub; run it as "
                         "`uv run --extra data h2r-bench download-data ...`") from None
    return huggingface_hub


def _remove_cache(destination: Path) -> None:
    leftovers = destination / ".cache"
    if leftovers.is_dir():
        shutil.rmtree(leftovers)


def _snapshot(repo: str, revision: str | None, patterns: tuple[str, ...], destination: Path):
    _hub().snapshot_download(repo, repo_type="dataset", revision=revision, allow_patterns=patterns,
                             local_dir=destination)
    _remove_cache(destination)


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


def _completion(source: RawSource) -> dict:
    return {"repo": source.repo, "revision": source.revision, "patterns": list(source.patterns)}


def raw_complete(target: Path, source: RawSource) -> bool:
    marker = target / COMPLETE_NAME
    return marker.is_file() and json.loads(marker.read_text()) == _completion(source)


def download_raw(dest: Path, datasets: list[str]) -> None:
    for name in datasets:
        source = RAW_SOURCES[name]
        target = dest / "raw" / name
        if raw_complete(target, source):
            print(f"{name} raw data is already downloaded: {target}")
            continue
        print(f"Downloading {name} raw data ({source.size}, {source.license}): {source.repo}@{source.revision[:12]}")
        _snapshot(source.repo, source.revision, source.patterns, target)
        archives = [path.name for path in target.iterdir()
                    if path.is_file() and path.name.endswith(ARCHIVE_SUFFIXES)]
        if archives:
            _extract_archives(target)
            print(f"  extracted and removed archives: {', '.join(archives)}")
        (target / COMPLETE_NAME).write_text(json.dumps(_completion(source), indent=1) + "\n")
        print(f"  done -> {target}")


def available_demos(files, datasets: list[str], requested_all: bool) -> list[str]:
    """Datasets with demo packages in the manifest; an explicitly requested dataset without any is an error."""
    present = [name for name in datasets if any(path.startswith(f"demos/{name}/") for path in files)]
    missing = [name for name in datasets if name not in present]
    if not present or missing and not requested_all:
        raise SystemExit(f"the data repo has no demo packages for: {', '.join(missing)}")
    return present


def download_demos(dest: Path, datasets: list[str], requested_all: bool, repo: str, revision: str | None) -> None:
    print(f"Downloading demo packages: {repo}" + (f"@{revision}" if revision else ""))
    manifest = Path(_hub().hf_hub_download(repo, MANIFEST_NAME, repo_type="dataset", revision=revision,
                                           local_dir=dest))
    _remove_cache(dest)
    datasets = available_demos(json.loads(manifest.read_text()).get("files", {}), datasets, requested_all)
    _snapshot(repo, revision, (*(f"demos/{name}/**" for name in datasets), "README.md"), dest)
    errors, skipped = verify_manifest(manifest, dest)
    for error in errors:
        print(f"verification failed: {error}", file=sys.stderr)
    if errors:
        raise SystemExit(f"{len(errors)} files do not match the manifest; delete them and retry")
    print(f"manifest verified ({len(skipped)} not-downloaded files skipped)")


def environment_hints(dest: Path, datasets: list[str], kinds: list[str]) -> str:
    lines = ["\nBefore use:"]
    if "raw" in kinds:
        lines += [f"  export H2R_{name.upper()}_ROOT={dest}/raw/{name}" for name in datasets]
        lines.append("  export H2R_MANO_ROOT=<mano model directory>   # register at https://mano.is.tue.mpg.de/")
    if "demos" in kinds:
        lines.append(f"  # demo packages: {dest}/demos/<dataset>/<profile>/ (read with h2r_io.load_demo)")
    return "\n".join(lines)


def main(arguments: list[str]) -> None:
    parser = argparse.ArgumentParser(prog="h2r-bench download-data", description=__doc__.splitlines()[0])
    choices = ["all", *sorted(RAW_SOURCES)]
    parser.add_argument("--dataset", nargs="+", default=["all"], choices=choices, metavar="NAME",
                        help="datasets (default: all)")
    parser.add_argument("--kind", nargs="+", default=["raw"], choices=KINDS, metavar="KIND",
                        help="raw=official raw data; demos=hosted demo packages (default: raw)")
    parser.add_argument("--dest", type=Path, default=Path("h2r-data"), help="download root (default: ./h2r-data)")
    parser.add_argument("--repo", default=DATA_REPO, help=f"data repo of the demo packages (default {DATA_REPO})")
    parser.add_argument("--revision", help="commit or tag of the data repo (default: latest)")
    args = parser.parse_args(arguments)

    datasets = resolve_datasets(args.dataset)
    _hub()  # Fail on the missing dependency before printing or creating anything.
    args.dest = args.dest.expanduser().resolve()
    args.dest.mkdir(parents=True, exist_ok=True)
    if "raw" in args.kind:
        download_raw(args.dest, datasets)
    if "demos" in args.kind:
        download_demos(args.dest, datasets, "all" in args.dataset, args.repo, args.revision)
    print(environment_hints(args.dest, datasets, args.kind))


if __name__ == "__main__":
    main(sys.argv[1:])
