"""Copy the h2r_io loader into a method repository, and check such a copy against this checkout.

Method environments often drop packages missing from their lock files and hash only in-repository
sources, so methods vendor the loader instead of installing h2r-bench.
"""

from pathlib import Path
import shutil
import subprocess

import h2r_io
from h2r_io.files import file_hashes, read_json, write_json

SOURCE = "SOURCE.json"


def _sources():
    package = Path(h2r_io.__file__).parent
    return package, {name: digest for name, digest in file_hashes(package).items() if name.endswith(".py")}


def export_loader(destination):
    """Write <destination>/h2r_io with a record of where it came from."""
    package, files = _sources()
    target = Path(destination) / "h2r_io"
    target.mkdir(parents=True)
    for name in files:
        shutil.copyfile(package / name, target / name)
    commit = subprocess.run(["git", "-C", str(package), "rev-parse", "HEAD"], capture_output=True, text=True)
    write_json(target / SOURCE, {"package": "h2r_io", "version": h2r_io.__version__,
                                 "bench_commit": commit.stdout.strip() or None, "files": files})
    return target


def check_loader(directory):
    """Names of files in a vendored copy that differ from this checkout; empty when identical."""
    _, files = _sources()
    vendored = {name: digest for name, digest in file_hashes(directory, exclude=(SOURCE,)).items()
                if name.endswith(".py")}
    recorded = read_json(Path(directory) / SOURCE)["files"]
    return sorted(name for name in set(files) | set(vendored) | set(recorded)
                  if not files.get(name) == vendored.get(name) == recorded.get(name))
