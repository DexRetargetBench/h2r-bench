"""Small directory conventions for evaluation inputs, rollouts and reports."""

from datetime import datetime, timezone
import json
from pathlib import Path
import re

from h2r_io.files import write_json


DIRECTORIES = ("inputs/tasks", "inputs/metric-specs", "rollouts", "reports", "logs")


def utc_now():
    """Every timestamp and time-stamped directory name is UTC."""
    return datetime.now(timezone.utc)


def directory_name(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", value):
        raise ValueError("Directory names must start with a letter or digit and contain only letters, digits, '.', '_' or '-'")
    return value


def bench_source():
    """The bench code a run or report was made with: git commit and whether the working tree had changes.

    Both are None outside a git checkout (for example an installed wheel). Ignored files (runs/, local/)
    do not count as changes.
    """
    import subprocess

    root = Path(__file__).resolve().parents[3]

    def git(*args):
        result = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, check=False)
        return result.stdout if result.returncode == 0 else None

    commit = git("rev-parse", "HEAD") if (root / ".git").exists() else None
    status = git("status", "--porcelain") if commit else None
    return {"commit": commit.strip() if commit else None, "dirty": None if status is None else bool(status.strip())}


def unused_path(parent, name):
    path, number = parent / name, 1
    while path.exists() or path.is_symlink():
        number += 1
        path = parent / f"{name}-{number:02d}"
    return path


def create_batch(label="evaluation", root="runs/evaluation"):
    label = directory_name(label)
    now = utc_now()
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    name = f"{now:%Y%m%d-%H%M%S}-{label}"
    while True:
        batch = unused_path(root, name)
        try:
            batch.mkdir()
            break
        except FileExistsError:
            continue
    for directory in DIRECTORIES:
        (batch / directory).mkdir(parents=True)
    write_json(batch / "evaluation_set.json", {
        "format": "h2r-evaluation-set-v1", "created_at": now.isoformat(),
        "timezone": "UTC", "entries": [], "excluded": [],
    })
    return batch


def batch_path(path):
    path = Path(path).resolve()
    manifest = path / "evaluation_set.json"
    if not manifest.is_file() or json.loads(manifest.read_text()).get("format") != "h2r-evaluation-set-v1":
        raise ValueError(f"Expected an evaluation batch with evaluation_set.json: {path}")
    return path


def resolve_output(output, batch, directory, name=None):
    """Select a fresh output path; the producer creates it and refuses overwrites."""
    if output is not None:
        if batch is not None or name is not None:
            raise ValueError("Use output alone, or batch with an optional name")
        return Path(output).resolve()
    if batch is None:
        raise ValueError("Specify output or an existing batch")
    parent = batch_path(batch) / directory
    if name is not None:
        return parent / directory_name(name)
    return unused_path(parent, utc_now().strftime("%Y%m%d-%H%M%S"))
