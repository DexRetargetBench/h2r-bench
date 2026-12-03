"""Copy the committed repository into a clean directory for trial users.

Excludes the paths in release/exclude.txt, then scans every exported text file
for the patterns in release/forbidden.txt. Any hit fails the export so that
unpublished or machine-specific content is fixed at the source, not patched
in the copy.

    python release/export.py /path/to/new/export-dir
    python release/export.py --check   # scan the working tree (including new files) only
"""

import argparse
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent


def patterns(name):
    lines = (ROOT / "release" / name).read_text().splitlines()
    return [line.strip() for line in lines if line.strip() and not line.startswith("#")]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output", type=Path, nargs="?", help="New directory; must not exist")
    parser.add_argument("--check", action="store_true", help="Only scan the working tree; copy nothing")
    args = parser.parse_args()
    if args.check == (args.output is not None):
        parser.error("give an output directory or --check")
    listing = ["git", "ls-files", "-z"]
    if args.check:
        listing += ["--cached", "--others", "--exclude-standard"]
    else:
        output = args.output.resolve()
        if output.exists():
            sys.exit(f"Refusing to overwrite {output}")
        if output.is_relative_to(ROOT):
            sys.exit("Export outside the repository")
        status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True, check=True)
        if status.stdout.strip():
            sys.exit("Commit or stash changes first: the export copies committed files only")
    excluded = patterns("exclude.txt")
    forbidden = [re.compile(p, re.IGNORECASE) for p in patterns("forbidden.txt")]
    files = subprocess.run(listing, cwd=ROOT, capture_output=True, text=True, check=True).stdout.split("\0")
    files = [f for f in files if f and not any(f == e or f.startswith(e) for e in excluded)]
    hits = []
    for name in files:
        source = ROOT / name
        if not source.is_file():
            continue
        try:
            text = source.read_text()
        except (UnicodeDecodeError, IsADirectoryError):
            continue
        for number, line in enumerate(text.splitlines(), 1):
            for pattern in forbidden:
                if pattern.search(line):
                    hits.append(f"{name}:{number}: {pattern.pattern}: {line.strip()[:120]}")
    if hits:
        print("\n".join(hits))
        sys.exit(f"{len(hits)} forbidden matches; fix them in the repository and export again")
    if args.check:
        print(f"{len(files)} files would be exported; no forbidden matches")
        return
    for name in files:
        target = output / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, target)
    print(f"Exported {len(files)} files to {output}")


if __name__ == "__main__":
    main()
