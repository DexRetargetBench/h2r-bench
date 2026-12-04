"""Assemble the bench's Hugging Face data repository for upload.

Copies the demo packages of a sealed suite (datasets with a public download source only) into a clean
directory with a sha256 manifest. Run from the repository root in an environment where h2r_bench
imports (after `uv sync`); the upload itself is `hf upload <repo> <dir> --repo-type dataset`.

    uv run python release/hf_data.py --suite runs/suites/<suite> --output ../h2r-bench-data
"""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "packages" / "h2r-io" / "src"))

from h2r_bench.data.download import DATA_REPO, RAW_SOURCES  # noqa: E402
from h2r_bench.data.manifest import write_manifest  # noqa: E402

import h2r_io  # noqa: E402

CARD = """---
license: other
---

# DexRetargetBench data: demo packages

Content-sealed demo packages (`h2r-demo-v1`) of [DexRetargetBench](https://github.com/DexRetargetBench/h2r-bench),
taken from the sealed suite `{suite}`. Download them with the bench CLI instead of cloning this repo:

```bash
uv run --extra data h2r-bench download-data --kind demos --dataset taco
```

Raw recordings are NOT mirrored here: they stay with the official publishers and the CLI downloads
them at pinned revisions. Every file is verified against `manifest.json` (sha256) after download.

| Path | Content | License |
| --- | --- | --- |
| `demos/<dataset>/<profile>/` | Demo packages (`h2r-demo-v1`) | Same as the source dataset, see table below |

| Source dataset | License | Attribution |
| --- | --- | --- |
| TACO | CC BY 4.0 (TACO-Instructions README) | Liu et al., CVPR 2024, https://github.com/leolyliu/TACO-Instructions |
| OakInk2 | CC BY-SA 4.0 | Yang et al., https://github.com/oakink/OakInk2 |
| DexterHand | Apache-2.0 | PKU MoCCA, https://github.com/PKU-MoCCA/dextercap |

The MANO hand model is NOT included; obtain it under its own license (https://mano.is.tue.mpg.de/).
"""


def share(source: Path, destination: Path) -> None:
    for path in sorted(source.rglob("*")):
        target = destination / path.relative_to(source)
        if path.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(path, target)
        except OSError:
            shutil.copy2(path, target)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--suite", type=Path, required=True, help="A sealed suite directory (prepare-suite output)")
    parser.add_argument("--output", type=Path, required=True, help="New directory; must not exist")
    parser.add_argument("--repo", default=DATA_REPO, help=f"Data repo to upload into (default {DATA_REPO})")
    args = parser.parse_args()

    output = args.output.resolve()
    if output.exists():
        sys.exit(f"Refusing to overwrite {output}")
    suite = h2r_io.load_suite(args.suite)
    packaged, skipped = [], set()
    for dataset, profile in dict.fromkeys((case.dataset, case.profile) for case in suite.cases):
        if dataset not in RAW_SOURCES:  # Registration-only datasets are not redistributed.
            skipped.add(dataset)
            continue
        demo = suite.path / "demos" / dataset / profile
        h2r_io.load_demo(demo)
        share(demo, output / "demos" / dataset / profile)
        packaged.append(f"{dataset}/{profile}")
    if not packaged:
        sys.exit(f"{suite.path} has no demo of a dataset with a public download source")
    (output / "README.md").write_text(CARD.format(suite=f"{suite.name} ({suite.suite_id})"))
    manifest = write_manifest(output)
    print(f"Packaged {len(packaged)} demos from {suite.path}")
    if skipped:
        print(f"Skipped datasets without a public download source: {', '.join(sorted(skipped))}")
    print(f"Manifest: {manifest} ({len(json.loads(manifest.read_text())['files'])} files)")
    print(f"Upload: hf upload {args.repo} {output} --repo-type dataset")
    print(f"Published at (UTC): {datetime.now(timezone.utc):%Y-%m-%d %H:%M}")


if __name__ == "__main__":
    main()
