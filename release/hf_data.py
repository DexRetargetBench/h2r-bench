"""Assemble the bench's Hugging Face data repository for upload.

Copies preprocessed demo packages and the hand-motion corpus into a clean directory with a sha256
manifest. Run from the repository root in an environment where h2r_bench imports (after `uv sync`);
the upload itself is `hf upload <repo> <dir> --repo-type dataset`.

    uv run python release/hf_data.py --output ../h2r-bench-data \
        --demos-root runs/preprocess --hand-corpus /path/to/hand-corpus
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

CARD = """---
license: other
---

# H2R Bench data: preprocessed demonstrations and training corpus

Preprocessed, content-sealed packages of the [H2R Bench](https://github.com/dex-synth/h2r_bench)
(`h2r-demo-v1` demos and the hand-motion corpus), ready for method training without running the
preprocessing pipeline. Download with the bench CLI instead of cloning this repo:

```bash
uv run --extra data h2r-bench download-data            # every preprocessed demo
uv run --extra data h2r-bench download-data --kind hand-corpus
```

Raw recordings are NOT mirrored here: they stay with the official publishers and the CLI downloads
them at pinned revisions. Every file is verified against `manifest.json` (sha256) after download.

| Path | Content | License |
| --- | --- | --- |
| `demos/<dataset>/<profile>/<recipe>/` | Preprocessed demo packages (`h2r-demo-v1`) | Same as the source dataset, see table below |
| `hand-corpus/` | Robot-agnostic hand-motion corpus (`export-hand-motions`) | Same as the source dataset |

| Source dataset | License | Attribution |
| --- | --- | --- |
| TACO | CC BY 4.0 | Liu et al., CVPR 2024, https://github.com/leolyliu/TACO-Instructions |
| OakInk2 | CC BY-SA 4.0 | Yang et al., https://github.com/oakink/OakInk2 |
| DexterHand | Apache-2.0 | PKU MoCCA, https://github.com/PKU-MoCCA/dextercap |

The MANO hand model is NOT included; obtain it under its own license
(https://mano.is.tue.mpg.de/) and set `H2R_MANO_ROOT`.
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
    parser.add_argument("--output", type=Path, required=True, help="New directory; must not exist")
    parser.add_argument("--demos-root", type=Path, action="append", default=[], metavar="DIR",
                        help="Directory holding demos/<dataset>/<profile>/<recipe>/ (repeatable)")
    parser.add_argument("--hand-corpus", type=Path, metavar="DIR",
                        help="An export-hand-motions output directory")
    parser.add_argument("--repo", default=DATA_REPO, help=f"Data repo to upload into (default {DATA_REPO})")
    args = parser.parse_args()

    output = args.output.resolve()
    if output.exists():
        sys.exit(f"Refusing to overwrite {output}")
    packaged, skipped = [], []
    for root in args.demos_root:
        demos = Path(root) / "demos"
        if not demos.is_dir():
            sys.exit(f"{root} has no demos/ directory")
        for dataset in sorted(p.name for p in demos.iterdir() if p.is_dir()):
            if dataset not in RAW_SOURCES:
                skipped.append(dataset)
                continue
            share(demos / dataset, output / "demos" / dataset)
            packaged.append(f"demos/{dataset}")
    if args.hand_corpus:
        share(Path(args.hand_corpus), output / "hand-corpus")
        packaged.append("hand-corpus")
    if not packaged:
        sys.exit("Nothing to package: pass --demos-root and/or --hand-corpus")
    (output / "README.md").write_text(CARD)
    manifest = write_manifest(output)
    print(f"Packaged {len(packaged)} entries: {', '.join(packaged)}")
    if skipped:
        print(f"Skipped datasets without a download source: {', '.join(skipped)}")
    print(f"Manifest: {manifest} ({len(json.loads(manifest.read_text())['files'])} files)")
    print(f"Upload: hf upload {args.repo} {output} --repo-type dataset")
    print(f"Published at (UTC): {datetime.now(timezone.utc):%Y-%m-%d %H:%M}")


if __name__ == "__main__":
    main()
