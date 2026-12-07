# HOT3D

## Download

The bench reads the hand-object ground truth of the complete HOT3D v4 recordings and the object assets, not images, MPS data or HOT3D-Clips. Total about 2.5 GiB compressed, 8.3 GiB extracted.

Accept the license on the [HOT3D website](https://www.projectaria.com/datasets/hot3D/), register with your email and save the three link lists `Hot3DAria_download_urls.json`, `Hot3DQuest_download_urls.json` and `Hot3DAssets_download_urls.json` (valid for 14 days; do not commit them). Then run the downloader of the [official HOT3D Toolkit](https://github.com/facebookresearch/hot3d), skipping the test participants, which have no public ground truth:

```bash
export H2R_HOT3D_ROOT=/path/to/hot3d HOT3D_TOOLKIT=/path/to/hot3d-toolkit
mkdir -p "$H2R_HOT3D_ROOT/download_links"   # put the three JSON files here
git clone https://github.com/facebookresearch/hot3d.git "$HOT3D_TOOLKIT"
cd "$HOT3D_TOOLKIT/hot3d/data_downloader"

uv run --no-project --python 3.12 --with requests==2.32.5 --with tqdm==4.67.1 python - <<'PY'
import json, os
from pathlib import Path
from dataset_downloader_base import DatasetDownloaderBase

root = Path(os.environ["H2R_HOT3D_ROOT"])
test = {"P0004", "P0005", "P0006", "P0008", "P0016", "P0020"}
for device, filename in [("assets", "Hot3DAssets_download_urls.json"),
                         ("aria", "Hot3DAria_download_urls.json"),
                         ("quest3", "Hot3DQuest_download_urls.json")]:
    cdn = root / "download_links" / filename
    sequences = [s for s in json.loads(cdn.read_text())["sequences"] if s.split("_")[0] not in test]
    groups = ["assets"] if device == "assets" else ["ground_truth", "hand_data"]
    output = root if device == "assets" else root / device
    DatasetDownloaderBase(cdn_file=str(cdn), data_types=groups, sequences=sequences,
                          overwrite=False).download_data(str(output))
    for sequence in sequences:
        status = json.loads((output / sequence / ".download_status.json").read_text())
        if not all(status.get(g) is True for g in groups):
            raise RuntimeError(f"Incomplete download: {output / sequence}")
        if device != "assets" and json.loads((output / sequence / "metadata.json").read_text()).get(
                "have_hand_object_pose_gt") is not True:
            raise RuntimeError(f"Missing hand/object ground truth (v4): {output / sequence}")
PY
```

The downloader verifies and extracts the archives; a rerun skips completed groups, and an interrupted archive is downloaded again.

```text
$H2R_HOT3D_ROOT/
  assets/instance.json
  assets/<object_uid>.glb
  aria/<sequence>/{metadata.json,dynamic_objects.csv,mano_hand_pose_trajectory.jsonl,...}
  quest3/<sequence>/...
```

MANO is set up as in [preprocessing](../preprocess.md).

## Preprocess one clip

```bash
h2r-bench preprocess-human-demo suite_version=v0.4 dataset=hot3d profile=P0001_9b6feab7_seg017
```

## Conventions

- The profiles are taken from the 25 source clips selected by FlashDexRetarget; the suite includes 10 of them, so results on them must not be called results on the original 25.
- Each clip YAML fixes its window and the hashes of its source files. Time comes from the source nanosecond timestamps, resampled to the common 30 Hz. Both hands.
- One target object per clip is dynamic and scored; a needed support keeps its original mesh and is fixed if static over the window.
- Mass, center of mass and inertia (`objects/`) and the tables are nominal, not HOT3D measurements. Clips start without padding, so contact may already exist at the first frame.

## Adding a clip

Add a sequence YAML under `sequences/` with the window, the table (`scene.table`, extra tables as `scene.supports`) and `evidence`, an object YAML under `objects/` for a new target, and the profile to `included` in `sequences.yaml`.
