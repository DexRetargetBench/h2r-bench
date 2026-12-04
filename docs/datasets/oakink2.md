# OakInk2

## Download

The data comes from the official release repository [kelvin34501/OakInk-v2](https://huggingface.co/datasets/kelvin34501/OakInk-v2) (license `CC BY-SA 4.0` per the dataset card), pinned at revision `21705616140d726607027e70d58b7837f442ffd8`. The [one-command download](download.md) fetches and extracts the needed files, about 34.4 GiB:

```bash
uv run --extra data h2r-bench download-data --kind raw --dataset oakink2
export H2R_OAKINK2_ROOT=$PWD/h2r-data/raw/oakink2
```

| File | Content |
| --- | --- |
| `anno_preview/*.pkl` | Hand MANO, body SMPL-X, object and part poses for 627 sequences |
| `object_repair.tar` | Repaired object meshes and descriptions |
| `object_affordance.tar` | Part hierarchy and part meshes |
| `program.tar` | Task targets, action clips and descriptions |

For a manual download, take the same files at the same revision (not the images under `data/`) and extract the three archives in place:

```text
$H2R_OAKINK2_ROOT/
  anno_preview/<sequence>.pkl
  object_repair/{obj_desc.json,align_ds/}
  object_affordance/
  program/{task_target.json,program_info/}
```

The annotations contain PyTorch pickles; load only trusted official data. MANO is set up as in [preprocessing](../preprocess.md). For the fields, see the [official Toolkit](https://github.com/oakink/OakInk2).

## Preprocess one sequence

```bash
h2r-bench preprocess-human-demo suite_version=v0.1 dataset=oakink2 \
  profile=scene_01__A003++seq__72bb97aefd7eff0c878f__2023-04-16-10-40-36__st00
```

To look at any sequence without a physical scene (not evaluable), use `profile=source seq_key=<scene>/<sequence>`.

## Conventions

- Source clock 120 Hz, resampled to the common 30 Hz. Both hands. Smoothing is on by default.
- The included profiles are named `<scene>++<sequence>__stXX`: `++` stands for `/`, and `XX` is the zero-based position of the subtask in the sequence's `program_info` JSON. The default window is the envelope of the annotated intervals of both hands.
- The scene keeps the subtask's objects plus the containers, supports and connected parts the interaction needs; supporting background objects are fixed and not scored. Which parts are scored is set per sequence (`scoring_parts`).
- OakInk2 has no table, joints or physical properties. Mass, center of mass and inertia per object are nominal values in `objects/`, and the table is estimated from the low static surfaces of the recording. Articulated objects use hinges (example: `objects/tongs_hinge.yaml`); slide joints, threads, liquids, deformation and snap fits are not simulated, so pouring or capping reproduces only the motion of the parts.
- An object without an original appearance can get a display material (`appearance` in the sequence YAML), used only by the [evaluation video](../evaluation/video.md).

## Adding a sequence

Add an object YAML under `objects/` for each new object and a sequence YAML under `sequences/` (window, object selection, `scoring_parts`, table, supports, `evidence`). Every source object must be kept, replaced by a proxy (`support.replacements`) or excluded (`physical.excluded_source_ids`). Values the data cannot determine are marked `benchmark_nominal` with an English `basis`. Then add the profile to `included` in `sequences.yaml`.

To check which source sequences are readable:

```bash
python -m h2r_bench.preprocess.oakink2.check --root "$H2R_OAKINK2_ROOT" \
  --output runs/checks/oakink2/inventory.json --workers 4
```
