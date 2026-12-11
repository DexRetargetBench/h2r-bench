# Suite set3-v0.0

In development; not released. Directory: [`suites/set3-v0.0/`](../../suites/set3-v0.0/). How versions work is in
[suite versions](README.md).

## Content

The human clips of [Dexify](https://huggingface.co/datasets/sanbens/Dexify) (revision `ed0f452`), rebuilt from the
source datasets by the bench's pipeline. Dexify serves only as the list of clips: each clip's window is found in its
source recording by matching its hand joints, and the demo is built from the source data (MANO, object meshes,
clock). Dexify selected its clips by the success of its own XHAND policy, so the selection depends on a method.

Each task follows Dexify's form: one object, which alone is scored, and the hands of the clip. The table is the
clip's first Dexify support disk (a cylinder under the object's start); its other disks are cylinder supports.
Object masses are Dexify's simulation masses; robot `vw_free_sharpa_wave`, scene physics as in [v0.4](v0.4.md).
Each [segment list](../../suites/set3-v0.0/preprocess/) records every clip, its match and the reason for an
exclusion. Teleoperated clips and EgoHOR (no public source data) are not used. DexCanvas trajectories are rollouts of
a physics simulation that reproduces motion capture.

## Build

Set `H2R_TACO_ROOT`, `H2R_OAKINK2_ROOT`, `H2R_HOT3D_ROOT` and `H2R_MANO_ROOT` as described in
[required data](v0.1.md#required-data), and `H2R_HRDEXDB_ROOT`, `H2R_DEXCANVAS_ROOT` and `H2R_HOI4D_ROOT` as on the
[HRDexDB](../datasets/hrdexdb.md), [DexCanvas](../datasets/dexcanvas.md) and [HOI4D](../datasets/hoi4d.md) pages.

```bash
h2r-bench prepare-suite suite_version=set3-v0.0
```

To regenerate a segment list, download the Dexify release at the pinned revision (`H2R_DEXIFY_ROOT`) and run, per
dataset (`TACO`, `OakInk2`, `HOT3D`, `HRDexDB`, `DexCanvas`, `HOI4D`):

```bash
python -m h2r_bench.preprocess.dexify.segment_list --suite-version set3-v0.0 --dataset TACO
```
