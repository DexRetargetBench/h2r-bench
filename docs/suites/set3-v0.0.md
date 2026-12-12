# Suite set3-v0.0

Released: tag `suite/set3-v0.0`, `suite_id` `b20147039537566ec53b8337b0f8f2b2fd72c78d9c7b9fcd79a79b81af90382e`.
Directory: [`suites/set3-v0.0/`](../../suites/set3-v0.0/). How versions work is in [suite versions](README.md).

## Content

The human clips of [Dexify](https://huggingface.co/datasets/sanbens/Dexify) (revision `ed0f452`) from TACO,
OakInk2, HOT3D, HRDexDB and DexCanvas. Dexify decides only which clips: the bench finds each clip's window in its
source recording and builds the demo from the source data with the common pipeline.

- Selection: Dexify kept the clips that its own XHAND policy completed, so the selection depends on a method.
- Task: one object, the only one scored, and the clip's hands.
- Scene: the clip's first Dexify support disk is the table, its other disks are cylinder supports.
- Physics: Dexify's object masses; robot `vw_free_sharpa_wave`; scene physics as in [v0.4](v0.4.md).

Each dataset's segment list (`preprocess/<dataset>/segments/segments.jsonl`) records every clip with its match and,
for an excluded clip, the reason. Teleoperated clips, EgoHOR (no public source data) and HOI4D are not used;
`preprocess/dexify/source.json` lists them. DexCanvas trajectories are physics simulations that reproduce motion
capture. The lists and object files keep the licenses of their Dexify subsets
([NOTICE](../../suites/set3-v0.0/NOTICE.md)).

## Build

Set `H2R_TACO_ROOT`, `H2R_OAKINK2_ROOT`, `H2R_HOT3D_ROOT` and `H2R_MANO_ROOT` as in
[required data](v0.1.md#required-data), and `H2R_HRDEXDB_ROOT` and `H2R_DEXCANVAS_ROOT` as on the
[HRDexDB](../datasets/hrdexdb.md) and [DexCanvas](../datasets/dexcanvas.md) pages.

```bash
h2r-bench prepare-suite suite_version=set3-v0.0
h2r-bench check-suite runs/suites/<YYMMDD-HHMM>-h2r_suite_set3-v0.0   # compare with suites/set3-v0.0/release.json
```

Build from the tag `suite/set3-v0.0` in the locked environment; `check-suite` tells whether you hold the released
tasks.

To author a segment list again (for a new version), download the Dexify release at that revision, set `H2R_DEXIFY_ROOT` to it and run,
for `TACO`, `OakInk2`, `HOT3D`, `HRDexDB` or `DexCanvas`:

```bash
python -m h2r_bench.preprocess.dexify.segment_list --suite-version set3-v0.0 --dataset TACO
```
