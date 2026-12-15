# Set 3: Dexify's large-scale tasks

The human clips of [Dexify](https://huggingface.co/datasets/sanbens/Dexify) (revision `ed0f452`), rebuilt from their
source datasets. How versions work is in [suite versions](README.md).

## Content

Dexify decides only which clips: the bench finds each clip's window in its source recording and builds the demo
from the source data with the common pipeline.

| Dataset | Tasks |
| --- | --- |
| DexCanvas | 6,076 |
| TACO | 2,559 |
| HOT3D | 645 |
| OakInk2 | 565 |
| HRDexDB | 192 |

- Task: one object, the only one scored, and the clip's hands.
- Scene: the clip's first Dexify support disk is the table, its other disks are cylinder supports.
- Physics: Dexify's object masses; robot `vw_free_sharpa_wave`; scene physics as in [set 1](set1.md) `v0.4`.

Each dataset's segment list (`preprocess/<dataset>/segments/segments.jsonl`) records every clip with its match and,
for an excluded clip, the reason. Teleoperated clips, EgoHOR (no public source data) and HOI4D are not used;
`preprocess/dexify/source.json` lists them. DexCanvas trajectories are physics simulations that reproduce motion
capture. The lists and object files keep the licenses of their Dexify subsets
([NOTICE](../../suites/set3-v0.1/NOTICE.md)).

## Train/test split

From `set3-v0.1`, a fifth of the objects are test objects (`suite/split.yaml`); a case that scores one is a test
case. The built suite lists each case's split in `split.json`.

| Dataset | Train | Test |
| --- | --- | --- |
| DexCanvas | 5,594 | 482 |
| TACO | 2,023 | 536 |
| OakInk2 | 376 | 189 |
| HOT3D | 572 | 73 |
| HRDexDB | 161 | 31 |

A method builds only from the train cases; the test cases' references reach it only at evaluation. Train and test
are reported as separate groups. A method that trains on the evaluated cases, or was pretrained on data with the
test clips (such as Dexify's own release), reports only the train group.

## Versions

| Version | Released | `suite_id` | Changes |
| --- | --- | --- | --- |
| `set3-v0.0` | 2026-12-12, tag `suite/set3-v0.0` | `b20147039537566ec53b8337b0f8f2b2fd72c78d9c7b9fcd79a79b81af90382e` | First release; no train/test split, superseded by `set3-v0.1` |
| `set3-v0.1` | 2026-12-15, tag `suite/set3-v0.1` | `345287cd9167b43a73fa67a542dee39926572cb1cda52039c0507aa05f2ef991` | Same tasks as `set3-v0.0`, with a train/test split |

## Required data

| Data | Root variable | How to download |
| --- | --- | --- |
| TACO | `H2R_TACO_ROOT` | [taco.md](../datasets/taco.md#download) |
| OakInk2 | `H2R_OAKINK2_ROOT` | [oakink2.md](../datasets/oakink2.md#download) |
| HOT3D | `H2R_HOT3D_ROOT` | [hot3d.md](../datasets/hot3d.md#download) |
| HRDexDB | `H2R_HRDEXDB_ROOT` | [hrdexdb.md](../datasets/hrdexdb.md#download) |
| DexCanvas | `H2R_DEXCANVAS_ROOT` | [dexcanvas.md](../datasets/dexcanvas.md#download) |
| MANO hand model | `H2R_MANO_ROOT` | [preprocess.md](../preprocess.md#setup) |

## Build

```bash
h2r-bench prepare-suite suite_version=set3-v0.1
h2r-bench check-suite runs/suites/<YYMMDD-HHMM>-h2r_suite_set3-v0.1   # compare with suites/set3-v0.1/release.json
```

Build from the tag `suite/set3-v0.1` in the locked environment; `check-suite` tells whether you hold the released
tasks.

To author a segment list again (for a new version), download the Dexify release at that revision, set
`H2R_DEXIFY_ROOT` to it and run, for `TACO`, `OakInk2`, `HOT3D`, `HRDexDB` or `DexCanvas`:

```bash
python -m h2r_bench.preprocess.dexify.segment_list --suite-version set3-v0.1 --dataset TACO
```
