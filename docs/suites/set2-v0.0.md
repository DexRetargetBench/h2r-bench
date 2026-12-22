# Suite set2-v0.0

In development; not released. Directory: [`suites/set2-v0.0/`](../../suites/set2-v0.0/). How versions work is in
[suite versions](README.md).

## Content

HOT3D segments are selected automatically from the 294 HOT3D recordings with hand and object ground truth. A segment is a contact window
of the hands with one object, or with several objects that touch each other; it stands on the smallest supports
under where its objects rest. Robot `vw_free_sharpa_wave`, scene physics as in [set 1](set1.md) `v0.4`. The list holds
4,992 candidates, of which 4,106 segments (6.4 h) are included.

[TACO V1](../datasets/taco.md) contributes 2,107 of its 2,317 recorded sequences (3.03 h across all 151 tool–action–object
combinations). Each uses both hands and scores the tool and target as free bodies from the first through the last
frame at 30 Hz. The [TACO list](../../suites/set2-v0.0/preprocess/taco/segments/segments.jsonl) records the decision
for each candidate, including reasons for exclusion.

[OakInk2](../datasets/oakink2.md) contributes 1,800 stages (3.53 h on the 30 Hz scoring clock) from 2,840 official
stage windows. The [stage list](../../suites/set2-v0.0/preprocess/oakink2/segments/segments.jsonl) identifies the native
window, participating hands, tracked scene objects and admission decision. Excluded stages retain their reasons in the list.

## Build

Set `H2R_HOT3D_ROOT`, `H2R_TACO_ROOT`, `H2R_OAKINK2_ROOT` and `H2R_MANO_ROOT` as described in [required data](set1.md#required-data).

```bash
h2r-bench prepare-suite suite_version=set2-v0.0
```

To regenerate the HOT3D segment list, select the segments and build every candidate.

```bash
python -m h2r_bench.preprocess.hot3d.segments --suite-version set2-v0.0 --output selection.json
python -m h2r_bench.preprocess.hot3d.segment_list --suite-version set2-v0.0 --selection selection.json
```
