# Suite set2-v0.0

In development; not released. Directory: [`suites/set2-v0.0/`](../../suites/set2-v0.0/). How versions work is in
[suite versions](README.md).

## Content

Task set 2, HOT3D automatic segments: every included segment of the segment list `preprocess/hot3d/segments/`,
selected automatically from the 294 HOT3D recordings with hand and object ground truth. A segment is a contact window
of the hands with one object, or with several objects that touch each other; it stands on the smallest supports
under where its objects rest. Robot `vw_free_sharpa_wave`, scene physics as in [v0.4](v0.4.md). The list holds
4,992 candidates, of which 4,106 segments (6.4 h) are included.

## Build

Set the HOT3D and MANO data roots listed for [v0.1](v0.1.md#required-data), then:

```bash
h2r-bench prepare-suite suite_version=set2-v0.0
```

Authoring the segment list (maintainers): select the segments, then build every candidate and write the list.

```bash
python -m h2r_bench.preprocess.hot3d.segments --suite-version set2-v0.0 --output selection.json
python -m h2r_bench.preprocess.hot3d.segment_list --suite-version set2-v0.0 --selection selection.json
```
