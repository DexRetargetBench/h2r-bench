# HOI4D

## Download

The bench reads the rigid-object sequences of [HOI4D](https://hoi4d.github.io) (CC BY-NC 4.0; MANO has its own
license) from the official downloads: `HOI4D_annotations.zip` (only `objpose/` and `3Dseg/output.log` are read),
`HOI4D_Hand_pose.zip` and `HOI4D_CAD_Model_for_release.zip`. Videos are not needed. Extract them into the root:

```text
$H2R_HOI4D_ROOT/
  HOI4D_annotations/<sequence>/objpose/<frame>.json
  HOI4D_annotations/<sequence>/3Dseg/output.log
  Hand_pose/handpose_right_hand/<sequence>/<frame>.pickle
  HOI4D_CAD_Model_for_release/rigid/<category>/<id>.obj
```

Poses are given per frame in the camera frame; `output.log` places each frame in the first camera frame, which is
not aligned with gravity, so a sequence configuration gives `source_to_benchmark`. The right hand is fitted on a
subset of frames; a configuration lists the spans it interpolates.
