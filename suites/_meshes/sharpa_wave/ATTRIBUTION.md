# Sharpa Wave assets

The Sharpa Wave hand models and meshes come from the official repository
[sharpa-robotics/sharpa-urdf-usd-xml](https://github.com/sharpa-robotics/sharpa-urdf-usd-xml), directory `wave_01`,
commit `6eea427eb24189519f32b9f21674cd534d3f973c`. They are Copyright 2025 Sharpa Group and licensed under the
Apache License, Version 2.0; the license is in `LICENSE.sharpa` and the upstream notice in `NOTICE.sharpa`.

The meshes are unchanged. The robot models that use them (`suites/<version>/robot/<arm>_sharpa_wave/`) modify the
upstream URDF and MJCF files as follows:

- The left index, middle, ring and pinky pads take their contact setting (`solref="0.06 0.9"`) on their collision
  geoms through the upstream `elastomer_geom` class, as the right hand does, instead of on their visual geoms
  ([upstream issue #5](https://github.com/sharpa-robotics/sharpa-urdf-usd-xml/issues/5)).
- Every body is gravity-compensated (`gravcomp="1"`).
- Each hand's root is attached to the world by a free-floating wrist: a free joint on a carriage body that the hand
  is welded to. The URDFs expand this joint into three prismatic and three revolute joints.
