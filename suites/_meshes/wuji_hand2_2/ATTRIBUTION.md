# Wuji Hand 2.2 Bare

The meshes and hand models come from [Wuji Technology's wuji-description](https://github.com/wuji-technology/wuji-description/tree/9d718e1f9cec3f2916094d2a53d4abc2240505d9/hand2/hand2_2/body)
at commit `9d718e1f9cec3f2916094d2a53d4abc2240505d9`. Copyright 2025 Wuji Technology.
The [MIT license](LICENSE.wuji) accompanies the unchanged STL files.

The models put the bare hands, without the mounting base (`mount`), on gravity-compensated free wrists and use
side-prefixed names. Fixed fingertip frames mark the pad surface at 45 degrees. Joint ranges and link inertia are
the source values. The finger actuators differ from the source models:

- Gains (kp, kd) and torque limits: the MIT_V2 "Stiffer" configuration of the vendor's
  [best practices](https://humansx.co.jp/docs/en/wuji/control/best-practices.html) (firmware v3.2.0 and later).
  The torque limits match `joint_torque_limit` of [wuji-sim](https://github.com/wuji-technology/wuji-sim) commit
  `af850cabfcd1b4e84b259d8930783c992263607a` (`wuji_sim/model_overrides.toml`, Apache License 2.0).
- Armature: `joint_armature` of the same wuji-sim file.

These values are provisional; see [issue #16](https://github.com/DexRetargetBench/h2r-bench/issues/16).
