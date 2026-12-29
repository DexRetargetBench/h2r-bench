# Wuji Hand 2.2 with gloves

The hand models and unchanged STL files come from Wuji Technology's
[wuji-description v2026.12.21](https://github.com/wuji-technology/wuji-description/tree/21af8a041ede95e8e8c9993db85a2dd7c4646e72/hand2/hand2_2/body)
(`left_with_glove` and `right_with_glove` in MJCF and URDF). Copyright 2025 Wuji Technology,
[MIT license](LICENSE.wuji).

The hands use gravity-compensated free wrists without mounting bases and side-prefixed names.
The glove consists of rigid covers with their own mass and inertia. The MJCF retains Wuji's
collision masks for the hardware and covers. Fixed fingertip frames mark the pad surface at 45 degrees.

- Passive finger joint friction and damping are zero following Wuji's guidance.
- Masses, inertias, armature and URDF velocity limits are those of wuji-description.
- Finger PD gains are the MIT_V2 "Base" configuration in Wuji's
  [best practices](https://humansx.co.jp/docs/en/wuji/control/best-practices.html) (firmware v3.2.0 and later).
- Torque limits are the firmware maximum, as in `joint_torque_limit` of
  [wuji-sim v2026.12.28](https://github.com/wuji-technology/wuji-sim/blob/v2026.12.28/wuji_sim/model_overrides.toml)
  (Apache License 2.0).
