# Wuji Hand 2.2 with gloves

The hand models and unchanged STL files come from Wuji Technology's
[wuji-description v2026.12.7](https://github.com/wuji-technology/wuji-description/tree/9d718e1f9cec3f2916094d2a53d4abc2240505d9/hand2/hand2_2/body)
(`left_with_glove` and `right_with_glove` in MJCF and URDF). Copyright 2025 Wuji Technology,
[MIT license](LICENSE.wuji).

The hands use gravity-compensated free wrists without mounting bases and side-prefixed names.
The glove consists of rigid covers with their own mass and inertia. The MJCF retains Wuji's
collision masks for the hardware and covers. Fixed fingertip frames mark the pad surface at 45 degrees.

- Passive finger joint friction and damping are zero following Wuji's guidance.
- Finger PD gains and torque limits follow the MIT_V2 "Stiffer" configuration in Wuji's
  [best practices](https://humansx.co.jp/docs/en/wuji/control/best-practices.html) (firmware v3.2.0 and later).
- Armature follows `joint_armature` in [wuji-sim](https://github.com/wuji-technology/wuji-sim/blob/af850cabfcd1b4e84b259d8930783c992263607a/wuji_sim/model_overrides.toml)
  (Apache License 2.0). The torque limits match its `joint_torque_limit`.
