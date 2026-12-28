# Robots

Robots belong to a [suite version](suites/README.md): each has a configuration `suites/<version>/robot/<name>.yaml` and model files in `suites/<version>/robot/<name>/`, with meshes in `suites/_meshes/<hand>/`. A robot package always holds both hands; a task's `hand_sides` only selects the hands that take part and are scored. Different robots are different capabilities and do not share a comparison group.

| Robot | Version | Arm | Hand | Per hand |
| --- | --- | --- | --- | --- |
| `vw_free_sharpa_wave` (default) | v0.1, v0.2, v0.4, set3-v0.0, set1-v0.5 | `vw_free`: virtual wrist, one free joint from the world | [Sharpa Wave](../suites/_meshes/sharpa_wave/IMPORT.md) | 1 wrist pose joint + 22 finger joints |
| `vw_free_wuji_hand2_2` | set1-v0.5 (in development) | `vw_free` | [Wuji Hand 2.2 with gloves](../suites/_meshes/wuji_hand2_2/ATTRIBUTION.md) | 1 wrist pose joint + 20 finger joints |
| `vw_free_unitree_dex5s` | set1-v0.5 (opt-in) | `vw_free` | [Unitree Dex5-S](../suites/_meshes/unitree_dex5s/ATTRIBUTION.md) | 1 wrist pose joint + 22 finger joints |

## Joint groups and control modes

Every joint belongs to one group, and each group's `control` says how a method drives it. Groups and control modes are part of the robot's capability and cannot be overridden.

| Group | Joints |
| --- | --- |
| `base` (optional) | The robot's connection to the world, e.g. `base_x`, `base_y`, `base_yaw` of a mobile base |
| `body` (optional) | Joints after the base that belong to no single hand, e.g. a torso |
| `hands.<side>.arm` | The chain that belongs to this hand alone, up to its `wrist_body` |
| `hands.<side>.fingers` | All joints below `wrist_body` |

| Control | Target | Used for |
| --- | --- | --- |
| `position` | Joint position, tracked by a position servo | Fingers, arm, body, base |
| `velocity` | Joint velocity (m/s, rad/s), tracked by a velocity servo | `base` only |
| `pose` | World wrist pose `[x, y, z, qw, qx, qy, qz]`, tracked by UniSim's floating-root pose servo | An `arm` that is one free joint |

A mobile base (`base.kind: planar`) moves on the ground: its slide joints move horizontally and its hinge turns about the vertical. The method sets the base placement in the initial state and commands the base at every step; a position-controlled base may limit its motion with `max_velocity` and `max_acceleration`. A robot with `base` or `body` joints is packaged whole. The `base` and `body` groups, `velocity` control, the planar base and per-task hand selection (`hand_selection: by_task`) are defined in the schema, but no v0.1 robot uses them: each hand's `arm` starts at the world.

The package's `semantics.json` mirrors this structure ([formats](formats.md)); the control laws are in the [evaluation protocol](evaluation/protocol.md).

## Capability parameters

The `physics` section of the robot configuration sets what the robot can do:

- `pose_servo`: stiffness, damping ratio, and the carriage mass and inertia of the virtual wrist. The derived per-hand gains are in `pose_servos` of `semantics.json`. The wrist has no force or torque limit.
- `finger_joints`: finger servo gains, passive dynamics and torque limit; `null` keeps the source hand's dynamics.
- `contact_friction` of the robot's collision geometries.
- `collision_mesh_simplification`: collision hulls are simplified; visual meshes are unchanged.

The values are in the configuration file. Only these numeric values can be overridden when preparing a robot. Every robot body is gravity-compensated (`gravcomp="1"` in the model), so gravity acts on the objects but not on the robot.

For Wuji, the [set1-v0.5 MJCF](../suites/set1-v0.5/robot/vw_free_wuji_hand2_2/bimanual.xml) sets each finger joint's
`kp` to the lower of the MIT_V2 Base and corresponding Sharpa Wave values. It stores separate left and right
`kv` values computed with the virtual wrists at `dampratio=0.9`. These gains replace the Stiffer gains described
in the [source attribution](../suites/_meshes/wuji_hand2_2/ATTRIBUTION.md). Torque limits and armatures are unchanged.
These finger parameters are provisional ([#16](https://github.com/DexRetargetBench/h2r-bench/issues/16)); a change gives
the robot and its tasks new ids.

The robot gives a wrist measurement frame (`wrist_frame_in_body`, a pose in the `wrist_body` frame) and joint membership, but no tracking points: a method chooses its own and does its own MANO calibration and IK. The URDFs expand each free wrist into three translations from the hand's zero position and three revolute joints (X-Y-Z); these are not protocol coordinates, so a method converts them to the wrist world pose before sending.

## Prepare and view

Set `V04_SUITE` to a built v0.4 suite directory. To try Dex5-S on one demo, prepare a standalone task. It keeps the original demo and gets a new task ID outside the released suite.

```bash
ROBOT=$(h2r-bench prepare-robot suite_version=set1-v0.5 robot=vw_free_unitree_dex5s)
h2r-bench prepare-task --demo "$V04_SUITE/demos/taco/seq_20231002_063" \
  --robot "$ROBOT" --output runs/dex5s-taco-063
```

```bash
h2r-bench prepare-robot suite_version=v0.4                              # default robot
h2r-bench prepare-robot suite_version=set1-v0.5 robot=vw_free_wuji_hand2_2
h2r-bench prepare-robot suite_version=v0.4 robot=vw_free_sharpa_wave \
  robot.physics.pose_servo.translation.kp=400                           # with an override
h2r-bench prepare-robot --cfg job --resolve suite_version=v0.4          # print the configuration only
```

The command prints the package directory, by default under `runs/preprocess/robots/`. The same configuration and model files give the same `robot_id` in every suite version and on every machine. Suites prepare their robots themselves; `prepare-task` combines a robot with a demo ([formats](formats.md)).

`view-robot` shows a robot in Viser (extras `mujoco` and `viser`), with a slider per scalar joint and a drag handle per wrist pose. With `Simulate` checked, the robot alone follows these targets in plain MuJoCo; this shows the servo response but is not evaluation.

```bash
h2r-bench view-robot --suite-version v0.4                     # prepares a temporary package
h2r-bench view-robot --package /path/to/robot-or-task --port 11112
```

The finger partition and hand keypoints used by some [metrics](evaluation/metrics.md) are not part of the robot package; they are defined per hand in `conf/evaluation/hands/<hand>/`. So is the bench's correspondence between the demo's MANO hand and the robot hand (`correspondence.yaml`): the MANO wrist matches the wrist measurement frame up to an axis alignment, and each fingertip is a MANO vertex and a point on the robot's pad. It serves evaluations that compare robot and human hands; methods still use their own correspondence. `view-hand-correspondence` takes the same options as `view-robot`, plus the MANO model directory, and shows a flat MANO hand on each robot wrist with paired fingertips; the human hand can be hidden or shifted up:

```bash
h2r-bench view-hand-correspondence --suite-version v0.4 --mano-root /path/to/mano   # or set H2R_MANO_ROOT
```
