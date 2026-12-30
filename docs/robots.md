# Robots

Robots belong to a [suite version](suites/README.md): each has a configuration `suites/<version>/robot/<name>.yaml` and model files in `suites/<version>/robot/<name>/`, with meshes in `suites/_meshes/<hand>/`. A robot package always holds both hands; a task's `hand_sides` only selects the hands that take part and are scored. Different robots are different capabilities and do not share a comparison group.

| Robot | Version | Arm | Hand | Per hand |
| --- | --- | --- | --- | --- |
| `vw_free_sharpa_wave` (default) | v0.1, v0.2, v0.4, set3-v0.0 | `vw_free`: virtual wrist, one free joint from the world | [Sharpa Wave](../suites/_meshes/sharpa_wave/IMPORT.md) | 1 wrist pose joint + 22 finger joints |
| `dual_crx5ia_v2_sharpa_wave` | set4-v0.0 (in development) | `dual_crx5ia_v2`: two [FANUC CRX-5iA](../suites/_meshes/fanuc_crx5ia/ATTRIBUTION.md) arms fixed in task coordinates | [Sharpa Wave](../suites/_meshes/sharpa_wave/IMPORT.md) | 6 arm joints + 22 finger joints |
| `dual_crx5ia_v1_sharpa_wave` | set4-v0.0 (in development, not in the suite's task list) | `dual_crx5ia_v1`: the same arms and hands with the arm bases and hand mounts of the physical installation, the left pinky metacarpal's inertial mirrored from the right hand, and the arm torque limits on the joints, gravity compensation included | [Sharpa Wave](../suites/_meshes/sharpa_wave/IMPORT.md) | 6 arm joints + 22 finger joints |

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

The arms of `dual_crx5ia_v2_sharpa_wave` are fixed in task coordinates, their bases at z = 0.75 m. Each task places its scene relative to them ([preprocessing](preprocess.md)). `view-placement` shows each case with the arms following the demonstrator's wrists (through the [hand correspondence](../conf/evaluation/hands/sharpa_wave/correspondence.yaml)), lets you move the robot relative to the scene and saves the result into the sequence configuration:

```bash
h2r-bench view-placement runs/suites/<...>-h2r_suite_set4-v0.0   # then prepare-suite again after saving
```

The package's `semantics.json` mirrors this structure ([formats](formats.md)); the control laws are in the [evaluation protocol](evaluation/protocol.md).

## Capability parameters

The `physics` section of the robot configuration sets what the robot can do:

- `pose_servo`: stiffness, damping ratio, and the carriage mass and inertia of the virtual wrist. The derived per-hand gains are in `pose_servos` of `semantics.json`. The wrist has no force or torque limit.
- `finger_joints`: finger servo gains, passive dynamics and torque limit; `null` keeps the source hand's dynamics.
- Optional `command_delay_s` sets the position command delay in seconds for `arm` and `fingers` on both sides. The dual CRX uses 90 ms for the arms and 0 ms for the fingers pending measurement.
- `contact_friction` of the robot's collision geometries.
- `collision_mesh_simplification`: collision hulls are simplified; visual meshes are unchanged.

The values are in the configuration file. Only these numeric values can be overridden when preparing a robot. Every robot body is gravity-compensated (`gravcomp="1"` in the model), so gravity acts on the objects but not on the robot.

The robot gives a wrist measurement frame (the `wrist_body` frame) and joint membership, but no tracking points: a method chooses its own and does its own MANO calibration and IK. The URDFs expand each free wrist into three translations from the hand's zero position and three revolute joints (X-Y-Z); these are not protocol coordinates, so a method converts them to the wrist world pose before sending.

## Prepare and view

```bash
h2r-bench prepare-robot suite_version=v0.4                              # default robot
h2r-bench prepare-robot suite_version=v0.4 robot=vw_free_sharpa_wave \
  robot.physics.pose_servo.translation.kp=400                           # with an override
h2r-bench prepare-robot --cfg job --resolve suite_version=v0.4          # print the configuration only
```

The command prints the package directory, by default under `runs/preprocess/robots/`. The same configuration and model files give the same `robot_id` in every suite version and on every machine. `prepare-suite` accepts the same physics overrides for all selected robots, e.g. `robot.physics.command_delay_s.arm=0.1` for set4. `prepare-task` combines a robot with a demo ([formats](formats.md)).

`view-robot` shows a robot in Viser (extras `mujoco` and `viser`), with a slider per scalar joint and a drag handle per wrist pose. It starts from the robot's `start_pose` in [view_placement.yaml](../conf/view_placement.yaml), if any. With `Simulate` checked, the robot alone follows these targets in plain MuJoCo; this shows the servo response but is not evaluation.

```bash
h2r-bench view-robot --suite-version v0.4                     # prepares a temporary package
h2r-bench view-robot --package /path/to/robot-or-task --port 11112
```

The finger partition and hand keypoints used by some [metrics](evaluation/metrics.md) are not part of the robot package; they are defined per hand in `conf/evaluation/hands/<hand>/`. So is the bench's correspondence between the demo's MANO hand and the robot hand (`correspondence.yaml`): the MANO wrist matches the wrist measurement frame up to an axis alignment, and each fingertip is a MANO vertex and a point on the robot's pad. It serves evaluations that compare robot and human hands; methods still use their own correspondence. `view-hand-correspondence` takes the same options as `view-robot`, plus the MANO model directory, and shows a flat MANO hand on each robot wrist with paired fingertips; the human hand can be hidden or shifted up:

```bash
h2r-bench view-hand-correspondence --suite-version v0.4 --mano-root /path/to/mano   # or set H2R_MANO_ROOT
```
