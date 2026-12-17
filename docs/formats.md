# Data formats

The bench distributes four sealed packages to methods and reads one package back from them. All are read with the [`h2r_io` loader](#the-h2r_io-loader). Packages from every dataset have the same files, keys and arrays, so a method needs no per-dataset branch.

| Package | Manifest | Format | Content |
| --- | --- | --- | --- |
| demo | `demo.json` | `h2r-demo-v2` | Human hand and object references and the nominal physics scene of one sequence |
| robot | `robot.json` | `h2r-robot-v3` | One robot and its physics model ([robots](robots.md)) |
| task | `task.json` | `h2r-task-v2` | One demo, one robot and the physics model assembled from them |
| suite | `suite.json` | `h2r-suite-v1` | An ordered list of tasks |
| method rollout | `method_rollout.json` | `h2r-method-rollout-v1` | Written by a method: rollouts from its own simulator |

A task holds no method information, control rate or evaluation rule; those are in the [evaluation protocol](evaluation/protocol.md).

## Conventions

- Units are meters, radians and seconds, in the benchmark world frame (z up, gravity along -z).
- Quaternions are unit `wxyz` with a continuous sign over time.
- A package id (`demo_id`, `robot_id`, `task_id`, `suite_id`) names what the package was built from: the settings and the content of every input file. A task is its demo and its robot, a suite its tasks. The same package therefore has the same id on every machine, although its files differ in their last digits between processors.
- Demo and robot manifests list the sha256 of every file in their package, and the loader rejects a package whose files do not match. It still reads the earlier formats (`h2r-demo-v1`, `h2r-robot-v2`, `h2r-task-v1`), whose ids also covered the files.

## demo

```text
<demo>/
  demo.json
  reference.json, reference.npz     human hand and object references
  scene.json, scene.xml, meshes/    nominal physics scene
  ...                               preprocessing reports and source records
```

### reference.json

| Key | Meaning |
| --- | --- |
| `dataset`, `profile` | Identity of the sequence; `profile` is a path-safe name |
| `task.hand_sides` | Hands that take part in the task, a non-empty subset of `["left", "right"]` |
| `reference_hz`, `duration_s` | Reference sampling rate and duration |
| `coordinates` | Units, quaternion convention, up axis and `source_to_benchmark` (4x4) |
| `mano` | MANO convention, see below |
| `object_geometry.part_order` | Part names; the column order of the `part_*` arrays |

### reference.npz

`T` is the number of frames, `P` the number of parts; `<side>` covers only the hands in `task.hand_sides`.

| Array | Shape | Meaning |
| --- | --- | --- |
| `time_s` | `(T,)` | Uniform grid from 0, `i / reference_hz` |
| `part_pos_m`, `part_quat_wxyz` | `(T,P,3)`, `(T,P,4)` | World pose of each object part |
| `joint_<name>_rad` | `(T,)` | Angle of each object joint |
| `<side>_joints_m` | `(T,21,3)` | 16 MANO joints in native order, then thumb, index, middle, ring and little fingertips |
| `<side>_vertices_m`, `<side>_faces` | `(T,778,3)`, `(F,3)` | Hand mesh |
| `<side>_mano_quat` | `(T,16,4)` | Entry 0 is the wrist rotation in the world frame; the others are joint rotations relative to the parent |
| `<side>_mano_trans` | `(T,3)` | World position of the wrist joint, equal to `<side>_joints_m[:, 0]` |
| `<side>_mano_shape` | `(10,)` | Shape parameters |

### MANO convention

All datasets use the convention `h2r-mano-v1`, recorded in `reference.json.mano`: parameters in the benchmark world frame, flat mean pose, no PCA. `joints_m` and `vertices_m` are already decoded. To decode again, run MANO with `mano_quat`, `mano_shape` and zero translation, translate the output so the wrist joint lies at `mano_trans`, and follow `tip_vertex_ids` and `left_shapedirs_x_mirrored` from the same record.

### scene.json and scene.xml

| Key | Meaning |
| --- | --- |
| `interaction_objects` | Manipulated objects: each has a `root` (part, MJCF body and joint), `parts` (part name to MJCF body) and `joints` |
| `scoring_parts` | Scored parts, a subset of `part_order` |
| `parts`, `resources` | Mass, center of mass and inertia of each part; its visual and collision meshes |
| `environment` | Static environment: always a `table`, plus any extra supports, fixed meshes and the floor; a table or support is a `box` (`size_m`) or a `cylinder` along its local z (`radius_m`, `length_m`) |
| `settings` | Gravity, contact parameters, solver options and the nominal step `timestep_s` |

An object joint record gives a hinge's parts, axis, limits and passive dynamics, its `mjcf_name` and its `reference_key` in `reference.npz`. MJCF names are `object_<part>` for part bodies, `object_<root>_free` for free roots and `object_<joint>` for object joints. `scene.xml` is a runnable MuJoCo scene with only the objects and the environment.

## robot

```text
<robot>/
  robot.json
  robot.xml        MJCF; defines the robot's physics
  compiled.json    compiled parameters of robot.xml by name (joints, bodies, geoms, meshes)
  semantics.json   joint names, units, groups, wrist frames, pose servos
  assets/          meshes and URDFs
```

`robot.json` gives `name` (for example `vw_free_sharpa_wave`), `hands`, and the paths `mjcf`, `urdf` (whole robot) and `hand_urdfs` (one per hand). The URDFs are for kinematics only (IK): they carry no actuator gains or physics overrides.

`semantics.json`:

| Key | Meaning |
| --- | --- |
| `arm`, `hand` | Arm and hand model |
| `joint_names`, `joint_units` | All joints in model order; units `m` (slide), `rad` (hinge) or `pose_wxyz` (free joint driven by pose) |
| `joint_groups` | Optional `base` and `body` groups |
| `body_names` | Robot bodies in model order |
| `hands.<side>` | `wrist_body`, `wrist_frame_in_body` (xyz + wxyz), and the `arm` and `fingers` groups |
| `actuator_names`, `actuator_joint_names` | Actuators and their joints; a pose joint has none |
| `pose_servos` | Per pose joint: its body and the translation and rotation gains |
| `command_delay_s` | Optional nominal delays for `arm` and `fingers` in seconds. `h2r_io.command_delays(semantics)` gives seconds by joint, zero where unspecified. |

Groups and control modes are explained in [robots](robots.md). `h2r_io.joint_roles(semantics)` gives each joint's group, side and control; `h2r_io.joint_layout(semantics)` gives each joint's columns in the position layout (a pose joint takes 7: x, y, z, qw, qx, qy, qz) and in the velocity layout (a pose joint takes 6).

## task

```text
<task>/
  task.json
  scene.xml        complete model: demo scene plus robot
  compiled.json    compiled parameters after assembly
```

`task.json` holds `task_id`, `demo` and `robot` (each a relative `path` and its id), the `revision` of the assembly and the hashes of `scene.xml` and `compiled.json`. Dataset, sequence, hands, duration and nominal step come from the demo. The initial object state is reference frame 0. The robot keeps its own parameters in the assembled scene, except that its collision geometries take the scene's contact parameters other than friction.

A task inside a suite points to the suite's shared `demos/` and `robots/`; a standalone task has `demo/` and `robot/` subdirectories. `task_id` is the same in both layouts. To take a task out of a suite, use `h2r_io.export_task`; do not copy the directory. To build a standalone task:

```bash
h2r-bench prepare-task --demo /path/to/demo --robot /path/to/robot --output /path/to/task
```

## suite

```text
<suite>/
  suite.json
  split.json                      # only when the suite version has a train/test split
  demos/<dataset>/<sequence>/
  robots/<robot>-<hands>/
  tasks/<dataset>/<sequence>/<robot>/
```

`suite.json` holds `suite_id`, `name`, `provenance` and `cases`, in distribution order. Each case has `case_id` (`<dataset>/<sequence>/<robot>`), `task_id` and `task` (path relative to the suite). `suite_id` depends on `name` and the ordered `(case_id, task_id)` pairs, not on `provenance`. A suite directory is self-contained; parties to a comparison check it by `suite_id`. How suites are built is in [suites](suites/README.md).

`split.json` (`h2r-suite-split-v1`) assigns each `case_id` to `train` or `test` and lists the version's `test_objects`; a case is a test case when it scores a test object. It is not part of `suite_id`; a released version records its hash in `release.json`, and `check-suite` compares it.

```bash
h2r-bench list-suite /path/to/suite    # case_id and task directory, in order
```

## Method rollout package

A method writes this package to hand rollouts from its own simulator to the bench, which scores them as a `method-sim` result ([running evaluations](evaluation/README.md), [integrating a method](integrate-a-method.md)). Write and read it with `from h2r_io.method_rollout import write_method_rollout, load_method_rollout`.

```text
method-rollout/
  method_rollout.json
  episode-<i>/states.npz
```

`method_rollout.json`:

| Field | Content |
| --- | --- |
| `task_id` | The task |
| `binding` | `demo_id`, `robot_id`, `method`, `controller`, as reported when starting an online evaluation |
| `training_seed` | `null` for a method without training |
| `simulator` | `name`, `version`, `physics_dt_s`, `control_dt_s`, `device`, `deterministic` |
| `conditions` | The conditions the rollout used: `initial_state`, `initial_velocity`, `assistance`, `disturbance`, `action` |
| `criteria` | The method's own success criteria, as text |
| `joint_names`, `object_roots`, `object_joints` | Column names of the state arrays, from `state_names(task)` in `h2r_io.method_rollout` |
| `episodes` | Per trajectory: `states` path, `sha256` and the method's `verdict` (`success`, `reason`, `ended_at_s`, `metrics`) |

The bench imports only rollouts run under its evaluation conditions; `CONDITIONS` in `h2r_io.method_rollout` lists the required values.

`states.npz` holds generalized coordinates at every physics step; the bench recovers part and wrist poses by forward kinematics:

| Array | Shape | Content |
| --- | --- | --- |
| `time_s` | `(N,)` | Step count times the physics step, from 0; the first row is the initial state |
| `robot_q` | `(N,Q)` | Robot joint positions in the position layout of `h2r_io.joint_layout` |
| `object_root_poses` | `(N,R,7)` | World pose (xyz + wxyz) of each free object root, in `task.object_binding["roots"]` order |
| `object_q` | `(N,K)` | Object joint angles, in `task.object_binding["joints"]` order |

## The h2r_io loader

`h2r_io` is the only reader of these formats; the bench uses it too. `h2r_io.client` is the client side of the evaluation protocol.

```python
import h2r_io

suite = h2r_io.load_suite("/path/to/suite")
for case in suite.cases:                 # distribution order
    task = case.load()                   # verifies the task, demo and robot files
    task.dataset, task.profile, task.hand_sides, task.duration_s
    task.timestep_s                      # nominal step; evaluation may override it
    task.scene_xml                       # assembled MJCF
    task.object_binding                  # MJCF names of object roots, parts and joints
    task.initial_object_state            # root poses and joint angles at frame 0

    demo = task.demo
    demo.time_s
    demo.hands[task.hand_sides[0]].joints_m   # participating hands only
    demo.part_pose(demo.part_order[0])   # position (T,3), rotation (T,4)
    demo.objects                         # roots, parts, joints and reference angles
    demo.reference, demo.scene, demo.arrays   # raw JSON and arrays

    robot = task.robot
    robot.name, robot.hands, robot.semantics
    robot.mjcf, robot.compiled, robot.urdf, robot.hand_urdfs
```

`h2r_io.load_task`, `load_demo` and `load_robot` read single packages and raise `ValueError` for an invalid one.

### Use in a method repository

`h2r-io` is a standalone package in `packages/h2r-io/` that needs only NumPy; installation is in its [README](../packages/h2r-io/README.md).
