# Integrating a method

The benchmark evaluates a **controller process** that you run in your own environment. The bench owns the
physics world; your controller receives observations and returns joint targets over a local
Unix socket. Training, planning, IK and any simulator you use for them stay in your repository.

Start from [examples/clients/hold_pose.py](../examples/clients/hold_pose.py): a complete client in
~100 lines of standard-library Python. Replace its `initial_pose` and `next_targets` with your method.

## 1. What your method reads

One **task directory**. A task is the same for every method: it holds the demonstration, the robot and
their assembled physics model, and nothing about methods, control rates or evaluation settings.

```python
import h2r_io

task = h2r_io.load_task("/path/to/task")     # verifies every file of the task, its demo and its robot
demo, robot = task.demo, task.robot
demo.time_s, demo.hands["right"].joints_m    # 30 Hz reference; participating hands only
demo.part_pose("bottom")                     # object part position (T, 3) and wxyz rotation (T, 4)
robot.mjcf, robot.urdf, robot.semantics      # robot model, kinematics-only URDF, joint names and units
task.scene_xml, task.initial_object_state    # the model the evaluation runs; object state at frame 0
```

| Part | Contents |
| --- | --- |
| `task.demo` | MANO parameters, joints and vertices of the participating hands, object part poses and joint angles, in metres, radians and `wxyz` quaternions; the object/table scene and its nominal physics step (1/300 s) |
| `task.robot` | The hands you control (`robot.name`, `robot.hands`): a 6-DoF virtual wrist per hand (x, y, z slides + roll, pitch, yaw) and a dexterous hand, all with position actuators. `robot.mjcf` defines the dynamics; the URDFs are for kinematics only |
| `task.scene_xml` | Demo scene and robot assembled into the model used for evaluation |

`h2r_io` is the package `h2r-io` in `packages/h2r-io/` of this repository. It needs only NumPy and the
standard library (Python ≥ 3.10), so add it to your method's own environment instead of installing the bench,
pinned to a tag:

```bash
uv add "h2r-io @ git+ssh://git@github.com/DexRetargetBench/h2r-bench.git@h2r-io-v3#subdirectory=packages/h2r-io"
# or put the same requirement in your requirements / lock file and install it with pip
```

Every file, key and array is specified in [formats.md](formats.md) (Chinese). Use these inputs to build
your own references, models and policies. The bench never reads your files, and you cannot change the
evaluation scene, the object, or the reference.

## 2. The control loop

```text
server → hello     task, robot joint names, physics step, objects, readable bodies, episodes
client → start     binding + requirements (including your control period) + initial robot pose per episode
server → frames    current state of every episode
client → step      joint targets for every active episode
          ... repeat frames/step until frames.done ...
```

Each message is a 4-byte big-endian length followed by UTF-8 JSON. One connection serves a batch of
episodes (evaluation seeds) that run in lockstep; each episode is an independent world. `h2r_io.client`
provides `send`, `receive`, `start_request` and `control_ticks`.

### `hello` (server → client)

| Field | Meaning |
| --- | --- |
| `protocol` | `h2r-evaluation-v2` |
| `task_id`, `demo_id`, `robot_id` | Identity; echo all three in `start` |
| `robot_name`, `hand_sides` | Hand model and the hands in this task |
| `dt_s`, `end_tick` | Physics step and last physics tick. The task lasts `end_tick * dt_s` seconds |
| `joint_names`, `joint_units` | Robot joints in the order used for `robot_q` and targets; units `m`, `rad`, or `pose_wxyz` for a pose joint |
| `joint_controls` | Each joint's control, same order: `position` (target is a position), `velocity` (target is a velocity) or `pose` (target is a world pose) |
| `ctrl_range`, `ctrl_limited` | Per-joint target range; targets are clipped only where `ctrl_limited` is true. `null` and `false` for a pose joint |
| `object` | Object roots, parts, joints (`object_q` order follows `object.joints`) |
| `environment` | Static geometry, e.g. `table.pos_m` |
| `observation` | `bodies` you may request in frames; `contacts` says whether contacts are available, and `contact_coverage` which ones |
| `episodes` | `episode_id`, evaluation `seed`, and a `controller_seed` for your own randomness |

### `start` (client → server)

```json
{"type": "start", "task_id": "...",
 "binding": {"demo_id": "...", "robot_id": "...", "method": "my-method",
             "controller": {"checkpoint": "/path/model.pt", "sha256": "...", "completed_iterations": 5000}},
 "requirements": {"bodies": ["object_bottom"], "contacts": false, "control_dt_s": 0.0333333333},
 "initial_robot": {"<episode_id>": {"<joint name>": 0.0, "...": 0.0}}}
```

- `binding.method` is your method identity. It must match `--method` when you declare the evaluation.
  `controller` is free-form; `checkpoint`, `sha256` and `completed_iterations` are shown in reports.
- `requirements.bodies` must list **every** body you will read. Frames contain only these bodies.
- `requirements.control_dt_s` is **your** control period. It must be a whole number of physics steps
  (`hello.dt_s`); the server then advances that many steps per `step` and records it in `run.json`
  as `control_ticks`. Nothing else about the control rate is configured on the bench side.
- `initial_robot` gives a named pose for every joint, per episode; it is also the first target. The bench
  checks joint limits and rejects initial penetration deeper than the evaluation's threshold (2 cm by
  default). Rejected episodes end as `initial_collision` and still count as failures.
- A robot with base joints (`task.robot.semantics["joint_groups"]["base"]["joints"]`, e.g. `base_x`,
  `base_y`, `base_yaw` of a mobile base) is placed by these initial values: where it stands on the floor and
  which way it faces. Objects and the environment stay at the common initial state.
- `h2r_io.joint_roles(task.robot.semantics)` gives each joint's group (`base`, `body`, `arm`, `fingers`), its
  hand side and its `control`, also sent as `hello.joint_controls`. A `position` joint takes a position target;
  a `velocity` joint (only a base: world-frame m/s for `base_x`, `base_y`, rad/s for `base_yaw`) takes a
  velocity target and starts at rest. A position-controlled base may have `max_velocity` and `max_acceleration`
  in its group; the bench then moves its servo reference towards your target within them. See [joint groups](robots.md#关节分组与控制方式) (Chinese).
- A `pose` joint is a free-floating wrist (`vw_free_sharpa_wave`: one free joint `<side>_wrist_joint` per hand).
  Its initial value and targets are the wrist's world pose `[x, y, z, qw, qx, qy, qz]`, in metres, with a unit
  quaternion (norm within 1e-3 of 1; the bench normalizes it). It has no joint limits. See
  [pose joints](#pose-joints-a-free-floating-wrist) below.

### `frames` (server → client)

`{"type": "frames", "done": false, "episodes": [...]}`. For an active episode:

| Field | Meaning |
| --- | --- |
| `tick`, `time_s` | Current physics tick and time |
| `robot_q`, `robot_dq` | Joint positions and velocities, `hello.joint_names` order; a pose joint takes seven and six columns (`h2r_io.joint_layout`) |
| `object_q`, `object_dq` | Object joint state, `hello.object.joints` order |
| `bodies` | `{name: [px, py, pz, qw, qx, qy, qz, vx, vy, vz, wx, wy, wz]}` in world frame, velocity at the body origin |
| `effective_target`, `actuator_force` | Applied targets and last-solve actuator forces (`force_solve_tick = tick - 1`) |
| `contacts` | `null` unless requested; see [contact observations](evaluation-protocol.md#真实接触观测) |

A finished episode has `done: true` plus its result: `reason` (`target_end`, `object_deviation`,
`initial_collision`, `invalid_control`, …) and `detail`.

Under `sim-dr`, frames carry the common observation noise, per-episode bias and latency. The finger
encoder bias acts like a real zero offset: frames show `q + b`, and the robot executes your target
minus `b`. Scoring always uses the true state.

### `step` (client → server)

```json
{"type": "step", "commands": {"<episode_id>": {"tick": 120, "joint_targets": {"<joint name>": 0.1}}}}
```

- Send exactly one command for every episode that is not done, stamped with that episode's current
  `tick`, and name every robot joint, including the base joints of a mobile robot: the method may move
  the base during the episode. Each target is in its joint's control: a position, a velocity for a
  velocity-controlled joint, or a seven-number world pose for a pose joint.
- The server advances one control period (fewer steps if the task ends first) and replies with new frames.
- An invalid message gets `{"type": "error", "message": ...}` and does not advance physics.
- An invalid target (wrong joints, non-finite values, a pose that is not seven real numbers with a unit
  quaternion) ends that episode as `invalid_control`.

### Pose joints (a free-floating wrist)

`vw_free_sharpa_wave`, the robot of suite v0.1, carries each Sharpa Wave hand on one free joint. You command the wrist by its world pose; the bench drives the free joint with UniSim's
floating-root pose servo, an SE(3) spring-damper evaluated at every physics step (control law in the
[evaluation protocol](evaluation-protocol.md#执行器), Chinese):

```text
F   = kp_t (p* - p) - kd_t v           world force at the wrist origin
tau = kp_r Log(q^-1 q*) - kd_r w       wrist-frame torque, shortest arc
```

- Reading these robots needs `h2r_io` version 3 or later (`h2r_io.__version__`), which adds `joint_layout`.
- The gains are in `task.robot.semantics["pose_servos"][joint]` (`kp_translation`, `kd_translation`,
  `kp_rotation`, `kd_rotation`); the carriage body that carries the joint has the servo's mass and inertia in the package MJCF. A training
  simulator built on UniSim can declare the same servo (`configure_floating_root_servo`).
- `h2r_io.joint_layout(task.robot.semantics)` gives each joint's columns: a pose joint takes seven columns of
  `robot_q` and `effective_target` (x, y, z, qw, qx, qy, qz: MuJoCo `qpos` of the free joint, the wrist pose
  itself) and six of `robot_dq` and `actuator_force` (world linear velocity of the wrist origin and wrist-frame
  angular velocity; for `actuator_force`, the servo's last force and torque).
- The three URDFs expand each free wrist into six joints, a kinematic expansion of the same pose space (x, y, z
  offsets from the hand's zero position, then intrinsic X-Y-Z angles). Use them for forward kinematics and send
  the resulting pose; they are not protocol coordinates. A solution in these coordinates converts directly:
  position = zero position + (x, y, z), orientation = Rx(a) Ry(b) Rz(c); the zero positions are `[0, -0.15, 0]`
  (left) and `[0, 0.15, 0]` (right).

## 3. Rules

- Only joint targets (positions, velocities for velocity-controlled joints, or wrist poses for pose joints) reach the robot. You cannot set object or robot state, apply extra
  forces, reset, or end episodes early.
- The task fixes the reference, object, robot and physics model. Your internal reference may differ;
  scoring uses the common one.
- Initialization is fixed: objects start at the first reference frame with zero velocity, there is no
  warm-up, and the only thing you choose is the initial robot pose (for a robot with a base, also where
  the base stands).
- A robot packaged whole (every robot from suite v0.1) carries both hands even
  when the task uses one (`task.hand_sides`). You control the other hand too; only the task's hands are
  scored, so keep the other one still and out of the way.
- The control period is yours to choose, as long as it is a whole number of physics steps. Methods with
  different control periods are compared on the same task and metric spec.
- The physics step, the initial-penetration threshold and the disturbances are evaluation settings,
  identical for all methods in a comparison. Under `sim-dr`, the per-episode draws (mass, inertia,
  friction, centre of mass, gains, joint damping and friction, observation bias and lag, force events)
  depend only on the task, the seed and the disturbance settings, not on your method or control
  period. A force pulse that starts while its object touches the table or a fixed support is skipped,
  so whether a pulse acts does depend on the state your controller reached.
- Every declared trajectory counts. Crashes, timeouts and rejected starts score as failures.

## 4. Evaluate your method

You need a demo package and a robot package whose hands equal the demo's (`task.hand_sides`). Demos come
from `h2r-bench preprocess-human-demo suite_version=v0.1` (see [README](../README.md#full-datasets)); both commands print
the package directory.

```bash
DEMO=/path/to/demo
ROBOT=$(h2r-bench prepare-robot suite_version=v0.1 robot=vw_free_sharpa_wave | tail -1)   # always both hands

# One task and one metric spec serve every method.
BATCH=$(h2r-bench create-evaluation-batch --label my-method)
h2r-bench prepare-task --demo "$DEMO" --robot "$ROBOT" --output "$BATCH/inputs/tasks/box"
h2r-bench prepare-metrics task="$BATCH/inputs/tasks/box" batch="$BATCH" name=box

# Declare both default modes. The deterministic method in section 5 exports one trajectory.
h2r-bench declare-evaluation --batch "$BATCH" --method my-method --case box \
  --task inputs/tasks/box --spec inputs/metric-specs/box --run-prefix box-mine \
  --backend mujoco --method-sim-trajectories 1 --training-seed 0

MODE=sim
h2r-bench evaluate-server task="$BATCH/inputs/tasks/box" spec="$BATCH/inputs/metric-specs/box" \
  mode=$MODE backend=mujoco training_seed=0 socket=/tmp/h2r-$MODE.sock \
  batch="$BATCH" name=box-mine-$MODE video.enabled=false &
until [ -S /tmp/h2r-$MODE.sock ]; do sleep 1; done   # server is ready
my_env/bin/python -m my_method.h2r_client --socket /tmp/h2r-$MODE.sock
wait
# Import the method-sim package and summarize as shown in section 5.
```

`$BATCH/inputs/tasks/box` is a standalone directory (it embeds the demo and the robot), so you can copy
it to wherever your method prepares and trains. `evaluate-server` takes Hydra `key=value` arguments only.

Checklist before a full run:

1. In a scratch batch, declare and run a single `sim` seed (`--seeds 0`, `'seeds=[0]'`) and confirm the
   episode reaches `target_end`.
2. Replay it with `h2r-bench view-evaluation` to see that the hands move as intended.
3. Run 10 seeds of `sim` and import the declared `method-sim` trajectories, then summarize and open `h2r-bench view-evaluation-results`.

`backend=mjwarp` runs all seeds on one GPU (set `CUDA_VISIBLE_DEVICES`). Train on any simulator you
like; evaluation always uses the bench backend.

## 5. Your method's own-simulator rollout (self-reported)

Next to the independent evaluation, the benchmark reports how a method does in the simulator it trained or
planned in. You hand over the states; the benchmark resamples and scores them with the common metrics
under the condition `method-sim`. It never runs or verifies this rollout, so the result is marked
self-reported, is not ranked, and is only set beside your own `sim` / `sim-dr` results.

Run the artifact you deploy (the same checkpoint or plan, same hash) in your own simulator:

- the same task from reference frame 0, at 1× speed, for its whole duration;
- the evaluation initial state: the robot pose you propose in `start`, objects at the first reference
  frame (`task.initial_object_state`), all velocities zero, no warm-up;
- no assistance (virtual object control, assist forces, curriculum gravity, resets, writing reference
  states), no disturbance or randomization, deterministic actions;
- your own failure termination may stay; never stop early because the task looks solved;
- one trajectory if your simulator is deterministic, otherwise 10 worlds from the same initial state.

Record the generalized coordinates after every physics step (first state: the initial one at 0 s) and
write them with `h2r_io`. Columns follow `state_names(task)`, with `robot_q` in the robot's q layout
(`h2r_io.joint_layout`: a pose joint takes its seven pose columns, unit quaternion); `time_s` is the step count
times your physics step. Do not resample.

```python
from h2r_io.method_rollout import state_names, write_method_rollout

names = state_names(task)   # joint_names, object_roots, object_joints
states = {"time_s": time_s,                     # (N,)
          "robot_q": robot_q,                   # (N, q layout), in names["joint_names"] order
          "object_root_poses": root_poses,      # (N, roots, 7): world xyz + wxyz of each free root body
          "object_q": object_q}                 # (N, object joints)
write_method_rollout(
    output, task, method="my-method", controller=controller,   # the record you send in `start`
    training_seed=0,
    simulator={"name": "mujoco", "version": "3.11.0", "physics_dt_s": 0.01, "control_dt_s": 0.05,
               "device": "cpu", "deterministic": True},
    conditions={"initial_state": "evaluation", "initial_velocity": "zero", "assistance": "none",
                "disturbance": "none", "action": "deterministic"},   # as actually run
    criteria="your own success rule, in words",
    episodes=[{"states": states, "verdict": {"success": True, "reason": None, "ended_at_s": None,
                                             "metrics": {"object_error_m": 0.012}}}])
```

Import the package into the batch declared in section 4, then summarize both modes:

```bash
h2r-bench import-method-rollout --package /path/to/package --task "$BATCH/inputs/tasks/box" \
  --spec "$BATCH/inputs/metric-specs/box" --batch "$BATCH" --name box-mine-method-sim
h2r-bench summarize-evaluations --batch "$BATCH"
```

The import rejects a package that declares other conditions, does not start at the task's object state,
is recorded more sparsely than 30 Hz, or stops early without `ended_at_s`. The summary rejects a
`method-sim` run whose controller hashes differ from your `sim` / `sim-dr` runs.

## Common errors

| Error | Cause |
| --- | --- |
| `Unsupported protocol` (raised by your client) | The server speaks `h2r-evaluation-v2`; the client expects another protocol version |
| `control_dt_s must be a positive multiple of the physics step` | Your control period is not a whole number of `hello.dt_s` |
| `Controller input differs from task` | `binding.demo_id` or `binding.robot_id` not echoed from `hello` |
| `Unsupported physical observation requirements` | A body not in `hello.observation.bodies`, or contacts requested but unavailable |
| `Stale or out-of-order control tick` | A command's `tick` is not the episode's current tick |
| `Expected fields: [...]` | A message has missing or extra fields, e.g. `commands` does not cover exactly the active episodes |
| `invalid_control` with `Targets must name every robot joint exactly once` | `joint_targets` keys differ from `hello.joint_names` |
| `initial_collision` | Initial hand pose penetrates the object, table or another hand link by more than the threshold |

The full protocol, clocks and disturbance definitions are in
[evaluation-protocol.md](evaluation-protocol.md) (Chinese).
