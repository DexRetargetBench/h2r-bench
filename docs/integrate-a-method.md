# Integrating a method

The benchmark evaluates a **controller process** that you run in your own environment: it receives observations
from the bench's physics world and returns joint targets over a local Unix socket. Training, planning and IK stay in
your repository. Start from [examples/clients/hold_pose.py](../examples/clients/hold_pose.py), a complete
standard-library client, and replace its `initial_pose` and `next_targets`.

## 1. Read a task

A **task directory**, the same for every method, holds the demonstration, the robot and their physics model.

```python
import h2r_io

task = h2r_io.load_task("/path/to/task")     # verifies every file of the task, its demo and its robot
demo, robot = task.demo, task.robot
demo.time_s, demo.hands[task.hand_sides[0]].joints_m   # 30 Hz reference; participating hands only
demo.part_pose(demo.part_order[0])           # object part position (T, 3) and wxyz rotation (T, 4)
robot.mjcf, robot.urdf, robot.semantics      # robot model, kinematics-only URDF, joint names and units
delays_s = h2r_io.command_delays(robot.semantics)  # nominal command delay in seconds by joint
task.scene_xml, task.initial_object_state    # the model the evaluation runs; object state at frame 0
```

Read the delays when building your method and model them in your simulator, including `method-sim`.
Hold each joint's initial target until its first command arrives. The bench applies the delay during
evaluation, so send commands at their submission ticks. Your controller may use future references to compensate.

`h2r_io` needs only NumPy and the standard library. Install it from the matching bench checkout
for `command_delays`, which is absent from the `h2r-io-v0.2.0` tag.

```bash
uv add /path/to/h2r-bench/packages/h2r-io
```

Files, keys and arrays are specified in [formats.md](formats.md); the robot, its joint groups and control modes in
[robots.md](robots.md).

## 2. Write a controller

```text
server -> hello     task, robot joints, physics step, objects, readable bodies, episodes
client -> start     binding, requirements (including your control period), initial robot pose per episode
server -> frames    current state of every episode
client -> step      joint targets for every active episode
          ... repeat frames/step until frames.done ...
```

Each message is a 4-byte big-endian length followed by UTF-8 JSON. One connection serves all episodes (evaluation
seeds), which run in lockstep as independent worlds. `h2r_io.client` provides `send`, `receive`, `start_request`
and `control_ticks`. The rules behind the fields are in the [evaluation protocol](evaluation/protocol.md).

### `hello` (server -> client)

| Field | Meaning |
| --- | --- |
| `protocol` | `h2r-evaluation-v2` |
| `task_id`, `demo_id`, `robot_id` | Identity; echo them in `start` |
| `robot_name`, `hand_sides` | Robot name and the hands this task uses |
| `dt_s`, `end_tick` | Physics step and last physics tick |
| `joint_names`, `joint_units`, `joint_controls` | Robot joints in the order used for states and targets; unit `m`, `rad` or `pose_wxyz`; control `position`, `velocity` or `pose` |
| `joint_command_delay_s` | Nominal seconds per joint in `joint_names` order, zero where unspecified. Excludes `sim-dr` offsets and `action_lag`. |
| `ctrl_range`, `ctrl_limited` | Per-joint target range, applied only where `ctrl_limited` is true |
| `object`, `environment` | Object roots, parts and joints (`object_q` order follows `object.joints`); static geometry such as `table.pos_m` |
| `observation` | `bodies` you may request; whether `contacts` are available and their `contact_coverage` |
| `episodes` | `episode_id`, evaluation `seed`, and a `controller_seed` for your own randomness |

### `start` (client -> server)

```json
{"type": "start", "task_id": "...",
 "binding": {"demo_id": "...", "robot_id": "...", "method": "my-method",
             "controller": {"checkpoint": "/path/model.pt", "sha256": "...", "completed_iterations": 5000}},
 "requirements": {"bodies": ["object_bottom"], "contacts": false, "control_dt_s": 0.0333333333},
 "initial_robot": {"<episode_id>": {"<joint name>": 0.0, "...": 0.0}}}
```

- `binding.method` is your method identity and must match `--method` of `declare-evaluation`. `controller` is
  free-form; `checkpoint`, `sha256` and `completed_iterations` are shown in reports.
- `requirements.bodies` lists every body you will read; frames contain only these. `control_dt_s` is your control
  period, a whole number of physics steps; each `step` advances one period.
- `initial_robot` names every joint per episode, including base joints, which place a mobile base. It is also the
  first target. A pose that penetrates the scene ends the episode as `initial_collision`, a failure; the other
  episodes run on.

### `frames` (server -> client)

`{"type": "frames", "done": false, "episodes": [...]}`; `done` is true once every episode has ended. For an active
episode:

| Field | Meaning |
| --- | --- |
| `episode_id`, `seed`, `done` | The episode, its evaluation seed, and whether it has ended |
| `tick`, `time_s` | Current physics tick and time |
| `robot_q`, `robot_dq` | Joint positions and velocities in `hello.joint_names` order |
| `object_q`, `object_dq` | Object joint state in `hello.object.joints` order |
| `bodies` | `{name: [px, py, pz, qw, qx, qy, qz, vx, vy, vz, wx, wy, wz]}` in world frame |
| `effective_target`, `actuator_force` | Applied targets and actuator forces of the last solve |
| `physics_time_s`, `force_solve_tick` | The simulator's clock; the tick whose solve produced `actuator_force` |
| `contacts` | `null` unless requested |

A finished episode has `done: true`, its `reason` (`target_end`, `object_deviation`, `initial_collision`,
`invalid_control`, ...) and `detail`.

### `step` (client -> server)

```json
{"type": "step", "commands": {"<episode_id>": {"tick": 120, "joint_targets": {"<joint name>": 0.1}}}}
```

Send one command per active episode, stamped with its current `tick` and naming every robot joint. An invalid
message gets `{"type": "error", "message": ...}`; an invalid target ends that episode as `invalid_control`.

### Targets per control mode

`h2r_io.joint_roles(task.robot.semantics)` gives each joint's group, hand side and control.

| Control | Target | Notes |
| --- | --- | --- |
| `position` | Joint position (m or rad) | Fingers and other scalar joints |
| `velocity` | World-frame m/s for `base_x`, `base_y`, rad/s for `base_yaw` | Only a mobile base; starts at rest |
| `pose` | World pose `[x, y, z, qw, qx, qy, qz]`, unit quaternion | The free wrist of `vw_free_sharpa_wave` |

A pose joint takes seven columns in `robot_q` and `effective_target` and six in `robot_dq` and `actuator_force`
(`h2r_io.joint_layout(task.robot.semantics)`). Its servo gains are in `task.robot.semantics["pose_servos"]`; a
UniSim-based training simulator can declare the same servo (`configure_floating_root_servo`). The URDF's six wrist
joints are for kinematics only; [robots.md](robots.md) shows how to convert them to a world pose.

## 3. Rules

- Only joint targets reach the robot. You cannot set object or robot state, apply extra forces, reset, or end
  episodes early.
- The task fixes the reference, object, robot and physics model; scoring uses the common reference. You choose
  only the initial robot pose.
- A robot packaged whole carries both hands even when the task uses one. Only the task's hands are scored, so keep
  the other one still and out of the way.
- Every declared trajectory counts. Crashes, timeouts and rejected starts score as failures.

## 4. Evaluate your method

You need a demo package (the example in `examples/demos/`, or one built with `h2r-bench preprocess-human-demo`, see
[preprocess.md](preprocess.md)) and a robot package whose hands include the demo's. Running batches and reading reports is covered in
[evaluation/README.md](evaluation/README.md).

```bash
DEMO=examples/demos/taco/seq_20230930_121
ROBOT=$(h2r-bench prepare-robot suite_version=v0.4 robot=vw_free_sharpa_wave)

BATCH=$(h2r-bench create-evaluation-batch --label my-method)
h2r-bench prepare-task --demo "$DEMO" --robot "$ROBOT" --output "$BATCH/inputs/tasks/box"
h2r-bench prepare-metrics task="$BATCH/inputs/tasks/box" batch="$BATCH" name=box

# Declare the default modes (method-sim and sim); a deterministic method exports one method-sim trajectory.
h2r-bench declare-evaluation --batch "$BATCH" --method my-method --case box \
  --task inputs/tasks/box --spec inputs/metric-specs/box --run-prefix box-mine \
  --backend mujoco --method-sim-trajectories 1 --training-seed 0

h2r-bench evaluate-server task="$BATCH/inputs/tasks/box" spec="$BATCH/inputs/metric-specs/box" \
  mode=sim backend=mujoco training_seed=0 socket=/tmp/h2r-sim.sock \
  batch="$BATCH" name=box-mine-sim video.enabled=false &
until [ -S /tmp/h2r-sim.sock ] || ! kill -0 $! 2>/dev/null; do sleep 1; done
my_env/bin/python -m my_method.h2r_client --socket /tmp/h2r-sim.sock
wait
```

The task directory is standalone, so you can copy it to wherever your method trains. `backend=mujoco` steps the
seeds on CPU threads, `backend=mjwarp` on one GPU. Before a full run, try a single seed (`--seeds 0`, `'seeds=[0]'`)
in a scratch batch and replay it with `h2r-bench view-evaluation`. Names are never reused: a rerun needs a new
batch, or a new `--run-prefix` and `name`.

- `evaluate-server` checks its settings against the declaration of `name`, and `binding.method` at `start`.
- `timeout_s` covers waiting for the client to connect as well as each exchange; a client that loads a slow
  checkpoint before connecting may need a larger value.
- Only the user running the server can open the socket. Run a client in another container or account under the
  same UID.

Results on all cases of a suite version can be submitted to the project page leaderboard:
[evaluation/leaderboard.md](evaluation/leaderboard.md).

## 5. Export your own-simulator rollout (`method-sim`)

The `method-sim` mode reports how your method does in the simulator it trained or planned in. The benchmark
scores the states you hand over with the common metrics but never runs them, so the result is self-reported and not
ranked.

Run the artifact you deploy (same checkpoint or plan) on the whole task at 1x speed from the evaluation initial
state (your `start` robot pose, objects at `task.initial_object_state`, zero velocity), with no assistance,
disturbance or randomization, and deterministic actions. Your own failure termination may stay, but never stop
early because the task looks solved. Export one trajectory if your simulator is deterministic, otherwise 10.

Record the state after every physics step, starting with the initial state at 0 s:

```python
from h2r_io.method_rollout import state_names, write_method_rollout

names = state_names(task)   # joint_names, object_roots, object_joints
states = {"time_s": time_s,                     # (N,), step count times your physics step
          "robot_q": robot_q,                   # (N, q layout), in names["joint_names"] order
          "object_root_poses": root_poses,      # (N, roots, 7): world xyz + wxyz of each free root body
          "object_q": object_q}                 # (N, object joints)
write_method_rollout(
    output, task, method="my-method", controller=controller,   # the record you send in `start`
    training_seed=0,
    simulator={"name": "mujoco", "version": "4.0.1", "physics_dt_s": 0.01, "control_dt_s": 0.05,
               "device": "cpu", "deterministic": True},
    conditions={"initial_state": "evaluation", "initial_velocity": "zero", "assistance": "none",
                "disturbance": "none", "action": "deterministic"},   # as actually run
    criteria="your own success rule, in words",
    episodes=[{"states": states, "verdict": {"success": True, "reason": None, "ended_at_s": None,
                                             "metrics": {"object_error_m": 0.012}}}])
```

Import the package into the batch from section 4, then summarize both modes:

```bash
h2r-bench import-method-rollout --package /path/to/package --task "$BATCH/inputs/tasks/box" \
  --spec "$BATCH/inputs/metric-specs/box" --batch "$BATCH" --name box-mine-method-sim   # plus any declared --override
h2r-bench summarize-evaluations --batch "$BATCH"
```

The `controller` record must carry the hash of the deployed artifact (a field whose name ends in `sha256`), the
same as in your `sim` and `sim-dr` runs.

## Common errors

| Error | Cause |
| --- | --- |
| `control_dt_s must be a positive multiple of the physics step` | Your control period is not a whole number of `hello.dt_s` |
| `Controller input differs from task` | `binding.demo_id` or `binding.robot_id` not echoed from `hello` |
| `Unsupported physical observation requirements` | A body not in `hello.observation.bodies`, or unavailable contacts requested |
| `Stale or out-of-order control tick` | A command's `tick` is not the episode's current tick |
| `Expected fields: <field> has missing [...]` | Missing or extra fields, e.g. `commands` does not cover exactly the active episodes |
| `start.binding.method ... differs from the method ...` | `binding.method` is not the `--method` declared for this run |
| `invalid_control` | `joint_targets` do not name every joint of `hello.joint_names`, or a value is malformed |
| `invalid_initialization` | An initial pose outside a joint's range or with a malformed value |
| `initial_collision` | An initial pose that penetrates the scene deeper than the admission threshold |
| `controller_disconnected` | The client closed the connection or crashed before every episode ended |
| `timeout` | No client connected, or no message arrived, within `timeout_s` |
