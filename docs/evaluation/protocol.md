# Evaluation protocol

The rules that make results comparable across methods. Commands are in [the evaluation guide](README.md), the metrics in
[metrics.md](metrics.md), the message fields and how to connect in
[integrate-a-method.md](../integrate-a-method.md), and the package formats in [formats.md](../formats.md). The settings
named below live in [evaluate.yaml](../../conf/evaluation/evaluate.yaml).

## Conditions

| Mode | Physics |
| --- | --- |
| `method-sim` | The method's own simulator; self-reported states imported and scored by the bench, not ranked |
| `sim` | The task's nominal physics on MuJoCo or MJWarp, with the [seed disturbance](#seed-disturbance) |
| `sim-dr` | `sim` plus [common DR](#common-dr); selected explicitly |

- A task fixes one demo, one robot and the physics model assembled from them. Numerical settings come from the
  [suite version](../suites/README.md) and are sealed into the task; evaluation can change only the physics step.
- The physics step (`physics_hz`), initialization, termination, disturbance and DR settings are evaluation
  conditions, the same for every method in a comparison. Results with different values are not grouped together,
  and `declare-evaluation --override` must declare the same overrides given to `evaluate-server`.
- Methods may train or plan at another frequency, backend or replanning period, but cannot change the evaluation
  scene, object, reference or robot.
- Only the task's hands (`hand_sides`) and its scoring parts are scored. The method still controls an unused hand
  of a whole robot, and context objects keep their dynamics; neither is scored.

## Clocks

- **Physics step**: the task's nominal step unless `physics_hz` overrides it. The task end must fall on a whole
  physics tick; an N-frame 30 Hz reference lasts `(N-1)/30` s.
- **Control period**: chosen by each method (`control_dt_s` in `start`), a whole number of physics steps; the last
  period may be shorter. Methods in one comparison may use different periods.
- **Recording grid**: every method is recorded at the same `record_hz`, at ticks `0, stride, ..., end_tick`,
  independent of its control period. The scoring grid of a metric spec must be a subset of it.
- The server times its wait for each command while physics stays paused. Connecting and each exchange have a timeout (`timeout_s`).
  Online control time excludes the first command and the task time it drives in each timing episode.
  The first wait is reported separately and includes any planning on the first observation. Scoring starts at tick 0.

## Initialization

- Objects start at frame 0 of the reference, all velocities are zero, there is no warm-up, and scoring starts at
  the initial frame.
- The method proposes the initial robot state once per episode, every joint by name. It is the first target of
  position and pose joints. For a mobile base it sets where the base stands and which way it faces.
- The bench checks joint limits and all enabled collision pairs (hand against object, table, floor and the other
  hand, and self-collision). A penetration deeper than `initialization.max_penetration_m` ends the episode before
  the first control as `initial_collision`; it counts as a failure. Other invalid initial states end as
  `invalid_initialization`.

## Actuators

Gains, limits and contact parameters belong to the common model. Each control mode treats targets as follows:

- **`position`**: a position servo. Targets are clipped only where the model limits the control range.
  In both physical modes, arm and finger targets reach the servo after the robot's `command_delay_s`
  (whole physics steps), in addition to any `action_lag`. The servo holds the initial target until delivery.
- **`velocity`** (only a mobile base): a velocity servo, world-frame for `base_x` and `base_y`. Its first target is
  zero.
- **Position-controlled base with `max_velocity` and `max_acceleration`**: the servo reference moves towards the
  target within these limits, starting at rest.
- **`pose`** (the free wrist of `vw_free_sharpa_wave`): UniSim's floating-root pose servo, a spring-damper on
  position and on orientation (shortest arc), with the gains of the robot's `pose_servos` and no force limit. The
  target quaternion must have unit norm; the bench normalizes it.

A mobile base is commanded like any other joint: it appears in every step and may move during the task. It takes
no part in DR or observation noise.

## Seed disturbance

Nominal physics is deterministic, so in `sim` and `sim-dr` the bench pushes every free object with a weak,
piecewise-constant random force and torque (`disturbance` settings), drawn from the task, seed and object only. It
separates the seeds of a deterministic controller and is not a robustness measure. Objects with a fixed root are not
pushed.

## Common DR

DR applies only in `sim-dr`. Each item's range is in [shared.yaml](../../conf/evaluation/dr/shared.yaml), changed
through `dr.shared.*`; `dr.enabled=false` turns all of them off.

| Item | What it perturbs |
| --- | --- |
| `observation_noise` | White noise on observed finger and object states, per control tick |
| `observation_bias` | A constant offset on observed finger and object states, per episode. A finger offset acts like an encoder zero offset: the robot executes the target minus the offset |
| `observation_lag` | Delay of the object, wrist and hand observations, per episode |
| `action_lag` | Delay of the submitted targets, per control tick |
| `command_delay` | Off by default. For robots with `command_delay_s`, add a uniform offset in seconds per episode, side and group, rounding the total up to a physics tick. |
| `material` | Friction of the hand-object and object-table contacts |
| `object_mass`, `object_com` | Object mass and inertia; centre of mass of each object link |
| `actuator_gains` | Stiffness and damping of each actuator (and of each half of a pose servo) |
| `joint_damping`, `joint_frictionloss`, `joint_armature` | Wrist and hand joint parameters; for a pose joint the armature item scales the carrying body's mass and inertia |
| `object_force` | Sparse force and torque impulses on free objects; by default skipped while the object touches the table or a support |

Noise and delays change only what the controller sees and when targets arrive, never the scored state. Draws depend
only on the task, seed, item and entity, so per-episode draws are the same for every method. Whether a gated
impulse fires depends on the state the method reached.

## Termination

- An episode ends at the task end (`target_end`), or early when a scored object's root body moves farther than
  `termination.object_deviation_m` from its reference position on the recording grid (`object_deviation`).
- An invalid initial state or control target ends only that episode (`invalid_initialization`,
  `invalid_control`). Finished episodes are not reset.
- A connection fault ends the remaining episodes and keeps what was recorded.
- Failed, crashed and rejected episodes stay in the record and count in the [metric](metrics.md)
  denominators.

## What is recorded

Each run directory holds `run.json` (task identity, the bench commit and whether its working tree had changes, the
method's `binding` and `requirements`, clocks, the resolved conditions, the hash of the compiled model, each seed's
result), the resolved configuration, and per seed:

- `physical.npz`: the true robot and object state on the recording grid. While a seed runs it is flushed frame by
  frame to `physical.jsonl`, which is removed once the NPZ is written; a run that dies keeps it;
- `finger_contact_forces.npz`: the bench's own finger-object normal forces for the contact metrics, independent of
  what the method observes;
- `controls.npz`: the initial pose and control commands at their submission ticks, before delays;
- `result.json`: the end `reason` and the last valid tick;
- `randomization.json` (only under DR): the draws and the applied DR forces.

The arrays are stored as float32 (`h2r_io.arrays`); control targets are applied at that precision.

Under `sim-dr` the run also logs the perturbed observations the controller received. `contact_sensing.log_observations=true` logs every frame sent to a controller that requested contact, for debugging.

For physical results the bench record is authoritative, not the method's own logs.

## Contact observations

A method may request contact in `start`. Contact sensing (`contact_sensing` settings) is read-only: it changes
neither collision nor the rollout, so it is not an evaluation condition. `hello.observation.contact_coverage` says
what is collected: robot against objects and environment by default, or also contacts within and between hands with
`include_robot_robot=true`. Do not fill missing coverage with zeros.

`contacts` holds the records of the last solve. Each record has `body1`, `body2`, surface points in each body's own
frame (`point1_local`, `point2_local`) and `force_on_body2_world`; each body pair appears once. `records=[]` means no
contact within the coverage, while `contacts=null` means contact was not requested or is unavailable.

## Scope

The claim covers physics and observation semantics, not bit-level determinism: on MJWarp a fixed seed's closed-loop
trajectory may not reproduce bit for bit.
