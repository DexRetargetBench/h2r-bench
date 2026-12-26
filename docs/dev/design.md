# Design

Design decisions with their reasons, the invariants and the known limitations. Modules and data flow are in [architecture.md](architecture.md); see also [formats](../formats.md), the [evaluation protocol](../evaluation/protocol.md) and the [metrics](../evaluation/metrics.md).

## What is measured

Given the same human hand-object demonstration, the same robot and the same physical conditions, how well does each method's **complete retargeting pipeline** (its own IK, reference processing, training or planning, and controller) make the object follow the demonstrated motion in closed-loop physics.

## Decisions

**Methods stay in their own repositories.** bench owns the data, tasks, physical evaluation and scoring; each method owns its IK, references, training and controller. The baselines need mutually incompatible Python versions, simulators and RL frameworks, a port into a shared runtime hardly counts as the original method, and native scores are not comparable because tasks, physics and metrics differ between repositories.

**The method connects a whole controller process over a socket.** Observation construction, policy state and multi-rate scheduling are part of the control semantics, so they stay in the method's process rather than behind a Python or gym API. The method keeps its own interpreter and simulator, may use any language, and never holds the world: the protocol has no reset, force, scene or termination message, so the invariants hold by structure. Costs: one round trip per control period, same machine only, one server per task, checkpoint and condition.

**Sealed packages named by their recipe.** A demo, robot, task or suite id is computed from what the package was built from, the settings and the content of every input file, so everyone who builds a suite version gets the same ids. The built files are not part of the id: they differ in their last digits between processors, and no two machines would agree. Each build seals its files by hash, so a modified package is rejected instead of silently evaluated. A task contains no method, control rate or evaluation settings, so one task serves all methods and conditions. All datasets share one demo format; dataset differences exist only in the preprocessing adapters.

**One reader, `h2r_io`, separate from bench.** bench and methods read packages through the same NumPy-only package, so there is one copy of the reading logic and methods avoid bench's dependency constraints.

**Evaluation conditions.** `sim` adds a small seeded disturbance to the objects, which a method cannot disable, to expose results that only work by chance. `sim-dr` adds common observation noise, delays, parameter randomization and force pulses; the samples depend only on the task, seed and configuration, so all methods get the same perturbations. `method-sim` scores a method's rollout from its own simulator with the common metrics; bench cannot verify that simulator, so it is reported separately and not ranked.

**Condition identity.** Mode, backend, DR, physics step, initialization rule, seed disturbance and termination thresholds form one identity, written at declaration and at run time; aggregation refuses to merge different identities. Read-only sensing such as contact observations is not part of it.

**Declare, run, score, aggregate, release.** The methods, cases and seeds (the denominator) are declared before the run. A run only writes records, so scoring and presentation can change without new simulation. bench seals the metric spec per task. A release fixes its table and conditions, is filled from checked reports and then frozen.

**Physics behind one boundary.** Evaluation runs the sealed MJCF on MuJoCo (CPU) or MJWarp (GPU) through UniSim, and only `evaluation/backends/` steps physics. It is chosen independently of the methods' training simulators.

**Configuration that changes content is versioned.** Settings that change a package live in `suites/<version>/` and are sealed into it; the rest is in `conf/`. Physics defaults flow one way, from the suite version into the demo scene and unchanged into the task; evaluation may change only the physics step. See [suites](../suites/README.md).

## Invariants

- Within one comparison group the task, the full robot capability, the initialization rule and the evaluation physics are fixed.
- The clip, speed, target trajectory and scoring clock come from the task, never from the method.
- A method submits only an initial robot state and named joint targets; bench checks the initial state, and objects start at the reference with zero velocity.
- A method cannot reset, add forces, change the scene or end an episode early.
- Every declared trajectory counts; crashes, timeouts and rejected initial states are failures, and an early failure keeps the full reference length in its denominator.
- Primary metrics come only from the physical state that bench records, not from method observations.

## Known limitations

| Item | Description |
| --- | --- |
| Transfer gap | Methods train in other simulators, at other rates, with their own resets; that loss is part of the score, so a result cannot be attributed to one algorithm module |
| `sim-dr` fairness | Baselines train with different DR, so cross-method `sim-dr` comparison is not necessarily fair |
| Force pulse gating | A pulse is skipped while the object rests on the table or a support, so methods may receive different pulses for the same seed |
| `method-sim` | Only format, initial state and artifact hash are checked; the method's own simulator is trusted |
| Determinism | MJWarp does not reproduce closed-loop contact bitwise for a fixed seed |
| Scoring grid | Success is checked only on the recording grid; a finer grid needs a new physics run |
| Metric coverage | The metrics do not assess whether the demonstrated grasp is preserved |
| Robot scope | Every released suite version has one robot, the free-floating virtual wrist with two Sharpa Wave hands, although the schema supports real arms ([robots](../robots.md)) |
| Install size | The evaluation extra installs MJWarp and CUDA PyTorch even on CPU-only machines |
| Other backends | MotrixSim is an experimental backend of `sim` ([usage](../evaluation/README.md#motrixsim)) |
