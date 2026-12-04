# Principles for bringing in a baseline

Applies to integrating and maintaining every baseline, and to methods added later.

The goal is to connect the native, complete method to the common tasks and evaluation. Change only the necessary data, asset, simulation and interface adaptation; do not use the integration to improve the algorithm.

## 1. First decide which version of the method is reproduced

- Check the target fork, the upstream version, the version matching the paper, the actual entry point and the complete configuration. Changes are made in the baseline's own fork; the original upstream clone is for comparison.
- Handle the paper version, the fast version and the debug version separately; do not mix steps or defaults of different versions. The configuration is what is resolved at actual startup, including code defaults, configuration files, overrides and launch arguments.
- When a public recipe or implementation is missing, record that explicitly. Do not fill in an approximate algorithm and call it a native reproduction.
- When the default budgets of the paper and the public code differ (iterations, parallel scale, sample count and so on), explicitly choose one as the formal default and record its source and the other value. Do not deviate implicitly from the claimed recipe by keeping the code default.

## 2. Keep the native complete pipeline

- Reuse the native implementation and an entry point that can be compared against it. Keep the method's original IK, reference processing, smoothing, initialization, training stages, rewards, curricula, randomization, action decoding and control loop. Whether early stopping, retries, fallbacks and the like are kept follows the chosen entry point.
- Do not delete algorithm steps still in use for the sake of cleaning up assets or simplifying the integration. A necessary split only changes the input / output boundary; it cannot reduce the complete method to an actor, a few formulas or a simplified controller.
- Fix only the errors the adaptation introduces and the necessary dependency / API compatibility problems. Algorithm defects and capability limits the native method already has stay as they are; for example, if the native method has no collision-avoidance constraint, do not add one. An algorithm improvement must be listed separately as a method variant.
- The formal default uses the chosen native recipe. Debug budgets such as few samples, short training or few iterations must be explicitly distinguished and cannot remain on the default run path.
- A changed implementation of training stepping, state refresh, observation timing or reward computation must be written into the recipe or artifact identity (a version number or a required field), even when it was verified equivalent on the same states, so that checkpoints trained by different implementations can be told apart. Old artifacts are not rebound.

## 3. Decide the simulation migration by MJCF support

- When the original baseline reads and uses the common MJCF correctly, it may keep its native simulation path and need not switch to mjlab.
- When the original baseline cannot read MJCF, migrate it to **mjlab + MJWarp**; IsaacLab is not used as the migration target. Replace the environment and the physics interface, keep the original optimizer, training algorithm and method logic, and do not substitute the framework's default implementations.
- "Supports MJCF" is checked on the robot, objects, joints, actuators and physical parameters actually loaded; that the file opens is not enough.
- The method-side training / planning backend and the bench's evaluation backend are separate. Migrating a method does not automatically change the common evaluation backend, and does not add method dependencies to the bench's public core.

## 4. Keep the native control rhythm

- Keep the rate and execution order of the native policy update, MPC replanning and low-level feedback control. Record the demonstration sampling, action update, replanning and physics integration clocks separately; one `control_dt` cannot stand for all clocks.
- A training / planning simulation newly migrated on the method side defaults to **120 Hz**, set explicitly by the method entry point and not inherited from the task's nominal step. 120 Hz is a default and cannot override the native control rhythm; when it cannot be matched exactly, choose a compatible rate explicitly. Silently rounding the decimation or changing the task speed is forbidden. For example, 50 Hz control cannot run with `120 / 50` rounded.
- The evaluation physics step is decided by the bench: the task's nominal step (300 Hz by public default), or `physics_hz` overriding it for all methods alike. A method only learns it from `hello.dt_s` and cannot set it. The control period a client declares in start must be an integer multiple of the evaluation physics step, otherwise start is rejected. When integrating, check divisibility on both sides, the training step and the evaluation step; for example, 40 Hz control works with 120 Hz training but not with 300 Hz evaluation. The training configuration and the checkpoint do not change with the evaluation step.
- When changing the integration step or the number of substeps, check the time-dependent quantities such as reward accumulation, episode duration, disturbances, observation history, filtering and training sampling, and keep their original meaning in physical time.
- A method keeping its own control rate does not mean it may change the common target or the scoring clock.

## 5. Use the common inputs, keep the method's responsibilities

- The common demonstrations, tasks and robot / object / environment assets are provided by the bench. The H2R path does not fall back implicitly to the method's own scene, and does not replace objects, drop a hand that takes part in the task or change the robot's capability to score better.
- The method's own IK, features, smoothing, training and control stay in its codebase. The method's internal reference and the common target are separate. The time correspondence after cropping, filtering, differencing and interpolation must be explicit; the task cannot be shortened or the start of scoring reset.
- Compare named joints, units, coordinates, action scaling, PD, clipping, delay and filtering. A position target, a torque and a wrench cannot be treated as equivalent just by renaming a field.
- The initial robot state a method proposes is judged by the evaluation's initialization admission. Penetration at the first frame caused by the method's own IK is a defect of the method and counts as a failure of that task (recorded by the evaluation as `initial_collision`). Do not correct the initial state to pass admission, and do not remove the task from the set. A similar pre-check on the method side may only be used to skip planning or training that is bound to be rejected; the initial state must still be handed to the evaluation.
- Within the observations the task allows, a method declares the bodies it reads and the range of contact capture it needs (such as `contact_sensing.include_robot_robot`). Contact capture is a read-only observation: it does not change collision detection, contact solving or the rollout and is not an evaluation condition of the comparison group. Do not change the observations a method natively needs in order to align it with other methods.
- Online feedback control consumes the actual evaluation observations; offline control replay is declared separately. Do not switch the deployment mode automatically to save computation. A method's private reset / fallback does not affect the evaluation world; evaluation initialization, physics advance and end conditions remain owned by the bench.

## 6. Verify the complete behaviour, then scale up

- First compare the intermediate results, final actions and multi-step updates of the native and the adapted path under the same state, reference, clock and random conditions, then make a short physical run of the common task. Check the optimization triggers, the number of actions executed, window shifting, early stopping and full time coverage; comparing only formulas or actor outputs is not enough.
- Before long training or batch planning, measure initialization, a single optimization, and the number of calls and physics steps per second of task time. For abnormal times, check the configuration and call chain first; do not attribute them directly to a slow method, and do not quietly lower the native budget.
- When the common evaluation fails, first make a deterministic closed-loop diagnosis in the method's own training / planning setup: start from the first reference frame, freeze adaptive state such as the curriculum and thresholds at the values in the checkpoint, optionally with the same initialization as the bench; reuse what is already prepared and do not regenerate the common inputs. The result only serves to tell training quality from transfer / interface problems and does not enter the common ranking. When GPU physics is not fully deterministic, report several worlds; do not conclude from a single trajectory.
- Exporting a method rollout (the bench's `method-sim`) only adds a replay and recording entry point: it uses the same deployed artifact and runs deterministically in the simulation the method trains or plans in, from the evaluation initial state, with zero velocity and without assistance, recording the generalized coordinates at every physics step. It does not change the default behaviour of training stepping, observation timing, rewards and reset, and does not raise the artifact format version. The run conditions are written into the package by the export code as they actually are; assistance that cannot be switched off cannot be declared off.
- For each difference, state whether it is a necessary boundary conversion, an adaptation error or an algorithm variant; numerical differences of a platform migration do not pass as strict equivalence. A task failure can be a valid result and cannot be removed by changing the common conditions.
- At delivery, record the actual entry point, the configuration source, the necessary adaptation and the scope of verification. Native reproduction and common-task results are reported separately, and failures and denominators are handled according to the [evaluation rules](evaluation.md).

The division of responsibilities and the process / control protocol continue to follow [architecture.md](architecture.md) and [integrations.md](integrations.md).
