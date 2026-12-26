# Running evaluations

A task package is shared by all methods and holds no method or evaluation setting. `evaluate-server` owns the physical world and fixes the evaluation settings; a method runs in its own process and environment and sends only robot joint targets over a socket ([Integrating a method](../integrate-a-method.md)). Scoring reads the true state of the actual rollout. The rules of the physical evaluation are in the [evaluation protocol](protocol.md) and the metrics in the [metric overview](metrics.md).

Evaluation modes:

| mode | What it is |
| --- | --- |
| `sim` (default) | Independent rollout on MuJoCo or MJWarp (`backend=mujoco` by default, or `mjwarp`; [`motrixsim`](#motrixsim) is experimental), nominal physics plus a tiny seeded disturbance |
| `sim-dr` | The same, plus the common observation, timing and physics perturbations |
| `method-sim` | The method's own simulator rollout, imported and scored; self-reported |

`declare-evaluation` and `create-release` declare `method-sim` and `sim` by default; add `sim-dr` explicitly.

## Batches

All evaluation output goes into a batch, `runs/evaluation/<batch_id>/`. A batch can hold several tasks, methods, backends and reports; its location does not make a result official.

```bash
BATCH=$(h2r-bench create-evaluation-batch --label sharpa-box-dev)   # --root selects another root
```

```text
<batch_id>/
├── evaluation_set.json        # declared evaluation set: the denominator of the summary
├── inputs/tasks/<name>/       # task packages
├── inputs/metric-specs/<name>/  # fixed scoring specifications
├── rollouts/<name>/           # one run: run.json, seed-N/
├── reports/<report_id>/       # summary.json, episodes.jsonl.gz, results.md; score-evaluation: per-seed scores of one run
└── logs/
```

Commands that write into a batch take `--batch` / `--name` (Hydra: `batch=` / `name=`) or an explicit `--output` / `output=`. An existing name is refused, never overwritten. Every scoring writes a new report; raw rollouts are never changed.

## A single task

```bash
# Task from a demo package and a robot package (see formats.md)
h2r-bench prepare-task --demo /path/to/demo --robot /path/to/robot \
  --output "$BATCH/inputs/tasks/box-sharpa"

# Freeze the scoring specification before running
h2r-bench prepare-metrics task="$BATCH/inputs/tasks/box-sharpa" batch="$BATCH" name=box-sharpa

# Declare what will be run: one entry per mode, run name <run-prefix>-<mode>
h2r-bench declare-evaluation --batch "$BATCH" --method my-method \
  --case box-sharpa --task inputs/tasks/box-sharpa --spec inputs/metric-specs/box-sharpa \
  --run-prefix box-mine --backend mujoco --modes sim --training-seed 42

# Start the server, then the method client in its own environment
h2r-bench evaluate-server task="$BATCH/inputs/tasks/box-sharpa" \
  spec="$BATCH/inputs/metric-specs/box-sharpa" mode=sim backend=mujoco training_seed=42 \
  socket=/tmp/h2r-eval.sock batch="$BATCH" name=box-mine-sim &
until [ -S /tmp/h2r-eval.sock ] || ! kill -0 $! 2>/dev/null; do sleep 1; done
my_env/bin/python my_client.py --socket /tmp/h2r-eval.sock --method my-method
wait

h2r-bench summarize-evaluations --batch "$BATCH"
```

Commands run in the bench environment ([README](../../README.md)); methods keep their own environments. A minimal client is [examples/clients/hold_pose.py](../../examples/clients/hold_pose.py).

### Declaring the evaluation set

`declare-evaluation` appends entries to `evaluation_set.json` before launch. The summary counts the declared set, not the directories that happen to exist, so a run that crashed or never started still counts in the denominator.

- `--method` must equal the method identity the client reports at start.
- `--seeds` defaults to 0-9. A deterministic method may use `--method-sim-trajectories 1`.
- The evaluation condition comes from [evaluate.yaml](../../conf/evaluation/evaluate.yaml) plus repeatable `--override KEY=VALUE`. Pass the same overrides to `evaluate-server` and `import-method-rollout`. Given the `batch=` and `name=` of a declared run, `evaluate-server` refuses a backend, seeds, training seed, condition or client method that differs from the declaration.
- Names are never reused: a rerun needs a new batch, or a new `--run-prefix` and `name`. Only `evaluate-suite --resume` replaces a rollout, and only one whose server did not finish.
- Task and spec paths may point into other batches, so all methods can share one task and spec.
- Other options: `--help`.

### `evaluate-server`

`evaluate-server` takes Hydra `key=value` arguments; the fields are in [evaluate.yaml](../../conf/evaluation/evaluate.yaml). One call serves one task, one checkpoint and one condition, with its own output and socket. Options that matter:

- `mode=sim|sim-dr`, `backend=mujoco|mjwarp`. MJWarp runs all trajectories as one GPU batch (select the GPU with `CUDA_VISIBLE_DEVICES`); MuJoCo uses a CPU thread pool (`workers`). MJWarp's solver storage per world is `mjwarp_capacity`; an overflow ends the run as `physics_error`.
- `seeds=[...]` or `num_trajectories=N` (seeds `0..N-1`, 10 by default).
- `training_seed` only labels the checkpoint; the method client chooses the checkpoint.
- `physics_hz` overrides the task's nominal physics step. Use the same value in `prepare-metrics`, `declare-evaluation --override` and `evaluate-server`.
- `contact_sensing.*` only selects which contacts are sent to the controller (for example `contact_sensing.include_robot_robot=true`); it is not part of the condition and each method may choose.
- `termination.object_deviation_m` ends a seed when a scored object drifts too far from its reference.
- `video.*` controls the videos exported after the run ([Evaluation video](video.md)).
- `timeout_s` also covers waiting for the client to connect. The socket is open only to the user running the server.

When the client has finished, the server prints one summary line and the run directory.

### A whole suite

```bash
BATCH=$(h2r-bench create-evaluation-batch --label my-method-set3)
h2r-bench evaluate-suite --batch "$BATCH" --suite "$SUITE" --method my-method --training-seed 42 \
  --jobs 32 --controller-command 'my_env/bin/python my_client.py --socket {socket} --case {case_id} --method {method}'
```

`evaluate-suite` declares every case first (so a case that fails still counts), runs one `evaluate-server` per case,
`--jobs` at a time, and summarizes the batch. The controller command runs once per rollout; a controller that serves
many cases at once can instead watch `--socket-dir` (leave out `--controller-command`). `--case`/`--cases-file` try a
few cases first, `--robot` evaluates one robot of a suite with several, and `--override` takes the same condition
overrides as `declare-evaluation`. The build record options are those of `declare-evaluation`. `--resume` continues an interrupted run: it skips the cases whose
rollout finished, whatever the result, and runs a rollout whose server did not finish again.

Add `--timing` to measure online control on each case's first declared seed, one case at a time before the
scored runs. The report shows the first command wait separately and measures online control from the second
command onward. Keep the machine free of other evaluations. Use `--resume --timing` to add timing to a completed batch.
For manual runs, use `declare-evaluation --timing` and run an extra server with `name=<run>-timing` and `seeds=[<first>]`.

Each case's `<name>` is its `case_id` with `/` replaced by `-` and `+` by `_`; metric specs go to
`inputs/metric-specs/<name>/` and are shared by all methods, and rollouts are named `<method>-<name>-<mode>`. For
`method-sim`, declare it with `declare-evaluation --suite --modes method-sim` and import each case's own-simulator
rollout as `<method>-<name>-method-sim` ([Method rollouts](#method-rollouts-method-sim)).

## Build time (`time-stage`)

`time-stage` times a method's build stages (preparation, training) from outside, appends a line to a JSONL record and returns the command's exit code. It gives the efficiency metric `synthesis_time_ratio`.

```bash
CUDA_VISIBLE_DEVICES="$GPU" /path/to/bench/.venv/bin/h2r-bench time-stage \
  --record "$RUN/build.jsonl" --stage train --artifact "$CHECKPOINT" -- bash /path/to/train.sh ...
```

- Call the bench's `h2r-bench` executable directly, not through `uv run`. Put method environment variables in an `env` after `--`, and `CUDA_VISIBLE_DEVICES` before the command so the visible GPUs are recorded.
- Use one record per case, training seed and recipe. A build that serves several cases goes into one shared record with `--cases <case_id> ...`.
- A command that resumes an interrupted run of the stage (for example training from its last checkpoint) takes `--continues`; when it succeeds, the interrupted run counts as build time instead of a failed attempt.
- One long run can yield several entries, for example a fast and an accurate one: see [milestones](#milestones).
- Link the records at declaration with `--build-record` (per case; with `--suite` the path must contain `{case_id}`) and `--shared-build-record`.
- The summary checks the run's checkpoint against the `--artifact` of the latest successful `train` stage; when a hash is missing the result is marked unverified.

Times depend on the hardware; fix it or state it when comparing.

### Milestones

A training command can report each product it could have stopped at, such as a validated checkpoint, by appending one
JSON line to the file named by `$H2R_BUILD_EVENTS`, which `time-stage` sets and stamps with its own clock:

```json
{"name": "iter-5000", "artifact": "/path/to/model_5000.pt"}
```

Names are unique within a run, and a reported file must not change. `cut-build-record` then writes the record of the
build that stops at one milestone and delivers that or an earlier one:

```bash
h2r-bench cut-build-record --record "$RUN/build.jsonl" --stop-at iter-17000 --artifact iter-12000 \
  --output "$RUN/accurate/build.jsonl"
```

Declare each cut record under its own `--variant`. Its time runs to the stop, not to the delivered checkpoint, and
includes what the run spent finishing up. Records of builds shared by several cases cannot be cut. The rules for such
entries are in [Several entries from one training](leaderboard.md#several-entries-from-one-training).

## Method rollouts (`method-sim`)

A method can hand in a rollout from its own simulator, written with `h2r_io.method_rollout.write_method_rollout` ([formats](../formats.md)). The requirements on that rollout are in [Integrating a method](../integrate-a-method.md).

```bash
h2r-bench import-method-rollout --package /path/to/method-rollout --task "$TASK" \
  --spec "$BATCH/inputs/metric-specs/demo" --batch "$BATCH" --name demo-mine-method-sim
```

Declare it in advance like any other mode, and pass the declared `--override` values to the import as well. The import produces an ordinary rollout that is scored, summarized and replayed like the others. `method-sim` results are self-reported: they are not ranked, not paired between methods, and must use the same deployment artifact as the method's `sim` / `sim-dr` runs.

## Scoring and summary

```bash
h2r-bench score-evaluation --run /path/to/rollout --spec /path/to/metric-spec --batch "$BATCH"
h2r-bench summarize-evaluations --batch "$BATCH"
```

`score-evaluation` writes per-seed details of one run into a new `reports/<name>/` (no `summary.json`). `summarize-evaluations` reads `evaluation_set.json` and writes a new report with `summary.json`, `episodes.jsonl.gz` (the record of every trajectory, which `summary.json` pins by hash) and `results.md`; runs that are missing or could not be read are listed there and count as failures. A report's `summary.json` can be passed to `--evaluation-set` to score the same set again. `--split-suite <suite>` reports each group's train and test cases as separate groups (`train-<group>`, `test-<group>`) by that suite's split; every case must be in it with the same `task_id`, so results of an earlier version with the same tasks can be split too. `evaluate-suite` does this itself for a suite with a split.

## Results dashboard

```bash
h2r-bench view-evaluation-results --root runs/evaluation --releases runs/results
```

Open `http://127.0.0.1:11119`. The dashboard shows the newest [result release](#result-releases) that has results (`--release` selects another), otherwise all reports under `--root`. Results are never mixed across robots, backends, scoring protocols or conditions, and checkpoints are never averaged. Method names, order and colors can be set in [results_view.yaml](../../conf/evaluation/results_view.yaml). Videos play when they were rendered into the run ([Evaluation video](video.md)).

## Cross-batch comparison

On the dashboard's Reports page, select groups from several reports, preview, and save them as a new comparison batch; nothing is copied or rescored. Reports with different scoring protocols or scoring code cannot be combined. To reproduce a saved comparison:

```bash
h2r-bench compare-evaluations --evaluation-set /path/to/comparison/reports/<report_id>/summary.json \
  --batch /path/to/comparison
```

## Result releases

A release, `runs/results/<name>/`, collects the results confirmed for the dashboard and a paper. It fixes a target table (suite cases x methods x modes x training seeds) and then fills it cell by cell from reports in any batch, as long as the condition, backend, robot, `task_id` and evaluation seeds match.

```bash
h2r-bench create-release --name my-release --suite /path/to/suite \
  --method my-method --method other-method        # defaults: method-sim and sim, training seed 42, seeds 0-9
h2r-bench add-to-release runs/results/my-release --report "$BATCH/reports/<report_id>"
h2r-bench show-release runs/results/my-release
h2r-bench freeze-release runs/results/my-release   # --allow-incomplete to freeze with empty cells
```

- `--modes` and `--mode-methods` change the columns, `--override` the condition. Methods without training are added with `--training-seeds none`.
- A release is not self-contained: it records which report each cell comes from, and the dashboard reads the cells from those reports, which must stay unchanged under `--root`.
- `add-to-release` reports what it skipped or rejected. A filled cell changes only with `--replace --reason "..."`.
- A frozen release cannot change; `create-release --from <release>` starts a new draft from it, and `--method` there adds columns.
- A release holds one robot; `--robot` selects it in a suite with several. For a suite with a train/test split, the
  frozen release and its leaderboard export keep the train and test cases apart.
- `h2r-bench export-leaderboard <release> --output <file>.json` turns a complete, frozen release of a released suite
  version into data for the project page [leaderboard](leaderboard.md).
- `h2r-bench pack-submission <release> --output <file>.tar.gz` packs a frozen release with the rollouts of its cells
  for a leaderboard submission; `h2r-bench check-submission <file> --suite <suite> --output <dir>` unpacks it, checks
  it against the suite and re-scores it. `h2r-bench check-artifacts <archive> --submission <file> --output <dir>`
  checks the archive of its [deployment artifacts](leaderboard.md#deployment-artifacts).

## Trajectory replay

```bash
h2r-bench view-evaluation --run /path/to/rollout --seed 0
```

Replays the recorded states of a rollout in the browser at `http://127.0.0.1:11111` (`mujoco` and `viser` extras, no GPU or checkpoint). Add `--task` when the task path recorded in the run is not available on this machine.

## Rules for comparable results

- A comparison group fixes the task, physics step, backend, robot, initialization, target and perturbation conditions; only the method's control period may differ. The control period must be an integer multiple of the physics step.
- Freeze the metric spec with `prepare-metrics` and declare the evaluation set before running. Do not drop failed runs.
- Run each training seed x checkpoint x condition with the same evaluation seeds (10 by default). Repeated evaluation does not replace independent training seeds.
- A completed rollout does not mean the task succeeded; only the metrics say that.

## MotrixSim

`backend=motrixsim` runs `mode=sim` on [MotrixSim](https://pypi.org/project/motrixsim-core/) through UniSim's CPU adapter. It is experimental: its results are not part of the leaderboard, and reports keep them apart from those on other backends. Install it with `uv sync --locked --extra evaluation --extra motrix`.

- The task, the servos, the seed disturbance and the scoring are the same as on MuJoCo. The contact model is MotrixSim's own.
- `sim-dr` and contact observations are not available, and the contact metrics stay empty.
- Each run lists what MotrixSim could not take from the task in `native_physics.json`, e.g. collision pieces below about 100 mm³, which are replaced by their bounding boxes.
