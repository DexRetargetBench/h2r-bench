# DexRetargetBench

[中文](README_zh.md)

DexRetargetBench is a benchmark for **physical human-to-robot retargeting** of hand–object interaction (HOI). Given a
human hand–object demonstration, a method must drive a simulated robot hand so that the object follows
the demonstrated motion. The bench fixes the demonstration, robot and physics, runs your controller in
closed loop, and scores what actually happened in simulation. Its code is the Python package and
command-line tool `h2r-bench` (h2r: human-to-robot).

```text
human demo ──► your method (own repo, env and simulator): IK, training, planning …
                   │ controller process
                   ▼ Unix socket: observations ⇄ joint targets
        h2r-bench physics server (MuJoCo / MJWarp) ──► rollout ──► metrics ──► dashboard
```

- **Bring your own method.** Your algorithm, training and dependencies stay in your repository. The
  bench only needs a controller process that speaks a small socket protocol.
- **Scored on physics.** Metrics come only from the simulated rollout: success rate, object-tracking
  AUC, tracking errors and smoothness. Failed and crashed trajectories count.
- **Same conditions for everyone.** All methods in a comparison get the same demonstration, robot,
  initial state, physics and disturbances.

## Concepts

| Term | Meaning |
| --- | --- |
| Demo | A preprocessed demonstration: hand and object reference at 30 Hz, object meshes, physics scene |
| Robot | A packaged robot: a free-floating virtual wrist per hand plus a dexterous hand. The wrist takes world-pose targets, the fingers position targets |
| Task | A demo and a robot assembled into one physics model, sealed with a `task_id`. It is the same for every method: no control rate, no evaluation settings |
| Suite / case | A suite is the ordered list of tasks every method receives; each entry is a case, named `<dataset>/<sequence>/<robot>` |
| Condition | `sim`: nominal physics with a tiny seeded object disturbance. `sim-dr`: the same disturbance plus common observation noise, latency and physics randomization. `method-sim` (self-reported, never ranked): the method's own-simulator rollout of the same artifact, imported and scored by the benchmark |
| Evaluation seed / episode | One rollout of a task under a condition. A run evaluates several seeds in lockstep, one independent physics world (episode) per seed |
| Metric spec | The frozen scoring protocol for a task |
| Batch | A directory in `runs/evaluation/` holding the tasks, rollouts and reports of one evaluation |
| Release | A curated result set in `runs/results/`: a fixed grid of cases × methods × conditions, filled cell by cell from reports, then frozen for the paper |

Demo, robot, task and suite packages are content-addressed: their id is a hash of their files, and every
read re-checks it, so a modified package is rejected rather than silently evaluated.

## How it works

```text
dataset ─ preprocess-human-demo ─► demo ─┐
                 prepare-robot ─► robot ─┴─ prepare-task / prepare-suite ─► task / suite
                                                                  │
   your controller (own process) ◄── h2r-evaluation-v2 ──► evaluate-server
                                                                  │ rollouts (true state, 30 Hz grid)
         prepare-metrics ─► metric spec ─► summarize-evaluations ─┴─► report ─► dashboard / release
```

- **Inputs** (`h2r_bench.preprocess`, `h2r_bench.robots`, `h2r_bench.suite`) turn raw datasets and robot
  assets into sealed packages. All five datasets produce the same file layout, keys and array names.
- **`h2r_io`** (`packages/h2r-io/`, NumPy only) is the single reader for these packages and the client side
  of the protocol. Methods install it as the package `h2r-io` instead of installing the bench.
- **Evaluation** (`h2r_bench.evaluation`): `evaluate-server` loads one task, owns the physics world
  through a backend (MuJoCo on CPU or MJWarp on GPU), and serves one controller connection over a Unix
  socket. Messages are length-prefixed JSON; all seeds of a run step in lockstep. The server records the
  true state on a common 30 Hz grid, independent of the method's control period.
- **Scoring** is a separate step over the recorded rollouts: `declare-evaluation` fixes the expected set
  of trajectories before running, so missing or crashed runs stay in the denominator.

Design rationale and trade-offs are in [docs/dev/design.md](docs/dev/design.md), the module map and call
chains in [docs/dev/architecture.md](docs/dev/architecture.md), package formats in
[docs/formats.md](docs/formats.md) and the protocol in [docs/evaluation-protocol.md](docs/evaluation-protocol.md)
(all Chinese). [docs/README.md](docs/README.md) indexes every document by reader: users and developers.

## Install

Linux x86_64, Python 3.11 and [uv](https://docs.astral.sh/uv/). A CUDA GPU is optional; it is
only needed for the batched `mjwarp` backend, which has not been re-verified on the current UniSim
(see [evaluation](docs/evaluation.md#环境与运行)). UniSim is pinned to a git commit in `pyproject.toml`, so the
install needs access to GitHub. The `evaluation` extra still installs MJWarp and a CUDA
build of PyTorch on CPU-only machines (several GB).

```bash
git clone git@github.com:DexRetargetBench/h2r-bench.git && cd h2r-bench
uv sync --locked --extra evaluation --extra viser
source .venv/bin/activate
h2r-bench --help
```

Optional extras: `video` (MP4 export), and `preprocess` plus `arctic` / `oakink2` / `hot3d` / `taco` / `dexterhand`
for [preprocessing full datasets](#full-datasets).

## Quickstart

Evaluate the example controller on one task of the example suite. The suite is generated, not shipped:
fetch one dataset, preprocess it, and assemble the suite (the example sequence is a redistributable
TACO recording; ARCTIC/HOT3D examples need their own licensed data, see [docs/dataset/](docs/dataset/)):

```bash
# 0. Data: raw TACO + MANO, then build the example suite (needs the taco/preprocess extras above).
uv run --extra data h2r-bench download-data --dataset taco --kind raw
export H2R_TACO_ROOT=$PWD/h2r-data/raw/taco H2R_MANO_ROOT=/path/to/mano/models
SUITE=$(h2r-bench prepare-suite suite_version=v0.1 suite=examples)

# 1. Pick the task of the example suite.
TASK=$SUITE/tasks/taco/seq_20230930_121/vw_free_sharpa_wave

# 2. Create a batch and freeze the task's metric spec.
BATCH=$(h2r-bench create-evaluation-batch --label quickstart)
h2r-bench prepare-metrics task="$TASK" batch="$BATCH" name=pour

# 3. Declare what will be evaluated (here: sim, 2 evaluation seeds). Relative --task / --spec paths
#    are resolved inside the batch.
h2r-bench declare-evaluation --batch "$BATCH" --method hold-pose --case pour \
  --task "$PWD/$TASK" --spec inputs/metric-specs/pour --run-prefix pour-hold \
  --backend mujoco --modes sim --seeds 0 1

# 4. Start the physics server, then connect the example controller.
h2r-bench evaluate-server task="$TASK" spec="$BATCH/inputs/metric-specs/pour" \
  mode=sim backend=mujoco 'seeds=[0,1]' socket=/tmp/h2r-quickstart.sock \
  batch="$BATCH" name=pour-hold-sim video.enabled=false &
until [ -S /tmp/h2r-quickstart.sock ]; do sleep 1; done   # server is ready
python examples/clients/hold_pose.py --socket /tmp/h2r-quickstart.sock --method hold-pose
wait

# 5. Score and browse.
h2r-bench summarize-evaluations --batch "$BATCH"
h2r-bench view-evaluation-results --root runs/evaluation   # http://127.0.0.1:11119
```

The example controller only holds its hands above the table, so the task fails (SR 0%). That is
expected: it shows the full pipeline, which your method replaces at step 4. In this clip nothing
supports the cup, so it falls and both episodes end early with `object_deviation`. The report is in
`$BATCH/reports/<timestamp>/results.md`; to replay the rollout in 3D:

```bash
h2r-bench view-evaluation --run "$BATCH/rollouts/pour-hold-sim" --task "$TASK" --seed 0   # viser
```

### Example suite

The example suite ([format](docs/formats.md#suite), Chinese) holds one redistributable sequence —
`prepare-suite suite_version=v0.1 suite=examples` regenerates it under `runs/suites/`:

| Case | Task |
| --- | --- |
| `taco/seq_20230930_121/vw_free_sharpa_wave` | Pour from a cup into a bowl |

To evaluate one method on every task of a suite, declare the whole suite, which also freezes one
metric spec per case, then run the cases in suite order:

```bash
h2r-bench declare-evaluation --batch "$BATCH" --suite "$SUITE" --method hold-pose \
  --backend mujoco --modes sim --seeds 0
h2r-bench list-suite "$SUITE" | while IFS=$'\t' read -r CASE TASK; do   # case_id <TAB> task directory
  NAME=$(echo "$CASE" | tr '/+' '-_')                                   # the name used for spec and rollout
  h2r-bench evaluate-server task="$TASK" spec="$BATCH/inputs/metric-specs/$NAME" \
    mode=sim backend=mujoco 'seeds=[0]' socket=/tmp/h2r-suite.sock \
    batch="$BATCH" name="hold-pose-$NAME-sim" video.enabled=false &
  until [ -S /tmp/h2r-suite.sock ]; do sleep 1; done
  python examples/clients/hold_pose.py --socket /tmp/h2r-suite.sock --method hold-pose < /dev/null
  wait
done
h2r-bench summarize-evaluations --batch "$BATCH"
```

## Plug in your method

1. **Read the inputs.** One task directory holds everything: the demo gives MANO hand parameters, joints
   and vertices plus object part poses at 30 Hz, and the robot package gives `robot.xml`. Read it with the
   `h2r_io` loader, build your own references, and train or plan in any simulator.
2. **Write a controller.** Copy [examples/clients/hold_pose.py](examples/clients/hold_pose.py)
   (standard library only) and replace `initial_pose` and `next_targets`. Your controller reads
   `hello`, sends one `start` with an initial pose, then answers each `frames` with joint targets for
   every active episode.
3. **Declare your control period.** Tasks run physics at 300 Hz by default. Your controller states its
   own control period in `start` (`requirements.control_dt_s`); it must be a whole number of physics
   steps.
4. **Evaluate.** Declare the default pair, `method-sim` and `sim`. Import your method’s own rollout,
   run the evaluation server for `sim`, then summarize both. Request `sim-dr` explicitly for a DR experiment.

The full message reference, rules and common errors are in
**[docs/integrate-a-method.md](docs/integrate-a-method.md)**.

## Rules

- Your controller sends only joint targets (positions, or a wrist pose where the robot's
  `joint_controls` say so). It cannot set object or robot state, apply forces,
  reset, or end episodes.
- The task fixes the reference, object, robot and initial object state; the evaluation fixes the physics
  step, the initial-penetration threshold and the disturbances for all methods. Methods may use their
  own internal references, but scoring uses the common one.
- Read only the bodies you declare in `start`. Under `sim-dr`, observations are noisy and delayed.
- Every declared trajectory counts. Crashes, timeouts and rejected initial poses score as failures.

## Metrics

| Metric | Definition | Trajectories |
| --- | --- | --- |
| SR (%) | Every 30 Hz frame: mean object-surface error ≤ 5 cm, each part's orientation error ≤ 30°, each hinge ≤ 30°, and the rollout is complete | All declared |
| AUC10-All (%) | Area under the ADD accuracy curve up to 10 cm (object surface points) | All declared |
| AUC10-SR (%) | Same, successful trajectories only | Successful |
| Object position / orientation, articulation, surface position / velocity | Mean tracking errors | Successful |
| Wrist translation / rotation and finger joint acceleration | RMS magnitude of acceleration for each component (m/s² for translation, rad/s² for rotation and joints) | Successful |
| Wrist translation / rotation and finger joint jerk | Smoothness of the robot motion (lower is smoother) | Successful |
| Hand keypoint jerk (m/s³) | RMS jerk of the world positions of each hand's keypoints (wrist and four points along every finger); one number for the motion of the whole hand | Successful |
| CCR (events per finger per second) | Finger–object touches and dropouts lasting 33.3–200 ms over the full task, from the physical solve of every step; shorter breaks of the contact model are absorbed (33.3–100 ms in the sensitivity table) | Successful, with contact |
| Contact force fluctuation (1/s) | Rate of change of each loaded finger's 33.3 ms mean force, relative to that force | Successful, with contact |
| Contact coverage (%) and grip force (× object weight) | How much of the task a finger touches the target, and how hard the fingers press relative to its weight; context, not ranked | Successful |
| Processing time (×) | Successful build time (preparation and training, CPU and GPU stages, timed with `time-stage`) per second of human input; failed attempts and evaluation rollouts excluded; "unrecorded" without build records | All declared sequences |

Reports group the metrics as Tracking Accuracy (SR to surface velocity), Efficiency (processing time) and
Action Quality (acceleration, jerk and the contact metrics). Results are averaged over sequences within each evaluation seed, then reported as mean ± std over
seeds; processing time pools build seconds over human seconds and has no seed spread. Details: [docs/evaluation-metrics.md](docs/evaluation-metrics.md) (Chinese).

## Viewing results

```bash
h2r-bench view-evaluation-results --root runs/evaluation        # dashboard: datasets × methods (newest release by default)
h2r-bench view-evaluation --run "$BATCH/rollouts/<run name>" --seed 0   # 3D replay (viser); --task overrides the recorded task path
```

The dashboard shows a dataset/sequence × method matrix, per-sequence and per-method pages, every evaluation
seed with its failure reason, and recorded videos. By default it shows the newest release from
`runs/results/` (`create-release`, `add-to-release`, `freeze-release`): only its selected results, with empty
cells marked. `All reports` switches to every scored report with the newest result per cell. Releases are
described in [docs/evaluation.md](docs/evaluation.md#结果发布release) (Chinese). MP4 export is
described in [docs/evaluation-video.md](docs/evaluation-video.md) (Chinese).

## Suite versions

Everything that decides task content — which sequences, their settings, scene physics, robot
configurations and robot model files — belongs to one suite version, the directory `suites/<version>/`.
Every command that builds demos, robots or suites names its version explicitly (`suite_version=v0.1`;
there is no default). Released versions stay side by side; the same content gives the same `demo_id`,
`robot_id` and `task_id` in every version. The released `v0.0` (suite `h2r_suite_v0.0`) can only be
rebuilt and read on the tag `suite/v0.0`; the current code builds `v0.1`, which is still in development
(no `release.json` yet). See [docs/suites.md](docs/suites.md) (Chinese).

## Full datasets

The full `v0.1` suite has 50 sequences: 10 `included` ones each of ARCTIC, OakInk2, HOT3D, TACO and DexterHand,
listed in `suites/v0.1/preprocess/<dataset>/sequences.yaml`, each paired with the version's robot (50 tasks). One command downloads TACO, OakInk2 and
DexterHand (raw recordings from their official publishers at pinned revisions, plus the bench's
preprocessed demo packages for training); ARCTIC and HOT3D follow their official registration flow
below. See [docs/dataset/hf.md](docs/dataset/hf.md) (Chinese):

```bash
uv run --extra data h2r-bench download-data --kind raw demos
export H2R_TACO_ROOT=$PWD/h2r-data/raw/taco H2R_OAKINK2_ROOT=$PWD/h2r-data/raw/oakink2
export H2R_DEXTERHAND_ROOT=$PWD/h2r-data/raw/dexterhand
# ARCTIC / HOT3D: accept their licenses and prepare local copies (docs/dataset/).
```

Full manual control — downloading from the official sources, accepting their licenses
([ARCTIC](https://arctic.is.tue.mpg.de/) (also needs [MANO](https://mano.is.tue.mpg.de/) and
the object URDFs in `rsc/arctic` of [ArtiGrasp](https://eth-ait.github.io/artigrasp/)),
[OakInk2](https://github.com/oakink/OakInk2), [HOT3D](https://github.com/facebookresearch/hot3d),
[TACO](https://github.com/leolyliu/TACO-Instructions) and
[DexterHand](https://huggingface.co/datasets/pku-mocca/DexterHand)) — stays available: which files to
download and how to unpack them is described in [docs/dataset/](docs/dataset/) (Chinese). Then:

```bash
uv sync --locked --extra evaluation --extra preprocess \
  --extra arctic --extra oakink2 --extra hot3d --extra taco --extra dexterhand
export H2R_MANO_ROOT=/data/mano            # contains MANO_LEFT.pkl, MANO_RIGHT.pkl
export H2R_ARCTIC_ROOT=/data/arctic H2R_ARTIGRASP_ROOT=/data/artigrasp/rsc/arctic
export H2R_OAKINK2_ROOT=/data/oakink2 H2R_HOT3D_ROOT=/data/hot3d H2R_TACO_ROOT=/data/taco
export H2R_DEXTERHAND_ROOT=/data/dexterhand

h2r-bench preprocess-human-demo suite_version=v0.1 dataset=arctic profile=s01-box_use_01
h2r-bench preprocess-human-demo suite_version=v0.1 dataset=oakink2 \
  profile=scene_02__A007++seq__79e821de8b915a202231__2023-04-19-09-48-20__st01
h2r-bench preprocess-human-demo suite_version=v0.1 dataset=hot3d profile=P0001_a9d6c83d_seg017
h2r-bench preprocess-human-demo suite_version=v0.1 dataset=taco profile=seq_20230930_121
h2r-bench preprocess-human-demo suite_version=v0.1 dataset=taco batch=true    # every sequence in the dataset's `included` list
```

Each command prints the generated demo directory
(`runs/preprocess/demos/<dataset>/<profile>/<first 12 characters of the recipe key>/`).
`h2r-bench prepare-suite suite_version=v0.1` does this for every included sequence of all five datasets, prepares the
robot packages and assembles the full suite under `runs/suites/`; `prepare-suite suite_version=v0.1 suite=examples`
regenerates the example suite. Sequences are preprocessed in parallel (`workers`, default 40). Collision
decomposition takes a few minutes per object the first time; the result is cached in `runs/cache/collision/`
and reused by every later run, whatever its output directory.
DexterHand clips are 20 s of left-hand in-hand manipulation: only the left hand takes part and is scored,
while the v0.1 robot packages always carry both hands.
Per-dataset notes are in [docs/preprocess/](docs/preprocess/) (Chinese).

## Scope

- **Conditions:** Independent evaluation uses `sim` on MuJoCo (CPU) or MJWarp (GPU), with `sim-dr` available on request. MotrixSim (`sim2sim`) is
  experimental. `method-sim` reports each method's rollout in its own simulator alongside the independent evaluation
  ([integrate-a-method.md](docs/integrate-a-method.md#5-your-methods-own-simulator-rollout-self-reported)).
- **Robots:** `vw_free_sharpa_wave` in suite v0.1: two Sharpa Wave hands, each on one free joint commanded by its
  world wrist pose and driven by a pose servo ([docs/robots.md](docs/robots.md)). v0.0's six-joint virtual wrist
  `vw_xyz_sharpa_wave` is retired; it remains available on the tag `suite/v0.0`.
- **Baselines:** FlashCHORD, SPIDER, ConTrack, ManipTrans and FlashDexRetarget have controllers in forks
  of their own repositories that read task directories and speak `h2r-evaluation-v2`; setup, commands
  and verified scope are in [docs/methods/](docs/methods/) (Chinese). They were verified on v0.0's
  `vw_xyz_sharpa_wave`; none is adapted to `vw_free_sharpa_wave` yet.

## Repository layout

```text
src/h2r_bench/   preprocessing, robots, task/suite assembly, evaluation server, scoring, dashboard
packages/h2r-io/ the h2r-io package: package reader and protocol client (NumPy only), installed by methods
suites/          one directory per suite version (sequences, preprocessing, scene physics, robots); _meshes/ shared
conf/            tool settings and the evaluation protocol (Hydra: entry points, evaluation, metrics, DR, video)
examples/        the reference controller (hold_pose.py) and protocol clients
docs/            user guides and reference (index: docs/README.md); docs/dev/ for developers
tests/           unit and integration tests, grouped like src/h2r_bench/
```

## Development

```bash
uv sync --locked --group dev --extra evaluation --extra preprocess --extra hot3d --extra viser --extra video
uv run ruff check .
pytest -q
```

Tests that need an optional dependency that is not installed (for example `coacd` or `mujoco_warp`)
are skipped.
