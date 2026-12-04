# Architecture

This repository owns the common inputs, the tasks, the physical evaluation and the scoring. Method algorithms and runtimes live in their own repositories and connect through the [evaluation protocol](../evaluation/protocol.md). Usage starts from the [README](../../README.md); design reasons are in [design.md](design.md).

## Layout

```text
src/h2r_bench/
  cli.py, config.py   # command routing; locating conf/ and suites/<version>/
  hydra_cli.py        # runs a Hydra configuration as an h2r-bench subcommand
  console.py          # keeps stdout for a command's result line
  data/               # download-data: official raw data at pinned revisions
  preprocess/         # common demonstrations, scenes, quality, demo viewer
  robots/             # robot packages, scene assembly, robot viewer
  evaluation/         # tasks, evaluation server, conditions, recording, scoring, reports, releases, viewers
      backends/       # physics stepping through UniSim (MuJoCo / MJWarp; experimental MotrixSim)
  suite.py            # prepare-suite / freeze-suite-version
packages/h2r-io/        # h2r_io: the only reader of demo / robot / task / suite, plus the protocol client
suites/<version>/       # inputs that determine package content (docs/suites/README.md)
suites/_meshes/         # robot meshes shared by all versions
conf/                   # settings that do not change packages (evaluation, metrics, video, DR, viewers)
examples/               # minimal protocol client (clients/) and one example demo package (demos/)
tests/                  # grouped by the modules above
```

Settings that change a demo, robot or task package live in `suites/<version>/` (see [suites](../suites/README.md)); everything else lives in `conf/`. Run outputs go to `runs/`, which is not checked in.

## Data flow

```text
download-data            official raw data (TACO, OakInk2, DexterHand)
preprocess-human-demo    raw data -> demo package
prepare-robot            suites/<version>/robot -> robot package
prepare-task             demo + robot -> task package   (prepare-suite: all cases of a version)
prepare-metrics          task -> metric spec
declare-evaluation       methods, cases, seeds and condition -> evaluation set
evaluate-server          task + method controller (socket) -> rollout records
import-method-rollout    method's own-simulator rollout -> method-sim rollout
score-evaluation         spec + records -> per-trajectory scores
summarize-evaluations    evaluation set -> summary.json, results.md
create-release, add-to-release, freeze-release    reports -> release
view-evaluation-results  reports and releases -> dashboard
```

The package formats are in [formats.md](../formats.md), the conditions and recording rules in [evaluation/protocol.md](../evaluation/protocol.md), the metrics in [evaluation/metrics.md](../evaluation/metrics.md).

```mermaid
flowchart LR
    D[Common demonstrations and assets] --> T[Fixed task and robot]
    T --> M[External method: preparation, training, controller]
    T --> E[bench physical evaluation]
    E -->|permitted observations| M
    M -->|joint targets| E
    E --> R[Rollout]
    T --> S[Common scoring]
    R --> S
```

## Module responsibilities

**`packages/h2r-io/` (`h2r_io`).** Reads and verifies the four package kinds, provides the joint groups and column layout, the MANO decoder, the method rollout package format and the protocol client. Depends only on NumPy, so methods use it without installing bench. See [formats.md](../formats.md).

**`preprocess/`.** One pipeline for all datasets (`pipeline.py`) with per-dataset adapters (`arctic/`, `oakink2/`, `hot3d/`, `taco/`, `dexterhand/`); dataset differences exist only in the adapters. The shared modules cover MANO conversion, resampling to the common clock, table placement, quality and admission, supports and static environment, object physics, collision geometry (`collision_geometry.py`) and object penetration checks (`penetration.py`), the MJCF scene, and writing the demo package. `visualization/` holds the read-only demo viewer and ARCTIC RGB video. See [preprocess.md](../preprocess.md).

**`robots/`.** `model.py` extracts the selected hands from a version's robot model and seals a robot package; `assembly.py` combines a demo scene and a robot into a task scene; `viewer.py` is a kinematic robot viewer. See [robots.md](../robots.md).

**`suite.py`.** Builds the demos, robots and tasks of a suite version and seals the suite; `freeze-suite-version` writes `release.json` for a finished version.

**`evaluation/`**, by group:

| Group | Modules | Responsibility |
| --- | --- | --- |
| Tasks | `task.py`, `initialization.py` | Assemble and load task packages; initial-state penetration admission |
| Server | `cli.py`, `server.py`, `protocol.py` | `evaluate-server`, socket handshake and timeouts |
| Conditions | `conditions.py`, `execution_config.py`, `declaration.py`, `layout.py` | Condition identity shared by declaration, run, scoring and release; batch directories and manifests |
| Episode | `episode.py`, `observations.py`, `randomization.py`, `contacts.py`, `base_profile.py` | Per-seed lifecycle, controller observations, DR and seed disturbance, contact sensing, mobile base reference |
| Physics | `backends/` (`unisim.py`, `physics_randomization.py`) | All physics stepping and all UniSim code, including the per-world physical DR; the rest of `evaluation` uses MuJoCo only for compilation, forward kinematics and the initial collision check |
| Experimental physics | `backends/` (`cpu.py`, `unisim_cpu.py`, `backend_config.py`) | sim2sim on MotrixSim: model conversion, explicit source servo, state mapping and the native settings of `conf/evaluation/backends/motrix.yaml` ([sim2sim.md](sim2sim.md)) |
| Records | `recording.py`, `method_rollout.py` | Rollout record format on the common grid; import of `method-sim` rollouts |
| Scoring | `specification.py`, `metrics.py`, `scoring.py` | Seal the metric spec; compute per-trajectory metrics from the records |
| Reports | `aggregate.py`, `reporting.py`, `comparison.py`, `resources.py` | Aggregation over the declared set, Markdown report, cross-batch comparison, build timing (`time-stage`) |
| Releases | `release.py` | Fixed result tables filled from checked reports, then frozen |
| Viewers | `visualization/` | Results dashboard, per-seed replay, offline rollout videos ([evaluation/video.md](../evaluation/video.md)) |

**`data/`.** Download of the official raw data at pinned revisions ([download](../datasets/download.md)).

## Dependency direction

`preprocess` does not depend on `robots` or `evaluation`. `robots.assembly` consumes a demo scene and a robot package; `evaluation` consumes only sealed tasks. Every package is read through `h2r_io`, by bench and by methods alike. External methods read tasks through `h2r_io`, keep IK, training and checkpoints on their side, and connect their controller to `evaluate-server` ([integrate a method](../integrate-a-method.md)).

Dependencies are locked by `pyproject.toml` and `uv.lock`; installation and tests are in the [README](../../README.md).
