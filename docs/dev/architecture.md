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
  robots/             # robot packages, scene assembly, robot viewer, placement viewer of fixed robots
  evaluation/         # tasks, evaluation server, conditions, recording, scoring, reports, releases, viewers
      backends/       # physics stepping through UniSim (MuJoCo / MJWarp)
  media/              # project page media: task scenes, 3D data, leaderboard rollout videos and tracks
  suite.py            # prepare-suite / freeze-suite-version / check-suite
  equivalence.py      # whether two builds of one recipe hold the same content
packages/h2r-io/        # h2r_io: the only reader of demo / robot / task / suite, plus the protocol client
suites/<version>/       # inputs that determine package content (docs/suites/README.md)
suites/_meshes/         # robot meshes shared by all versions
scripts/robots/         # one-off importers that copy an external robot model into a version and _meshes/
conf/                   # settings that do not change packages (evaluation, metrics, video, DR, viewers)
examples/               # minimal protocol client (clients/), one example demo package (demos/), and the
                        # leaderboard controller-image example and re-run script (submission/)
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
evaluate-suite           suite + method -> declared set, one evaluate-server per case (in parallel), report
import-method-rollout    method's own-simulator rollout -> method-sim rollout
score-evaluation         spec + records -> per-trajectory scores
summarize-evaluations    evaluation set -> summary.json, episodes.jsonl.gz, results.md
create-release, add-to-release, freeze-release    reports -> release
export-leaderboard       frozen release -> project page leaderboard data (JSON)
pack-submission          frozen release + cell rollouts + build records -> submission package (.tar.gz)
check-submission         submission package + suite -> checks and a re-scored report
check-artifacts          deployment artifact archive + submission package -> per-case coverage of the deployed files
view-evaluation-results  reports and releases -> dashboard
export-task-media        suite -> display scenes and their 3D copies for the project page
export-leaderboard-media frozen release + task scenes -> shown seed, video and 3D track per cell, manifest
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

**`preprocess/`.** One pipeline for all datasets (`pipeline.py`) with per-dataset adapters (`arctic/`, `oakink2/`, `hot3d/`, `taco/`, `dexterhand/`, `hrdexdb/`, `dexcanvas/`); dataset differences exist only in the adapters. The shared modules cover MANO conversion, resampling to the common clock, table placement, quality and admission, supports and static environment, object physics, collision geometry (`collision_geometry.py`) and object penetration checks (`penetration.py`), the MJCF scene, and writing the demo package. `visualization/` holds the read-only demo viewer and ARCTIC RGB video. A dataset may also have a segment list (`<dataset>/segments/segments.jsonl`, in development): one record per segment, from which `config.profile_config` composes a profile without a sequence file. For HOT3D, `hot3d/segments.py` selects the segments from whole recordings, `hot3d/segment_list.py` authors the list (with the support boxes of `hot3d/support_planes.py`) and builds every candidate to record its admission, and `hot3d/object_profiles.py` writes the nominal object physics; the rules are in `hot3d/segments.yaml`. `dexify/` turns Dexify's clip list into segment lists: `sources.py` maps a clip to its source sequence and reads it, `match.py` finds the clip's window and rigid transform from its hand joints, and `segment_list.py` writes the list with Dexify's support disks and masses and builds every candidate. See [preprocess.md](../preprocess.md).

**`robots/`.** `model.py` extracts the selected hands from a version's robot model and seals a robot package; `assembly.py` combines a demo scene and a robot into a task scene; `viewer.py` is a kinematic robot viewer, and `correspondence_viewer.py` adds the MANO hand of the bench's hand correspondence (`evaluation/correspondence.py`) to it. See [robots.md](../robots.md).

**`suite.py`.** Forwards `robot.physics.*` overrides to each robot build, assembles demos and robots into tasks and seals the suite with its train/test split (`split.json`) beside it. `freeze-suite-version` writes `release.json` for a finished version, and `check-suite` compares a built suite with it.

**`equivalence.py`.** Package ids name recipes, so the demo and robot builders compare each result with earlier builds of the same recipe and refuse one whose content changed beyond floating-point noise.

**`evaluation/`**, by group:

| Group | Modules | Responsibility |
| --- | --- | --- |
| Tasks | `task.py`, `initialization.py` | Assemble and load task packages; initial-state penetration admission |
| Server | `cli.py`, `server.py`, `protocol.py`, `suite_run.py` | `evaluate-server` sends the joint controls and nominal command delays from `Episodes.hello()` and handles socket timeouts. `evaluate-suite` optionally times one episode per case serially before running scored cases in parallel |
| Conditions | `conditions.py`, `execution_config.py`, `declaration.py`, `layout.py` | Condition identity shared by declaration, run, scoring and release; batch directories and manifests |
| Episode | `episode.py`, `observations.py`, `randomization.py`, `contacts.py`, `command_delay.py`, `base_profile.py` | Per-seed lifecycle, observations, DR and seed disturbance, contact sensing. Each physics tick, `episode.py` applies group command delays after action delivery and before the mobile base reference. |
| Physics | `backends/` (`unisim.py`, `physics_randomization.py`) | All physics stepping and all UniSim code, including the per-world physical DR; the rest of `evaluation` uses MuJoCo only for compilation, forward kinematics and the initial collision check |
| Records | `recording.py`, `method_rollout.py` | Rollout record format on the common grid; import of `method-sim` rollouts |
| Scoring | `specification.py`, `metrics.py`, `scoring.py` | Seal the metric spec; compute per-trajectory metrics from the records |
| Reports | `aggregate.py`, `reporting.py`, `comparison.py`, `resources.py` | Aggregation over the declared set, Markdown report, cross-batch comparison, build timing (`time-stage`) and validation and pooling of single-episode control times |
| Releases | `release.py`, `leaderboard.py`, `submission.py`, `artifacts.py` | Fixed result tables filled from checked reports, then frozen; export of a frozen release for the project page leaderboard; submission packages and their check; deployment artifact archives checked against a package's bindings and build records |
| Viewers | `visualization/` | Results dashboard, per-seed replay, offline rollout videos ([evaluation/video.md](../evaluation/video.md)) |

**`data/`.** Download of the official raw data at pinned revisions ([download](../datasets/download.md)).

**`media/`.** Display media for the project page; it reads sealed tasks and recorded rollouts and changes no
result. `task_scene.py` writes a task's display scene (camera, objects, hands), `web3d.py` its copy for the page's
3D viewer, `selection.py` the seed shown for each release cell, `rollout3d.py` the robot asset and a rollout's
track for the viewer, and `leaderboard_media.py` the videos (through the evaluation videos' renderer, from the
task scene's camera), tracks and manifests of a release ([leaderboard](../evaluation/leaderboard.md#rollout-media)).

## Dependency direction

`preprocess` does not depend on `robots` or `evaluation`. `robots.assembly` consumes a demo scene and a robot package; `evaluation` consumes only sealed tasks. Every package is read through `h2r_io`, by bench and by methods alike. External methods read tasks through `h2r_io`, keep IK, training and checkpoints on their side, and connect their controller to `evaluate-server` ([integrate a method](../integrate-a-method.md)).

Dependencies are locked by `pyproject.toml` and `uv.lock`; installation and tests are in the [README](../../README.md).
