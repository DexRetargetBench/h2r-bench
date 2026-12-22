<h1 align="center">DexRetargetBench</h1>

<h3 align="center">A benchmark for physical human-to-robot retargeting of dexterous hand-object interaction</h3>

<p align="center">English | <a href="README_zh.md">简体中文</a></p>

<p align="center">
  <a href="https://dexretargetbench.github.io"><img src="https://img.shields.io/badge/project-page-brightgreen?logo=googlechrome&logoColor=white" alt="Project Page"></a>
  <a href="docs/README.md"><img src="https://img.shields.io/badge/docs-read-blue?logo=readthedocs&logoColor=white" alt="Documentation"></a>
</p>

DexRetargetBench is a benchmark for **physical human-to-robot retargeting** of hand-object interaction. Given a
human hand-object demonstration, a method must drive a simulated robot hand so that the object follows the
demonstrated motion. The bench fixes the demonstration, robot and physics, runs your controller in closed loop and
scores what actually happened in simulation. Its code is the Python package and command-line tool `h2r-bench`.

```text
human demo ──► your method (own repo, env and simulator): IK, training, planning ...
                   │ controller process
                   ▼ Unix socket: observations <-> joint targets
        h2r-bench physics server (MuJoCo / MJWarp) ──► rollout ──► metrics ──► dashboard
```

The bench owns the tasks and the evaluation. Your algorithm, training and dependencies stay in your repository;
the bench only needs a controller process that speaks a small socket protocol.

## 💡 Concepts

- **Demo**: a preprocessed demonstration: hand and object reference, object meshes, physics scene.
- **Robot**: a packaged robot: dexterous hands, what carries them, and how each joint is commanded ([docs/robots.md](docs/robots.md)).
- **Task**: one demo and one robot assembled into one physics model, sealed with a `task_id`; the same for every method.
- **Task set / suite version**: a group of demonstrations chosen by one rule, released in versions
  (`suites/<version>/`); each version builds one suite.
- **Suite / case**: the ordered list of tasks every method receives. Each entry is a case: a named slot
  `<dataset>/<sequence>/<robot>` holding one task. Results are compared by case; the `task_id` confirms that the task is the same.

## 📦 Install

Linux x86_64, Python 3.11 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/DexRetargetBench/h2r-bench.git && cd h2r-bench
uv sync --locked --extra evaluation --extra preprocess --extra viser
source .venv/bin/activate
h2r-bench --help
```

The `video` extra adds MP4 export.

## 🚀 Quickstart

Evaluate the example controller on the example task. Everything it needs is in this repository: a preprocessed TACO
demonstration in `examples/demos/` and the robot of suite version v0.4.

**1. Task.** Create an evaluation batch, prepare the robot and assemble the task:

```bash
BATCH=$(h2r-bench create-evaluation-batch --label quickstart)
ROBOT=$(h2r-bench prepare-robot suite_version=v0.4)
h2r-bench prepare-task --demo examples/demos/taco/seq_20230930_121 --robot "$ROBOT" \
  --output "$BATCH/inputs/tasks/pour"
TASK=$BATCH/inputs/tasks/pour
```

**2. Method.** A real method does its own work (IK, training, planning) elsewhere and ends up with a controller.
Here we use the example controller, which only holds the hands above the table:

```bash
METHOD=hold-pose
CONTROLLER=examples/clients/hold_pose.py
```

**3. Evaluation.** Freeze the metrics, declare what will be evaluated, then run the physics server and connect the
controller:

```bash
h2r-bench prepare-metrics task="$TASK" batch="$BATCH" name=pour
h2r-bench declare-evaluation --batch "$BATCH" --method "$METHOD" --case pour \
  --task inputs/tasks/pour --spec inputs/metric-specs/pour --run-prefix pour-hold \
  --backend mujoco --modes sim --seeds 0 1

h2r-bench evaluate-server task="$TASK" spec="$BATCH/inputs/metric-specs/pour" \
  mode=sim backend=mujoco 'seeds=[0,1]' socket=/tmp/h2r-quickstart.sock \
  batch="$BATCH" name=pour-hold-sim video.enabled=false &
until [ -S /tmp/h2r-quickstart.sock ] || ! kill -0 $! 2>/dev/null; do sleep 1; done
python "$CONTROLLER" --socket /tmp/h2r-quickstart.sock --method "$METHOD"
wait

h2r-bench summarize-evaluations --batch "$BATCH"
```

The example controller never touches the object, so the task fails (SR 0%); AUC10-All is still about 60% because
the untouched object stays near its reference for much of the clip. Your method replaces step 2. The report is in
`$BATCH/reports/<timestamp>/results.md`. A rerun needs a new batch. Building tasks from the raw datasets is covered
in [docs/suites/](docs/suites/README.md), evaluating a whole suite in
[docs/evaluation/README.md](docs/evaluation/README.md).

## 🔌 Plug in your method

1. Read the task with the `h2r_io` loader (`packages/h2r-io/`, NumPy only; methods install it instead of the bench),
   then build your references and train or plan in any simulator.
2. Write a controller: copy [examples/clients/hold_pose.py](examples/clients/hold_pose.py) and replace
   `initial_pose` and `next_targets`. It declares its own control period in `start`.
3. Evaluate: by default `method-sim` (your own simulator's rollout, imported) and `sim` (the bench's physics).

The full guide is [docs/integrate-a-method.md](docs/integrate-a-method.md). To list your results on the project
page leaderboard, see [docs/evaluation/leaderboard.md](docs/evaluation/leaderboard.md).

## ⚖️ Rules

- The controller sends only joint targets (or a wrist pose where the robot says so). It cannot set object or
  robot state, apply forces, reset or end episodes.
- The task fixes reference, object, robot and initial object state; the evaluation fixes physics and disturbances
  for all methods. Scoring always uses the common reference.
- Read only the bodies you declare in `start`.
- Every declared trajectory counts. Crashes, timeouts and rejected initial poses score as failures.

The full rules are in [docs/evaluation/protocol.md](docs/evaluation/protocol.md).

## 📊 Metrics

- **Success**: whether the task succeeded, judged on the objects alone or together with the hands' distance from the human hand, at every frame or on task averages.
- **Object Tracking**: how closely the objects follow the reference (ADD-AUC, tracking errors).
- **Human Hand Fidelity**: how far the robot hand is from the human hand (fingertips, wrist position and orientation); a reference, not ranked.
- **Action Quality**: how the robot moves and touches (wrist and finger smoothness, contact chattering, contact force fluctuation).
- **Efficiency**: build time (preparation and training) per second of human demonstration.

Definitions and units: [docs/evaluation/metrics.md](docs/evaluation/metrics.md).

## 👀 Viewing results

```bash
h2r-bench view-evaluation-results --root runs/evaluation             # dashboard at http://127.0.0.1:11119
h2r-bench view-evaluation --run "$BATCH/rollouts/pour-hold-sim" --seed 0   # 3D replay (viser)
```

Releases and the dashboard are described in [docs/evaluation/README.md](docs/evaluation/README.md), videos in
[docs/evaluation/video.md](docs/evaluation/video.md).

## 🧩 Task sets

| Task set | Latest version | Tasks | Datasets |
| --- | --- | --- | --- |
| [Set 1: 50 diverse and challenging tasks](docs/suites/set1.md) | `v0.4` (leaderboard) | 50 | ARCTIC, OakInk2, HOT3D, TACO, DexterHand |
| [Set 2: large-scale HOT3D, TACO and OakInk2 segments](docs/suites/set2-v0.0.md) | `set2-v0.0` (in development) | 8,013 | HOT3D, TACO, OakInk2 |
| [Set 3: Dexify's large-scale tasks](docs/suites/set3.md) | `set3-v0.1` | 10,037 | DexCanvas, TACO, HOT3D, OakInk2, HRDexDB |

You build a suite from the raw datasets; each set's page lists the data it needs, how to build it and how to check
it against the release. Every command that builds demos, robots or suites names its version
(`suite_version=v0.4`). Versions and their naming are described in [docs/suites/](docs/suites/README.md).

## 🎯 Scope

- **Evaluation modes**: `sim` on MuJoCo (CPU) or MJWarp (GPU), `sim-dr` on request, and `method-sim`, the method's
  own simulator rollout reported alongside.
- **Robots**: `vw_free_sharpa_wave` in every task set, two Sharpa Wave hands on free-floating virtual wrists.

## 📚 Related work

Methods for physical retargeting of hand-object interaction:

| Method | Paper | Links |
| --- | --- | --- |
| ManipTrans | ManipTrans: Efficient Dexterous Bimanual Manipulation Transfer via Residual Learning | [🌐 Project](https://maniptrans.github.io/) · [📄 arXiv](https://arxiv.org/abs/2503.21860) |
| DexMachina | DexMachina: Functional Retargeting for Bimanual Dexterous Manipulation | [🌐 Project](https://project-dexmachina.github.io) · [📄 arXiv](https://arxiv.org/abs/2505.24853) |
| SPIDER | SPIDER: Scalable Physics-Informed Dexterous Retargeting | [🌐 Project](https://jc-bao.github.io/spider-project/) · [📄 arXiv](https://arxiv.org/abs/2511.09484) |
| ConTrack | ConTrack: Constrained Hand Motion Tracking with Adaptive Trade-off Control | [🌐 Project](https://www.lyt0112.com/projects/ConTrack) · [📄 arXiv](https://arxiv.org/abs/2606.03177) |
| TopoRetarget | TopoRetarget: Interaction-Preserving Retargeting for Dexterous Manipulation | [🌐 Project](https://toporetarget2026.github.io/TopoRetarget/) · [📄 arXiv](https://arxiv.org/abs/2606.16272) |
| CHORD | Learning Dexterous Manipulation Using Contact Wrench Guidance from Human Demonstration | [🌐 Project](https://nvidia-isaac.github.io/video_to_data/chord/) · [📄 arXiv](https://arxiv.org/abs/2607.00033) |
| REGRIND | A Minimalist Retargeting-Guided Reinforcement Learning Recipe for Dexterous Manipulation | [🌐 Project](https://www.yunhaifeng.com/REGRIND/) · [📄 arXiv](https://arxiv.org/abs/2607.11874) |
| FlashDexRetarget | FlashDexRetarget: Accelerating Dexterous Manipulation Data Generation through Multi-Motion Retargeting | [🌐 Project](https://holiday-robot.github.io/FlashDexRetarget/) · [📄 arXiv](https://arxiv.org/abs/2610.01849) |
| GNR | Generative Neural Retargeting for Human-to-Robot Dexterous Manipulation | [🌐 Project](https://yy-gx.github.io/GNR/) · [📄 arXiv](https://arxiv.org/abs/2610.12440) |
| DexMimic | DexMimic: A Generalist Dexterous Hand-Object Tracking Policy via Value-Guided Reset Allocation | [🌐 Project](https://zhexiluo.github.io/DexMimic/) · [📄 arXiv](https://arxiv.org/abs/2610.19089) |
| DexDuet | DexDuet: Learning Contact-Preserving Bimanual Dexterity from Human Demonstrations | [🌐 Project](https://rcl-robotics.github.io/Dexduet.io/) · [📄 arXiv](https://arxiv.org/abs/2611.30495) |
| DexLink | DexLink: Synthesizing Dexterous Behaviors from Chained Hand-Object Poses | [🌐 Project](https://dex-link.github.io/) · [📄 arXiv](https://arxiv.org/abs/2611.34936) |
| Dexify | Dexify: Dexterous Hand-Object Retargeting Made Easy with a Differentiable World Model | [🌐 Project](https://sanbens.github.io/dexify/) · [📄 arXiv](https://arxiv.org/abs/2611.41056) |
| Toccata | Toccata: Scaling Dexterous Hand-Object Tracking with Physics Simulation Gradients | [📄 arXiv](https://arxiv.org/abs/2612.06199) |
| ContactForge | ContactForge: Amortizing Dexterous Skill Learning via a Shared Contact-Centric World Model | [🌐 Project](https://contactforge.github.io/) · [📄 arXiv](https://arxiv.org/abs/2612.11705) |

## 🗂️ Repository layout

```text
src/h2r_bench/   preprocessing, robots, task/suite assembly, evaluation server, scoring, dashboard
packages/h2r-io/ package reader and protocol client for methods (NumPy only)
suites/          one directory per suite version
conf/            tool settings and the evaluation protocol (Hydra)
examples/        the example controller and an example demo package
docs/            documentation (index: docs/README.md)
tests/           tests
```

## 🛠️ Development

```bash
uv sync --locked --group dev --extra evaluation --extra preprocess --extra viser --extra video
uv run ruff check .
pytest -q
```
