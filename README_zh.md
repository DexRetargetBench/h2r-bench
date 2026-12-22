<h1 align="center">DexRetargetBench</h1>

<h3 align="center">面向灵巧手-物交互的物理人手到机器人重定向 benchmark</h3>

<p align="center"><a href="README.md">English</a> | 简体中文</p>

<p align="center">
  <a href="https://dexretargetbench.github.io"><img src="https://img.shields.io/badge/project-page-brightgreen?logo=googlechrome&logoColor=white" alt="Project Page"></a>
  <a href="docs/README.md"><img src="https://img.shields.io/badge/docs-read-blue?logo=readthedocs&logoColor=white" alt="Documentation"></a>
</p>

DexRetargetBench 是面向手-物交互的**物理人手到机器人重定向** benchmark。给定一段人手-物体示范，方法须驱动仿真中的机器人手，使物体跟随示范中的运动。bench 固定示范、机器人和物理，闭环运行你的控制器，并对仿真中实际发生的结果计分。它的代码是 Python 包与命令行工具 `h2r-bench`。

```text
人手示范 ──► 你的方法（自己的仓库、环境和 simulator）：IK、训练、规划 ...
                │ 控制器进程
                ▼ Unix socket：观测 <-> 关节目标
        h2r-bench 物理服务器（MuJoCo / MJWarp）──► rollout ──► 指标 ──► 看板
```

bench 负责任务和评估。你的算法、训练和依赖都留在自己的仓库里；bench 只需要一个用小型 socket 协议通信的控制器进程。

## 💡 概念

- **Demo**：预处理后的示范，包括手与物体参考、物体网格和物理场景。
- **Robot**：打包好的机器人，包括灵巧手、承载它们的部分以及每个关节的控制方式（[docs/robots.md](docs/robots.md)）。
- **Task**：一个 demo 和一个 robot 装配成的单一物理模型，以 `task_id` 封存；对每个方法都相同。
- **Task set / suite 版本**：按同一条规则选出的一组示范，分版本发布（`suites/<version>/`）；每个版本构建一个 suite。
- **Suite / case**：每个方法都收到的有序 task 列表。其中每一项是一个 case：名为 `<dataset>/<sequence>/<robot>` 的槽位，装着一个 task。结果按 case 对比，`task_id` 用来确认是同一个 task。

## 📦 安装

Linux x86_64、Python 3.11 和 [uv](https://docs.astral.sh/uv/)。

```bash
git clone https://github.com/DexRetargetBench/h2r-bench.git && cd h2r-bench
uv sync --locked --extra evaluation --extra preprocess --extra viser
source .venv/bin/activate
h2r-bench --help
```

`video` extra 提供 MP4 导出。

## 🚀 快速开始

在示例 task 上评估示例控制器。所需的一切都在仓库里：`examples/demos/` 中一段预处理好的 TACO 示范，以及 suite 版本 v0.4 的机器人。

**1. Task。** 创建评估 batch，准备机器人并装配 task：

```bash
BATCH=$(h2r-bench create-evaluation-batch --label quickstart)
ROBOT=$(h2r-bench prepare-robot suite_version=v0.4)
h2r-bench prepare-task --demo examples/demos/taco/seq_20230930_121 --robot "$ROBOT" \
  --output "$BATCH/inputs/tasks/pour"
TASK=$BATCH/inputs/tasks/pour
```

**2. 方法。** 真实的方法在别处完成自己的工作（IK、训练、规划），最终得到一个控制器。这里用示例控制器，它只把双手悬停在桌面上方：

```bash
METHOD=hold-pose
CONTROLLER=examples/clients/hold_pose.py
```

**3. 评估。** 冻结指标，声明要评估的内容，然后启动物理服务器并连接控制器：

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

示例控制器从不接触物体，所以 task 失败（SR 0%）；AUC10-All 仍约为 60%，因为没被碰到的物体在片段的大部分时间里停在参考附近。你的方法替换的是第 2 步。报告位于 `$BATCH/reports/<timestamp>/results.md`。重跑需要新的 batch。从原始数据集构建 task 见 [docs/suites/](docs/suites/README.md)，评估整个 suite 见 [docs/evaluation/README.md](docs/evaluation/README.md)。

## 🔌 接入你的方法

1. 用 `h2r_io` loader（`packages/h2r-io/`，仅依赖 NumPy；方法安装它，而不是安装 bench）读取 task，然后构建自己的参考，在任意 simulator 中训练或规划。
2. 编写控制器：复制 [examples/clients/hold_pose.py](examples/clients/hold_pose.py)，替换 `initial_pose` 和 `next_targets`。控制器在 `start` 中声明自己的控制周期。
3. 评估：默认是 `method-sim`（导入方法自己 simulator 中的 rollout）和 `sim`（bench 的物理）。

完整指南见 [docs/integrate-a-method.md](docs/integrate-a-method.md)。要把结果提交到项目主页的排行榜，见 [docs/evaluation/leaderboard.md](docs/evaluation/leaderboard.md)。

## ⚖️ 规则

- 控制器只发送关节目标（机器人规定的地方发送腕部位姿）。它不能设置物体或机器人状态、施加力、reset 或结束 episode。
- task 固定参考、物体、机器人和物体初始状态；评估为所有方法固定物理和扰动。计分始终使用共同参考。
- 只读取你在 `start` 中声明的 body。
- 每条声明的轨迹都计入。崩溃、超时和被拒绝的初始位姿都按失败计分。

完整规则见 [docs/evaluation/protocol.md](docs/evaluation/protocol.md)。

## 📊 指标

- **Success**：任务是否成功，可只看物体，也可同时要求机械手接近人手；分逐帧判定与全程平均判定两种。
- **Object Tracking**：物体跟随参考的精度（ADD-AUC、跟踪误差）。
- **Human Hand Fidelity**：机械手与人手的距离（指尖、手腕位置与朝向）；仅作参考，不参与排名。
- **Action Quality**：机器人如何运动和接触（腕部与手指的平滑性、接触抖动、接触力波动）。
- **Efficiency**：每秒人手示范所需的构建时间（准备与训练）。

定义和单位见 [docs/evaluation/metrics.md](docs/evaluation/metrics.md)。

## 👀 查看结果

```bash
h2r-bench view-evaluation-results --root runs/evaluation             # 看板：http://127.0.0.1:11119
h2r-bench view-evaluation --run "$BATCH/rollouts/pour-hold-sim" --seed 0   # 3D 回放（viser）
```

发布与看板见 [docs/evaluation/README.md](docs/evaluation/README.md)，视频见 [docs/evaluation/video.md](docs/evaluation/video.md)。

## 🧩 Task set

| Task set | 最新版本 | Task 数 | 数据集 |
| --- | --- | --- | --- |
| [Set 1：50 个多样且有挑战性的任务](docs/suites/set1.md) | `v0.4`（排行榜） | 50 | ARCTIC、OakInk2、HOT3D、TACO、DexterHand |
| [Set 2：HOT3D、TACO 和 OakInk2 的大规模片段](docs/suites/set2-v0.0.md) | `set2-v0.0`（开发中） | 8,013 | HOT3D、TACO、OakInk2 |
| [Set 3：Dexify 的大规模任务](docs/suites/set3.md) | `set3-v0.1` | 10,037 | DexCanvas、TACO、HOT3D、OakInk2、HRDexDB |

Suite 需要从原始数据集自行构建；每个 set 的页面列出所需数据、构建方法以及如何与发布记录核对。所有构建 demo、robot 或 suite 的命令都要指明版本（`suite_version=v0.4`）。版本及其命名见 [docs/suites/](docs/suites/README.md)。

## 🎯 范围

- **评估模式**：在 MuJoCo（CPU）或 MJWarp（GPU）上运行 `sim`，按需运行 `sim-dr`，以及并列报告方法自己 simulator 中 rollout 的 `method-sim`。
- **机器人**：所有 task set 都使用 `vw_free_sharpa_wave`，两只 Sharpa Wave 手，各装在一个自由浮动的虚拟腕上。

## 📚 相关工作

手-物交互物理重定向方法：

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

## 🗂️ 仓库结构

```text
src/h2r_bench/   预处理、机器人、task/suite 装配、评估服务器、计分、看板
packages/h2r-io/ 供方法使用的包读取器和协议客户端（仅依赖 NumPy）
suites/          每个 suite 版本一个目录
conf/            工具设置和评估协议（Hydra）
examples/        示例控制器和一个示例 demo 包
docs/            文档（索引：docs/README.md）
tests/           测试
```

## 🛠️ 开发

```bash
uv sync --locked --group dev --extra evaluation --extra preprocess --extra viser --extra video
uv run ruff check .
pytest -q
```
