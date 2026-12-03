# DexRetargetBench

[English](README.md)

DexRetargetBench 是面向手—物交互（HOI）的**物理人手到机器人重定向** benchmark。给定一段人手—物体示范，方法须驱动仿真中的机器人手，使物体跟随示范中的运动。bench 固定示范、机器人和物理，闭环运行你的控制器，并对仿真中实际发生的结果计分。它的代码是 Python 包与命令行工具 `h2r-bench`（h2r：human-to-robot）。

```text
人手示范 ──► 你的方法（自己的仓库、环境和 simulator）：IK、训练、规划 …
                │ 控制器进程
                ▼ Unix socket：观测 ⇄ 关节目标
        h2r-bench 物理服务器（MuJoCo / MJWarp）──► rollout ──► 指标 ──► 看板
```

- **自带方法。** 算法、训练和依赖都留在你自己的仓库里。bench 只需要一个能用小型 socket 协议通信的控制器进程。
- **按物理计分。** 指标只来自仿真的 rollout：成功率、物体跟踪 AUC、跟踪误差和平滑性。失败和崩溃的轨迹同样计入。
- **条件人人相同。** 同一比较组中的所有方法拿到相同的示范、机器人、初始状态、物理和扰动。

## 概念

| 术语 | 含义 |
| --- | --- |
| Demo | 预处理后的示范：30 Hz 的手与物体参考、物体网格、物理场景 |
| Robot | 打包好的机器人：每只手一个自由浮动的虚拟腕加一只灵巧手。腕接收世界系位姿目标，手指接收位置目标 |
| Task | 一个 demo 和一个 robot 装配成的单一物理模型，以 `task_id` 封存。它对每个方法都相同：不含控制频率，不含评估设置 |
| Suite / case | suite 是每个方法都收到的有序 task 列表；其中每一项是一个 case，命名为 `<dataset>/<sequence>/<robot>` |
| Condition | `sim`：名义物理加微小的按 seed 设定的物体扰动。`sim-dr`：同样的扰动，加共同的观测噪声、延迟和物理随机化。`method-sim`（自报，从不排名）：方法在自己的 simulator 中对同一产物跑出的 rollout，由 benchmark 导入并计分 |
| Evaluation seed / episode | 一个 task 在一种条件下的一条 rollout。一次运行同步评估多个 seed，每个 seed 一个独立的物理世界（episode） |
| Metric spec | 一个 task 冻结的计分协议 |
| Batch | `runs/evaluation/` 下的一个目录，保存一次评估的 task、rollout 和报告 |
| Release | `runs/results/` 下经整理的结果集：case × 方法 × 条件的固定表格，由报告逐格填入，最后为论文冻结 |

demo、robot、task 和 suite 包都是内容寻址的：其 id 是包内文件的 hash，每次读取都会重新核对，因此被改动的包会被拒绝，而不是被悄悄评估。

## 工作原理

```text
数据集  ─ preprocess-human-demo ─► demo ─┐
                 prepare-robot ─► robot ─┴─ prepare-task / prepare-suite ─► task / suite
                                                                  │
   你的控制器（独立进程） ◄── h2r-evaluation-v2 ──► evaluate-server
                                                                  │ rollout（真实状态，30 Hz 网格）
         prepare-metrics ─► metric spec ─► summarize-evaluations ─┴─► 报告 ─► 看板 / 发布
```

- **输入**（`h2r_bench.preprocess`、`h2r_bench.robots`、`h2r_bench.suite`）把原始数据集和机器人资产变成封存包。五个数据集产生相同的文件布局、键和数组名。
- **`h2r_io`**（`packages/h2r-io/`，仅依赖 NumPy）是这些包的唯一读取实现，也是协议的客户端一侧。方法把它作为 `h2r-io` 包安装，而不是安装 bench。
- **评估**（`h2r_bench.evaluation`）：`evaluate-server` 加载一个 task，经 backend（CPU 上的 MuJoCo 或 GPU 上的 MJWarp）持有物理世界，并通过 Unix socket 服务一个控制器连接。消息为长度前缀 JSON；一次运行的全部 seed 同步推进。服务器在共同的 30 Hz 网格上记录真实状态，与方法自己的控制周期无关。
- **计分**是对记录下的 rollout 单独进行的一步：`declare-evaluation` 在运行前固定预期轨迹集合，所以缺失或崩溃的运行仍留在分母里。

设计理由与取舍见 [docs/dev/design.md](docs/dev/design.md)，模块地图与调用链见 [docs/dev/architecture.md](docs/dev/architecture.md)，包格式见 [docs/formats.md](docs/formats.md)，协议见 [docs/evaluation-protocol.md](docs/evaluation-protocol.md)（均为中文）。[docs/README.md](docs/README.md) 按读者（使用者与开发者）索引了全部文档。

## 安装

需要 Linux x86_64、Python 3.11 和 [uv](https://docs.astral.sh/uv/)。CUDA GPU 是可选的，只有批量的 `mjwarp` backend 需要它，而该 backend 尚未在当前的 UniSim 上重新验证（见[评估](docs/evaluation.md#环境与运行)）。UniSim 在 `pyproject.toml` 中固定到一个 git 提交，因此安装需要能访问 GitHub。在只有 CPU 的机器上，`evaluation` extra 仍会安装 MJWarp 和 CUDA 版 PyTorch（数 GB）。

```bash
git clone git@github.com:DexRetargetBench/h2r-bench.git && cd h2r-bench
uv sync --locked --extra evaluation --extra viser
source .venv/bin/activate
h2r-bench --help
```

可选 extra：`video`（导出 MP4），以及用于[预处理完整数据集](#完整数据集)的 `preprocess` 和 `arctic` / `oakink2` / `hot3d` / `taco` / `dexterhand`。

## 快速开始

在示例 suite 的一个 task 上评估示例控制器。该 suite 是生成的，不随仓库分发：获取一个数据集，预处理它，然后组装 suite（示例 sequence 是一段可再分发的 TACO 录制；ARCTIC／HOT3D 的示例需要各自需许可的数据，见 [docs/dataset/](docs/dataset/)）：

```bash
# 0. 数据：原始 TACO + MANO，然后构建示例 suite（需要上面的 taco/preprocess extra）。
uv run --extra data h2r-bench download-data --dataset taco --kind raw
export H2R_TACO_ROOT=$PWD/h2r-data/raw/taco H2R_MANO_ROOT=/path/to/mano/models
SUITE=$(h2r-bench prepare-suite suite_version=v0.1 suite=examples)

# 1. 选出示例 suite 中的一个 task。
TASK=$SUITE/tasks/taco/seq_20230930_121/vw_free_sharpa_wave

# 2. 创建批次，并冻结该 task 的 metric spec。
BATCH=$(h2r-bench create-evaluation-batch --label quickstart)
h2r-bench prepare-metrics task="$TASK" batch="$BATCH" name=pour

# 3. 声明要评估的内容（这里是 sim、2 个 evaluation seed）。相对的 --task / --spec 路径在批次内解析。
h2r-bench declare-evaluation --batch "$BATCH" --method hold-pose --case pour \
  --task "$PWD/$TASK" --spec inputs/metric-specs/pour --run-prefix pour-hold \
  --backend mujoco --modes sim --seeds 0 1

# 4. 启动物理服务器，然后连接示例控制器。
h2r-bench evaluate-server task="$TASK" spec="$BATCH/inputs/metric-specs/pour" \
  mode=sim backend=mujoco 'seeds=[0,1]' socket=/tmp/h2r-quickstart.sock \
  batch="$BATCH" name=pour-hold-sim video.enabled=false &
until [ -S /tmp/h2r-quickstart.sock ]; do sleep 1; done   # 服务器已就绪
python examples/clients/hold_pose.py --socket /tmp/h2r-quickstart.sock --method hold-pose
wait

# 5. 计分并浏览。
h2r-bench summarize-evaluations --batch "$BATCH"
h2r-bench view-evaluation-results --root runs/evaluation   # http://127.0.0.1:11119
```

示例控制器只是把双手保持在桌面上方，因此任务失败（SR 0%）。这是预期结果：它展示了完整流水线，你的方法在第 4 步替换它。在这段片段中杯子没有任何支撑，因此它会下落，两个 episode 都以 `object_deviation` 提前结束。报告位于 `$BATCH/reports/<timestamp>/results.md`；要在 3D 中回放该 rollout：

```bash
h2r-bench view-evaluation --run "$BATCH/rollouts/pour-hold-sim" --task "$TASK" --seed 0   # viser
```

### 示例 suite

示例 suite（[格式](docs/formats.md#suite)，中文）包含一段可再分发的 sequence——`prepare-suite suite_version=v0.1 suite=examples` 会在 `runs/suites/` 下重新生成它：

| Case | Task |
| --- | --- |
| `taco/seq_20230930_121/vw_free_sharpa_wave` | 从杯子倒进碗里 |

要在 suite 的每个 task 上评估一个方法，声明整个 suite（这也会为每个 case 冻结一份 metric spec），然后按 suite 顺序逐个运行 case：

```bash
h2r-bench declare-evaluation --batch "$BATCH" --suite "$SUITE" --method hold-pose \
  --backend mujoco --modes sim --seeds 0
h2r-bench list-suite "$SUITE" | while IFS=$'\t' read -r CASE TASK; do   # case_id <TAB> task 目录
  NAME=$(echo "$CASE" | tr '/+' '-_')                                   # spec 与 rollout 所用的名称
  h2r-bench evaluate-server task="$TASK" spec="$BATCH/inputs/metric-specs/$NAME" \
    mode=sim backend=mujoco 'seeds=[0]' socket=/tmp/h2r-suite.sock \
    batch="$BATCH" name="hold-pose-$NAME-sim" video.enabled=false &
  until [ -S /tmp/h2r-suite.sock ]; do sleep 1; done
  python examples/clients/hold_pose.py --socket /tmp/h2r-suite.sock --method hold-pose < /dev/null
  wait
done
h2r-bench summarize-evaluations --batch "$BATCH"
```

## 接入你的方法

1. **读取输入。** 一个 task 目录包含全部内容：demo 给出 30 Hz 的 MANO 手参数、关节和顶点，以及物体各部件的位姿；robot 包给出 `robot.xml`。用 `h2r_io` 加载器读取它，构建你自己的参考，并在任意 simulator 中训练或规划。
2. **编写控制器。** 复制 [examples/clients/hold_pose.py](examples/clients/hold_pose.py)（只用标准库），替换 `initial_pose` 和 `next_targets`。你的控制器读取 `hello`，发送一次带初始姿态的 `start`，然后对每个 `frames` 都用关节目标回应，覆盖每个仍在活动的 episode。
3. **声明你的控制周期。** task 默认以 300 Hz 运行物理。你的控制器在 `start` 中说明自己的控制周期（`requirements.control_dt_s`）；它必须是整数个物理步。
4. **评估。** 声明默认的一对：`method-sim` 和 `sim`。导入你的方法自己的 rollout，为 `sim` 运行评估服务器，然后汇总二者。要做 DR 实验，须显式请求 `sim-dr`。

完整的消息参考、规则与常见错误见 **[docs/integrate-a-method.md](docs/integrate-a-method.md)**。

## 规则

- 你的控制器只发送关节目标（位置；机器人的 `joint_controls` 指明时，为腕部位姿）。它不能设置物体或机器人的状态、施力、reset 或结束 episode。
- task 固定参考、物体、机器人和物体初始状态；评估为所有方法固定物理步长、初始穿透阈值和扰动。方法可以使用自己内部的参考，但计分使用共同的参考。
- 只读取你在 `start` 中声明的 body。在 `sim-dr` 下，观测带噪声且有延迟。
- 每条声明的轨迹都计入。崩溃、超时和被拒绝的初始姿态都计为失败。

## 指标

| 指标 | 定义 | 轨迹 |
| --- | --- | --- |
| SR (%) | 每个 30 Hz 帧：物体表面平均误差 ≤ 5 cm，每个部件的朝向误差 ≤ 30°，每个 hinge ≤ 30°，且 rollout 完整 | 全部声明 |
| AUC10-All (%) | ADD 准确率曲线在 10 cm 以内的面积（物体表面点） | 全部声明 |
| AUC10-SR (%) | 同上，仅成功轨迹 | 成功 |
| 物体位置／朝向、铰链角、表面位置／速度 | 平均跟踪误差 | 成功 |
| 腕部平移／旋转与手指关节加速度 | 各分量的加速度 RMS 模长（平移为 m/s²，旋转与关节为 rad/s²） | 成功 |
| 腕部平移／旋转与手指关节 jerk | 机器人运动的平滑性（越低越平滑） | 成功 |
| 手部关键点 jerk（m/s³） | 每只手各关键点（腕部与每根手指沿线的 4 个点）世界坐标的 jerk RMS；用一个数概括整只手的运动 | 成功 |
| CCR（每根手指每秒的事件数） | 整段任务中持续 33.3–200 ms 的手指—物体接触与脱离事件，取自每一步的物理求解；接触模型造成的更短间断被吸收（敏感性表中为 33.3–100 ms） | 成功，且有接触 |
| 接触力波动（1/s） | 每根有负载手指的 33.3 ms 平均力相对于该力的变化率 | 成功，且有接触 |
| 接触覆盖率（%）与抓握力（× 物体重力） | 手指接触目标物体的时间占任务的比例，以及手指按压相对于物体重力的用力程度；作为背景信息，不排名 | 成功 |
| 处理耗时（×） | 每秒人类输入对应的成功构建时间（准备与训练，CPU 与 GPU 阶段，由 `time-stage` 计时）；失败的尝试和评估 rollout 不计入；没有构建记录时为 "unrecorded" | 全部声明的 sequence |

报告把指标分为 Tracking Accuracy（从 SR 到表面速度）、Efficiency（处理耗时）和 Action Quality（加速度、jerk 和各接触指标）。结果先在每个 evaluation seed 内对各 sequence 平均，再对 seed 报告为 mean ± std；处理耗时以构建秒数的合计除以人类秒数的合计，没有 seed 间离散。详见 [docs/evaluation-metrics.md](docs/evaluation-metrics.md)（中文）。

## 查看结果

```bash
h2r-bench view-evaluation-results --root runs/evaluation        # 看板：数据集 × 方法（默认显示最新的 release）
h2r-bench view-evaluation --run "$BATCH/rollouts/<run name>" --seed 0   # 3D 回放（viser）；--task 覆盖记录的 task 路径
```

看板显示数据集／sequence × 方法的矩阵、逐 sequence 与逐方法页面、每个 evaluation seed 及其失败原因，以及录制的视频。默认显示 `runs/results/` 中最新的 release（`create-release`、`add-to-release`、`freeze-release`）：只显示它选定的结果，并标出空格。`All reports` 切换到全部已计分的报告，每格取最新结果。release 的说明见 [docs/evaluation.md](docs/evaluation.md#结果发布release)（中文）。MP4 导出见 [docs/evaluation-video.md](docs/evaluation-video.md)（中文）。

## Suite 版本

决定 task 内容的一切——选哪些 sequence、它们的设定、场景物理、机器人配置和机器人模型文件——都属于一个 suite 版本，即目录 `suites/<version>/`。生成 demo、robot 或 suite 的每条命令都显式指定版本（`suite_version=v0.1`，没有默认值）。已发布的版本长期并存；相同的内容在每个版本中得到相同的 `demo_id`、`robot_id` 和 `task_id`。已发布的 `v0.0`（suite `h2r_suite_v0.0`）只能在 tag `suite/v0.0` 上重建和读取；当前代码构建的是 `v0.1`，它仍在开发中（尚无 `release.json`）。见 [docs/suites.md](docs/suites.md)（中文）。

## 完整数据集

完整的 `v0.1` suite 有 50 条 sequence：ARCTIC、OakInk2、HOT3D、TACO 和 DexterHand 各 10 条 `included`，列在 `suites/v0.1/preprocess/<dataset>/sequences.yaml` 中，每条与该版本的机器人组成一个 task（共 50 个）。一条命令即可下载 TACO、OakInk2 和 DexterHand（按固定 revision 从各自官方发布方取得的原始录制，外加 bench 供训练使用的预处理 demo 包）；ARCTIC 和 HOT3D 按下文的官方注册流程获取。见 [docs/dataset/hf.md](docs/dataset/hf.md)（中文）：

```bash
uv run --extra data h2r-bench download-data --kind raw demos
export H2R_TACO_ROOT=$PWD/h2r-data/raw/taco H2R_OAKINK2_ROOT=$PWD/h2r-data/raw/oakink2
export H2R_DEXTERHAND_ROOT=$PWD/h2r-data/raw/dexterhand
# ARCTIC / HOT3D：接受其许可并准备本地副本（docs/dataset/）。
```

完全手动控制——从官方来源下载并接受其许可（[ARCTIC](https://arctic.is.tue.mpg.de/)（另需 [MANO](https://mano.is.tue.mpg.de/) 和 [ArtiGrasp](https://eth-ait.github.io/artigrasp/) 中 `rsc/arctic` 下的物体 URDF）、[OakInk2](https://github.com/oakink/OakInk2)、[HOT3D](https://github.com/facebookresearch/hot3d)、[TACO](https://github.com/leolyliu/TACO-Instructions) 和 [DexterHand](https://huggingface.co/datasets/pku-mocca/DexterHand)）——仍然可用：下载哪些文件以及如何解包见 [docs/dataset/](docs/dataset/)（中文）。然后：

```bash
uv sync --locked --extra evaluation --extra preprocess \
  --extra arctic --extra oakink2 --extra hot3d --extra taco --extra dexterhand
export H2R_MANO_ROOT=/data/mano            # 含 MANO_LEFT.pkl、MANO_RIGHT.pkl
export H2R_ARCTIC_ROOT=/data/arctic H2R_ARTIGRASP_ROOT=/data/artigrasp/rsc/arctic
export H2R_OAKINK2_ROOT=/data/oakink2 H2R_HOT3D_ROOT=/data/hot3d H2R_TACO_ROOT=/data/taco
export H2R_DEXTERHAND_ROOT=/data/dexterhand

h2r-bench preprocess-human-demo suite_version=v0.1 dataset=arctic profile=s01-box_use_01
h2r-bench preprocess-human-demo suite_version=v0.1 dataset=oakink2 \
  profile=scene_02__A007++seq__79e821de8b915a202231__2023-04-19-09-48-20__st01
h2r-bench preprocess-human-demo suite_version=v0.1 dataset=hot3d profile=P0001_a9d6c83d_seg017
h2r-bench preprocess-human-demo suite_version=v0.1 dataset=taco profile=seq_20230930_121
h2r-bench preprocess-human-demo suite_version=v0.1 dataset=taco batch=true    # 该数据集 `included` 列表中的每一条 sequence
```

每条命令都会打印生成的 demo 目录（`runs/preprocess/demos/<dataset>/<profile>/<配方 key 前 12 位>/`）。`h2r-bench prepare-suite suite_version=v0.1` 对五个数据集的每条 included sequence 执行同样的操作，准备 robot 包，并在 `runs/suites/` 下组装完整的 suite；`prepare-suite suite_version=v0.1 suite=examples` 重新生成示例 suite。sequence 并行预处理（`workers`，默认 40）。碰撞分解在首次处理每个物体时需要几分钟；结果缓存在 `runs/cache/collision/` 中，之后的每次运行都会复用，无论其输出目录是什么。DexterHand 片段是 20 s 的左手手内操作（in-hand manipulation）：只有左手参与并计分，而 v0.1 的 robot 包总是带着双手。各数据集的说明见 [docs/preprocess/](docs/preprocess/)（中文）。

## 范围

- **条件：** 独立评估在 MuJoCo（CPU）或 MJWarp（GPU）上使用 `sim`，`sim-dr` 可按需请求。MotrixSim（`sim2sim`）是实验性的。`method-sim` 在独立评估之外，报告每个方法在自己 simulator 中的 rollout（[integrate-a-method.md](docs/integrate-a-method.md#5-your-methods-own-simulator-rollout-self-reported)）。
- **机器人：** suite v0.1 的 `vw_free_sharpa_wave`：两只 Sharpa Wave 手，每只装在一个 free joint 上，由其世界系腕部位姿指令、经位姿伺服驱动（[docs/robots.md](docs/robots.md)）。v0.0 的六关节虚拟腕 `vw_xyz_sharpa_wave` 已停用，仍可在 tag `suite/v0.0` 上使用。
- **Baseline：** FlashCHORD、SPIDER、ConTrack、ManipTrans 和 FlashDexRetarget 在各自仓库的 fork 中提供读取 task 目录、使用 `h2r-evaluation-v2` 协议的控制器；环境配置、命令和已验证范围见 [docs/methods/](docs/methods/)（中文）。它们都在 v0.0 的 `vw_xyz_sharpa_wave` 上验证，尚无方法适配 `vw_free_sharpa_wave`。

## 仓库布局

```text
src/h2r_bench/   预处理、机器人、task/suite 装配、评估服务器、计分、看板
packages/h2r-io/ h2r-io 包：包读取器与协议客户端（仅依赖 NumPy），由方法安装
suites/          每个 suite 版本一个目录（sequence、预处理、场景物理、机器人）；_meshes/ 为各版本共用
conf/            工具设置与评估协议（Hydra：入口、评估、指标、DR、视频）
examples/        参考控制器（hold_pose.py）与协议客户端
docs/            使用者指南与参考（索引：docs/README.md）；docs/dev/ 面向开发者
tests/           单元测试与集成测试，分组方式与 src/h2r_bench/ 相同
```

## 开发

```bash
uv sync --locked --group dev --extra evaluation --extra preprocess --extra hot3d --extra viser --extra video
uv run ruff check .
pytest -q
```

需要未安装的可选依赖（例如 `coacd` 或 `mujoco_warp`）的测试会被跳过。
