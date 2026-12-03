# SPIDER

| 位置 | 路径 |
| --- | --- |
| fork | [dex-synth/spider](https://github.com/dex-synth/spider)，H2R 适配在 `main` 分支 |
| 方法侧说明 | fork 内 `docs/h2r-cpu.md`（CPU 配方）、`docs/h2r.md`（fast MJWarp 配方）、`docs/upstream-differences.md` |

SPIDER 有两个配方。方法身份都是 `spider`，两者都没有训练阶段，都是**每条 sequence 只规划一次，`sim` 和 `sim-dr` 的全部评估 seeds 回放同一份 plan**，评估期间不重新规划。它们在评估清单中声明为不同的 variant，结果分属不同比较组；prepared 与 plan 互不通用。

| 配方 | 流程 | 声明 |
| --- | --- | --- |
| **CPU 配方**（正式） | bench task → V2D Sharpa IK（由 FlashCHORD 的 prepare 生成，SPIDER 导入）→ 上游 CPU workflow：MuJoCo CPU 上每个控制帧重规划的 sampling MPC → 封存 plan → MuJoCo 物理回放 → 共同指标 | `--variant cpu-offline-control-replay --training-backend mujoco` |
| fast MJWarp 配方（可选） | bench task → 原生 fast Mink IK 与参考处理 → MJWarp fast MPC 离线规划 → 封存 plan → MuJoCo 物理回放 → 共同指标 | `--variant offline-control-replay --training-backend mjwarp` |

方法的唯一输入是一个 task 目录，经依赖包 `h2r-io` 的 `h2r_io` 读取（固定 tag `h2r-io-v1`）；各数据集与单手／双手任务使用同一条命令序列。

## CPU 配方

上游 `dev/cpu`（`3d132978`）的 CPU workflow。规划的循环、恢复（单帧重规划、物体滑脱时退回重新规划）和 pass 判定是上游文件；fork 提供 bench 任务上的私有世界与封存。规划只用 CPU。设计与相对上游的差异见 fork 的 `docs/h2r-cpu.md`。

### 1. 输入与环境

`BENCH`、`OUT` 与 `bench` 函数的约定见[共同输入准备](README.md#从-sequence-准备共同输入)。SPIDER 的 checkout 与环境在本页统一用下列变量，fast MJWarp 配方沿用同一组变量：

```bash
SPIDER_ROOT=/path/to/spider            # dex-synth/spider 的 main 分支 checkout
SPIDER_CPU_ENV=/path/to/spider-cpu-env # CPU 配方的环境
SPIDER_ENV=/path/to/spider-env         # fast MJWarp 配方的环境（只用 CPU 配方时不需要）
```

CPU 配方的规划环境（MuJoCo 4.0.1）与 fast MJWarp 配方的环境分开，用 fork 的脚本安装，说明见 fork 的 `docs/h2r-cpu.md`：

```bash
cd "$SPIDER_ROOT"
bash scripts/h2r_cpu_environment.sh "$SPIDER_CPU_ENV"
```

参考由 FlashCHORD 的 prepare 生成，需要它的 checkout、三个环境（训练环境、MANO loader 环境、IK 环境）和 MANO 模型，安装见 [FlashCHORD](flashchord.md#1-输入与环境)。下面以 `FC_ROOT` 表示 [video_to_data fork](https://github.com/dex-synth/video_to_data) 中的 `robotic_grounding/flash_chord` 目录，MANO 模型目录沿用 `H2R_MANO_ROOT`。

```bash
set -euo pipefail
cd "$BENCH"
TASK=/absolute/path/to/task        # suite 内的 task 目录或独立打包的 task
NAME=demo                          # 本次评估中该 case 的名称
RUN="$OUT/methods/spider-cpu-demo-plan0"
THREADS=16
test ! -e "$RUN"
mkdir -p "$RUN/logs"
FC_ROOT=/path/to/video_to_data/robotic_grounding/flash_chord
FLASHCHORD_ENV=/path/to/flashchord-env               # FlashCHORD 训练环境，prepare 也在其中运行
V2D_LOADER_ENV=/path/to/flashchord-loader-env # MANO loader 环境
V2D_IK_ENV=/path/to/flashchord-ik-env         # IK 环境
FC_PREPARED="$RUN/flashchord-prepared"   # 已有同一 task 的 FlashCHORD prepared 时指向它
PREPARED="$RUN/prepared"
PLAN="$RUN/plan"
bench() { "$BENCH/.venv/bin/h2r-bench" "$@"; }
spider_cpu() { (cd "$SPIDER_ROOT" && CUDA_VISIBLE_DEVICES= "$SPIDER_CPU_ENV/bin/python" "$@"); }
timed() { bench time-stage --record "$RUN/build.jsonl" "$@"; }
git rev-parse HEAD > "$RUN/bench_commit.txt"
git -C "$SPIDER_ROOT" rev-parse HEAD > "$RUN/spider_commit.txt"
git -C "$FC_ROOT" rev-parse HEAD > "$RUN/flashchord_commit.txt"
```

### 2. 参考：V2D IK 与导入

上游的 CPU workflow 没有自己的 IK，它使用 FlashCHORD 的 V2D Sharpa 重定向；这里相同。先对同一个 task 运行 FlashCHORD 的 prepare（命令与 [FlashCHORD 第 2 节](flashchord.md#2-准备方法输入)相同，已有时跳过），再由 SPIDER 导入其中的关节参考：

```bash
timed --stage prepare --artifact "$FC_PREPARED/h2r_binding.json" -- \
  env PYTHONPATH="$FC_ROOT/src:$FC_ROOT/../source/robotic_grounding" \
  "$FLASHCHORD_ENV/bin/python" -u -m flash_chord.h2r.prepare prepare \
  --task "$TASK" --output "$FC_PREPARED" --mano-root "$H2R_MANO_ROOT" \
  --loader-python "$V2D_LOADER_ENV/bin/python" \
  --ik-python "$V2D_IK_ENV/bin/python" --device cpu \
  > "$RUN/logs/flashchord-prepare.log" 2>&1
timed --stage prepare --artifact "$PREPARED/h2r_binding.json" -- \
  env -C "$SPIDER_ROOT" "$SPIDER_CPU_ENV/bin/python" -m spider.h2r.prepare \
  --task "$TASK" --reference-from "$FC_PREPARED" --output "$PREPARED" \
  > "$RUN/logs/prepare.log" 2>&1
```

导入不运行 IK。它接受 FlashCHORD 的两种 prepared：`flashchord-h2r-v4`（当前的腕关节 IK，直接在 task 的六个腕关节上求解）与 `flashchord-h2r-v3`（free-flyer IK 再分解到腕关节），两者文件相同，`reference_source.json` 记录实际导入的格式。它核对 FlashCHORD prepared 的 `task_id`、`demo_id`、`robot_id` 与 `robot_reference.npz` 的 hash，关节名、时间网格、关节限位，以及腕部角度在相邻帧间没有 2π 回绕；任一项不满足即拒绝。`prepared/` 保存参考、来源记录、机器人初态提案和 `h2r_binding.json`（格式 `spider-h2r-v6`，`reference: v2d-sharpa-ik`），不携带场景资产。

支持的数据集是 FlashCHORD 有 IK 配方的那些：ARCTIC、OakInk2、HOT3D、TACO、DexterHand。

初态预检与 fast MJWarp 配方相同（关节限位、任一接触穿透不超过 0.02 m）。V2D IK 同样没有碰撞避免；预检不通过时 prepare 照常完成，规划只封存初态（`deployment: initial-pose-only`），评估以 `initial_collision` 记录失败，全部预定 seeds 留在分母中。

### 3. 每条 sequence 离线规划一次

```bash
timed --stage train --artifact "$PLAN/plan.json" -- \
  env -C "$SPIDER_ROOT" CUDA_VISIBLE_DEVICES= "$SPIDER_CPU_ENV/bin/python" -m spider.h2r.cpu_plan \
  --prepared "$PREPARED" --task "$TASK" --seed 0 --threads "$THREADS" --output "$PLAN" \
  > "$RUN/logs/plan.log" 2>&1
test -f "$PLAN/plan.json"
```

结果发布按训练 seed 建格（`paper-v1` 为 42）。SPIDER 没有训练，进入发布的 plan 用 `--seed 42` 规划，评估、`evaluate-server` 与方法内 rollout 导出都声明 `--training-seed 42`（`training_seed=42`），即把规划 seed 写在训练 seed 的位置；不进入发布的检查可以照常用 seed 0 且不声明训练 seed。

同一 task、prepared、seed 和设置给出同一份 plan，与线程数无关；各 task 可在 CPU 上并行规划。私有模型由 `task.scene_xml` 在内存中编译，增益、摩擦、铰链参数和求解器都取自 task，只改私有物理步长；执行器阻尼按 task 的 `compiled.json` 设置，因为它随 MuJoCo 版本变化。时钟为 20 Hz 控制与重规划、100 Hz 私有物理，均为上游原生值。

`plan.json`（格式 `spider-h2r-plan-v6`，`recipe: cpu`）记录 `control_dt_s = 0.05`、输入身份、规划 seed、MuJoCo 版本、实际配置和文件 hash；`controls.npz` 保存 `ceil(时长 / 0.05 s)` 个具名机器人位置目标。上游的原生输出 `trajectory_cpu.npz`、`metrics.json` 一并保留。

上游的 pass 判定（物体平均误差 < 3 cm 且 < 30°、铰链 < 10°、每次开合至少跟到一半、没有提前停止）在私有世界中对方法自己的参考计分，结果记入 `plan.json` 的 `native`，**只作记录，不是成绩**：

| 规划结果 | 产物 |
| --- | --- |
| 跑完全程 | 完整 plan，`native.success` 为 1 或 0；未通过上游判定的 plan 同样交给评估 |
| 上游提前停止（物体丢失且回退用尽） | 没有 `plan.json`；`failure.json` 与截断轨迹作诊断，该任务计为失败 |
| 初态未通过预检 | `deployment: initial-pose-only`，不含控制 |

`--config` 可显式覆盖算法字段；降低预算只用于调试，不是正式配方。

### 4. 统一评估、控制核验与计分

命令与 fast MJWarp 配方的第 4 节相同，只有三处不同：客户端与核验用 `"$SPIDER_CPU_ENV/bin/python"` 运行；声明与启动服务时使用 `--variant cpu-offline-control-replay`、`--training-backend mujoco`（`evaluate-server` 为 `training_backend=mujoco`）；声明时可加 `--build-record "$RUN/build.jsonl"`。

客户端在 start 中声明 `control_dt_s = 0.05`，300 Hz 评估下每个目标保持 15 个物理步；controller 信息含 `plan.json` 的 sha256，汇总时与构建记录中规划阶段的产物 hash 核对。回放不读取观测，不请求 body 或接触。

### 5. 方法内 rollout（method-sim，自报）

CPU 配方的 plan 就是它在私有世界里的 rollout。导出入口回放封存的目标，核对它重现规划记录的状态（1e-9 内），并写出每个物理步的状态；不重新规划，约几秒：

```bash
METHOD_ROLLOUT="$RUN/method-rollout"
(cd "$SPIDER_ROOT" && CUDA_VISIBLE_DEVICES= "$SPIDER_CPU_ENV/bin/python" -m spider.h2r.method_rollout \
  --plan "$PLAN" --task "$TASK" --output "$METHOD_ROLLOUT")   # 进入发布时加 --training-seed 42，须等于 plan 的规划 seed
bench declare-evaluation --batch "$BATCH" --method spider --case "$NAME" --task "$TASK" \
  --spec "$SPEC" --run-prefix "$NAME-spider" --backend mujoco --modes method-sim \
  --method-sim-trajectories 1 --training-backend mujoco --variant cpu-offline-control-replay
bench import-method-rollout --package "$METHOD_ROLLOUT" --task "$TASK" --spec "$SPEC" \
  --batch "$BATCH" --name "$NAME-spider-method-sim"
bench summarize-evaluations --batch "$BATCH"
```

CPU 配方也可在运行前一次声明两种默认条件，并设置 `--method-sim-trajectories 1`，规则见[方法内 rollout](../evaluation.md#方法内-rolloutmethod-sim自报)。私有物理是 100 Hz，共同记录网格是 30 Hz，三分之二的网格时刻由三次样条插值得到。方法判定取上游 `evaluate_cpu` 的 `success`（全程平均误差 3 cm、30°，铰链 10°），它比共同 SR 宽：共同 SR 要求每个计分帧的表面误差都在 5 cm 内。

首轮检查的五个 plan（方法内各 1 条；`sim`／`sim-dr` 各 2 个 seed）：

| 任务 | 上游判定 | method-sim SR／AUC10 | `sim` SR／AUC10 | `sim-dr` SR／AUC10 |
| --- | --- | --- | --- | --- |
| ARCTIC `s01-box_use_01` | 通过 | 0／87.3 | 0／18.0 | 0／17.9 |
| HOT3D `P0001_a9d6c83d_seg017` | 通过 | 0／72.9 | 0／25.7 | 0／21.4 |
| OakInk2 双手 `…2023-04-19-09-48-20__st01` | 通过 | 100／93.2 | 100／92.3 | 100／91.4 |
| OakInk2 右手 `…2023-04-24-18-30-05__st06` | 通过 | 100／93.5 | 0／89.5 | 0／87.7 |
| TACO `seq_20231031_116` | 通过 | 100／86.8 | 0／75.3 | 0／56.6 |

ARCTIC 与 HOT3D 两条在私有世界里上游判定通过而共同 SR 不通过，是因为表面误差分别在 6.1 s 和 0.43 s 短暂超过 5 cm（最大 5.4 cm、7.4 cm），全程平均仍在上游的门槛内。这些是链路检查，不是正式成绩。

### 范围与限制

上游在它自己的场景上 277 条 ARCTIC 序列通过 267 条，该数字不能外推到共同任务：上游场景的手部增益（腕部 1600 N/m、手指 40 N·m/rad）远高于共同机器人（300 N/m、0.9–13.2 N·m/rad），铰链摩擦取“最大重力矩的 1.5 倍”而共同任务逐序列设置，且上游的判定来自规划世界本身。

没有在线执行入口：回退只发生在私有世界，评估中的动作不能撤销。plan 是开环回放，只对规划时的物理成立；下表历史实验的规划（MuJoCo 3.17.0、100 Hz）与评估（3.11、300 Hz）的差异会直接影响结果，见下表后的说明。

已验证范围（2026-11-18，SPIDER `cpu-workflow` 分支，suite `h2r-v1-6a7d7e01`，Sharpa Wave；规划 seed 0，评估为 MuJoCo `sim`／`sim-dr`、seeds 0／1、300 Hz、默认扰动）。只说明链路可执行和配方的初步表现，不是正式成绩：

| 任务 | 规划：私有世界结果与上游判定 | SR（`sim`／`sim-dr`） | AUC10-All（`sim`／`sim-dr`） |
| --- | --- | --- | --- |
| ARCTIC `s01-box_use_01`（29.6 s） | 599 s；物体 1.11 cm，开合 5/5，通过；无回退 | 0/2 ／ 0/2 | 18.0 %／17.9 % |
| OakInk2 双手 `scene_02__A007…st01`（5.5 s） | 164 s；0.84 cm，通过；无回退 | 2/2 ／ 2/2 | 92.3 %／91.4 % |
| OakInk2 右手 `scene_01__A005…st06`（7.3 s） | 180 s；0.82 cm，通过；无回退 | 0/2 ／ 0/2 | 89.5 %／87.7 % |
| HOT3D `P0001_a9d6c83d_seg017`（5.1 s） | 256 s；2.81 cm，通过；回退 3 次 | 0/2 ／ 0/2 | 25.7 %／21.4 % |
| TACO `seq_20231031_116`（4.5 s） | 430 s；1.78 cm，通过；回退 3 次 | 0/2 ／ 0/2 | 75.3 %／56.6 % |
| DexterHand `Cuboid_00_16200`（20 s，左手） | 1543 s；上游在第 309 帧（15.5 s）提前停止：物体丢失且回退用尽，共回退 10 次；没有 plan | 未评估，计为失败 | — |

规划耗时在机器高负载下测得（16 线程）。全部 rollout 的 `spider.h2r.check` 均确认提交控制与 plan 一致。本页的完整命令序列（含构建记录）另在 OakInk2 双手任务上走通：规划 126 s，结果与上表相同，处理耗时为人手时长的 28.8 倍。

六个任务中五个的规划在私有世界里通过了上游判定，评估中只有一个任务成功。把同一份封存目标在单个 MuJoCo world 中无扰动回放可以区分原因：ARCTIC box 与 HOT3D 的 plan 只要换物理步长（100 → 300 Hz）或换 MuJoCo 版本（3.17.0 → 3.11）物体就脱手；另把 ARCTIC box 改在 300 Hz 下规划（显式调试配置），它在 3.11、300 Hz 下仍在 8.1 s 脱手，说明版本差异单独就足以破坏这条序列的回放。OakInk2 的两个任务和 TACO 在无扰动回放中可以迁移，其中两个未达到 SR 判定的原因未分析。逐项数字见 fork 的 `docs/h2r-cpu.md`。

上表为链路检查（规划 seed 0）；正式口径见下。未运行：MJWarp 评估 backend。

正式口径（2026-11-18，SPIDER `main`，suite `h2r-v1-6a7d7e01` 全部 50 个任务，规划 seed 42 并声明为训练 seed；`sim`／`sim-dr` 各 10 个 evaluation seed，默认扰动；已全部加入 `paper-v1`）。评估分两个批次：HOT3D 的 10 个任务一批，其余 40 个一批。规划在机器高负载下进行（HOT3D 16 线程，其余 12 线程，12 个并行）。

规划结果：36 个完整 plan（28 个通过上游判定）；7 个初态未通过预检，只封存初态（TACO 4、DexterHand 2、OakInk2 1，评估为 `initial_collision`）；7 个被上游提前停止，没有 plan（DexterHand 5、OakInk2 2，计为失败）。全部有 plan 的 rollout 经 `spider.h2r.check` 确认控制一致。各数据集为 sequence 均值（括号内为 SR 非零的任务数）：

| 数据集 | method-sim SR／AUC10-All | `sim` SR／AUC10-All | `sim-dr` SR／AUC10-All |
| --- | --- | --- | --- |
| ARCTIC | 50.0／84.3（5） | 0.0／17.5（0） | 0.0／16.4（0） |
| OakInk2 | 50.0／61.1（5） | 20.0／48.3（2） | 20.0／47.0（2） |
| HOT3D | 50.0／76.9（5） | 10.0／40.3（1） | 8.0／37.1（1） |
| TACO | 20.0／45.1（2） | 0.0／27.2（0） | 0.0／26.0（0） |
| DexterHand | 0.0／23.1（0） | 0.0／3.6（0） | 0.0／3.5（0） |
| 全部 50 个 | 34.0／58.1（17） | 6.0／27.4（3） | 5.6／26.0（3） |

method-sim 是 1 条确定性轨迹（自报）。在私有世界里通过共同 SR 的 17 个任务中，只有 3 个在 `sim` 中成功（OakInk2 `A003…st00`、`A007…st01`，HOT3D `P0001_9b6feab7_seg017`），与上面检查中的迁移问题相同。

suite `261123-1025-h2r-v1-mj4`（MuJoCo 4.0.1 规划）的 50 个任务用两种参考各跑过一次完整链路，规划 seed 42，`method-sim` 1 条轨迹，`sim` 10 个 evaluation seed，全部有 plan 的 rollout 经 `spider.h2r.check` 确认控制一致。参考取 FlashCHORD v4 训练所用的同一批 prepared（`flashchord-h2r-v4`）时：36 个完整 plan，7 个只封存初态，7 个被上游提前停止；全部 50 个任务的 `sim` SR／AUC10-All 为 8.2／28.7，`method-sim` 为 36.0／57.5。同一 suite 上的 v3 参考为 34／7／9 个，`sim` 8.4／26.9，`method-sim` 30.0／55.2；逐任务的 AUC10 有升有降，没有一致方向。v4 参考的结果已加入 `paper-baseline-v3`。

## fast MJWarp 配方

流程：bench task → 原生 fast Mink IK 与参考处理 → MJWarp fast MPC 离线规划 → 封存 plan → MuJoCo 物理回放 → 共同指标。客户端在 start binding 中上报的方法身份是 `spider`。本配方有上游配方的数据集是 ARCTIC、OakInk2、HOT3D、TACO。

### 1. 输入与环境

task 取自 suite（`h2r-bench list-suite` 列出 `case_id` 与 task 目录），或按[共同输入准备](README.md#从-sequence-准备共同输入)用 `prepare-task` 生成。`SPIDER_ROOT` 与本配方的环境 `SPIDER_ENV` 见 [CPU 配方第 1 节](#1-输入与环境)；环境按 fork 的 `docs/h2r.md` 安装，例如用 fork 的脚本：

```bash
cd "$SPIDER_ROOT"
bash scripts/h2r_environment.sh "$SPIDER_ENV"
```

准备阶段不读取原始数据集，也不需要 MANO 模型或接触观测。

```bash
set -euo pipefail
cd "$BENCH"
TASK=/absolute/path/to/task        # suite 内的 task 目录或独立打包的 task
NAME=demo                          # 本次评估中该 case 的名称
RUN="$OUT/methods/spider-demo-plan0"
GPU=0
test ! -e "$RUN"
mkdir -p "$RUN/logs"
PREPARED="$RUN/prepared"
PLAN="$RUN/plan"
bench() { "$BENCH/.venv/bin/h2r-bench" "$@"; }
spider() { (cd "$SPIDER_ROOT" && CUDA_VISIBLE_DEVICES="$GPU" "$SPIDER_ENV/bin/python" "$@"); }
git rev-parse HEAD > "$RUN/bench_commit.txt"
git -C "$SPIDER_ROOT" rev-parse HEAD > "$RUN/spider_commit.txt"
```

### 2. 准备 IK 参考

```bash
spider -m spider.h2r.prepare --task "$TASK" --output "$PREPARED" \
  > "$RUN/logs/prepare.log" 2>&1
```

`prepared/` 保存 keypoints、IK 参考、源时间映射、手部标定、机器人初态提案、实际配置和 `h2r_binding.json`（绑定 `task_id`、`demo_id`、`robot_id`），不携带场景资产；后续步骤仍需提供同一 task。IK 与 MPC 的私有模型由 `task.scene_xml` 在内存中编译，只添加无质量 tracking sites。方法平滑参考不改写共同目标和物体初态。

配方按 `task.dataset` 选择，实际值写入 `prepared/resolved_config.yaml`：

| 数据集 | 上游 fast 配方 | samples／iterations | 重规划／horizon（s） | 上游 sanity check |
| --- | --- | --- | --- | --- |
| ARCTIC | `arcticv2_fast` | 1024／4 | 1.5／3 | 关闭 |
| OakInk2 | `oakinkv2_fast` | 1024／4 | 1.5／3 | 关闭（上游 3 s） |
| HOT3D、TACO | 无专用配方，基础默认值 | 1024／32 | 0.4／1.6 | 关闭（上游 3 s） |

未列出的数据集直接报错。`--config recipe.yaml` 可显式覆盖 `ik`／`mpc` 字段；降低预算的配置只用于调试，不是正式配方。

prepare 对 IK 初态做方法自己的预检（关节限位、任一接触穿透不超过 0.02 m，与评估的默认准入阈值相同）。原生 IK 没有碰撞避免，首帧手贴近桌面或物体时可能穿透；这是方法本身的缺陷，计为该任务的失败。预检不通过时 prepare 照常完成并在 `initialization.json` 记录穿透；plan 不运行 MPC，只封存该初态（`deployment: initial-pose-only`，不含控制）。客户端照常提出这个初态，评估以 `initial_collision` 记录失败，全部预定 seeds 留在分母中。若评估在更宽松的阈值下接受了该初态，客户端在第一个控制周期明确报错，不发送任何控制。

### 3. 每条 sequence 离线规划一次

```bash
spider -m spider.h2r.plan --prepared "$PREPARED" --task "$TASK" \
  --seed 0 --device cuda:0 --output "$PLAN" > "$RUN/logs/plan.log" 2>&1
test -f "$PLAN/plan.json"
```

规划保留 upstream fast MPC 的最佳样本推进、重试和回退；规划 seed 0 与后续评估 seeds 分开。私有规划物理与动作周期均为 0.01 s，plan 以该原生周期发布：`plan.json` 记录 `control_dt_s`、输入身份、规划 seed、配方和文件 hash，`trajectory_mjwp.npz` 保存 `ceil(时长 / 0.01 s)` 个机器人位置目标及私有状态诊断，不保存物理 tick。只有完整成功的规划才生成可部署 manifest；失败不能用截断轨迹替代完整任务。

两类规划失败属于保留的原生行为，失败时目录内没有 `plan.json`：

- 上游 sanity check（在私有模型中保持首个控制 3 s，物体根漂移超过 0.01 m／0.3 rad 即停止规划）默认关闭：方法仓库的 `spider/h2r/config/h2r.yaml` 设 `mpc.sanity_check_seconds: 0.0`。部分任务首帧物体由手握持，保持首个控制时物体不会静止。`--config` 设 `mpc.sanity_check_seconds: 3.0` 可恢复上游行为。
- 重试与回退用尽后的不可恢复失败（`failure.json`、`trajectory_failed.npz`）。

部署交付**完整 `$PLAN` 与其绑定的 `$TASK`**，同时保存 `$PREPARED` 和规划日志以便追溯。评估只回放具名机器人位置目标，plan 中的物体和机器人状态只是私有规划诊断。

### 4. 统一评估、控制核验与计分

以下运行独立评估 `sim` 的 10 个 seeds。以下命令沿用前文变量。

```bash
BATCH=$(bench create-evaluation-batch --root "$OUT/evaluation" --label spider)
bench prepare-metrics task="$TASK" batch="$BATCH" name="$NAME"
SPEC="$BATCH/inputs/metric-specs/$NAME"
bench declare-evaluation --batch "$BATCH" --method spider --case "$NAME" \
  --task "$TASK" --spec "inputs/metric-specs/$NAME" --run-prefix "$NAME-spider" \
  --backend mujoco --modes sim --training-backend mjwarp \
  --variant offline-control-replay

MODE=sim
SOCKET="/tmp/h2r-spider-${MODE}-$$.sock"
ROLLOUT="$BATCH/rollouts/$NAME-spider-$MODE"
bench evaluate-server task="$TASK" spec="$SPEC" mode="$MODE" backend=mujoco \
  training_backend=mjwarp socket="$SOCKET" batch="$BATCH" name="$NAME-spider-$MODE" \
  video.enabled=false > "$BATCH/logs/server-$MODE.log" 2>&1 &
EVAL_PID=$!
until [ -S "$SOCKET" ]; do
  kill -0 "$EVAL_PID" || { cat "$BATCH/logs/server-$MODE.log"; exit 1; }
  sleep 1
done
(cd "$SPIDER_ROOT" && CUDA_VISIBLE_DEVICES= "$SPIDER_ENV/bin/python" -m spider.h2r.evaluation \
  --plan "$PLAN" --task "$TASK" --socket "$SOCKET" \
  --output "${ROLLOUT}-controller" > "$BATCH/logs/controller-$MODE.log" 2>&1)
wait "$EVAL_PID"
(cd "$SPIDER_ROOT" && CUDA_VISIBLE_DEVICES= "$SPIDER_ENV/bin/python" -m spider.h2r.check \
  --plan "$PLAN" --task "$TASK" --run "$ROLLOUT" \
  --output "$BATCH/reports/replay-check-$MODE.json")
bench summarize-evaluations --batch "$BATCH"
```

客户端在 start 中声明自己的控制周期 `control_dt_s = 0.01`，并核对协议、`task_id` 及关节名称与单位；回放不读取观测，不请求 body 或接触。评估物理步长由评估决定（默认 300 Hz），客户端只从 `hello.dt_s` 得知，每个动作保持 `0.01 / dt_s` 个物理步，最后一个动作可更短；0.01 s 不是物理步长的整数倍时 start 被拒绝。对整个 suite，用 `declare-evaluation --suite` 声明，再按 `list-suite` 的顺序对每个 case 重复第 2–4 步，见[评估整个 suite](../evaluation.md#评估整个-suite)。

`spider.h2r.check` 核对输入身份、评估接收的初态、逐次提交的控制及其 tick 和时间覆盖，物理步长与每周期步数取自 rollout 的 `run.json`。提前失败只检查已执行前缀。完整执行需同时满足 `full_time_coverage` 和 `complete`，操作成功仍读取共同指标。回放客户端与核验均在 CPU 运行。产物路径及失败分母见[共同约定](README.md#运行与结果约定)。

### 范围与限制

当前 prepared／plan 格式为 `spider-h2r-v6`／`spider-h2r-plan-v6`，prepared 记录参考种类（本配方为 Mink IK），plan 记录配方。更换 task 需重新 prepare／plan。下面的验证记录取得于 v5 格式，v6 只增加了这些记录字段，算法未变。

适配采用上游 `44717007` 的 `ik_fast.py` 与 `run_mjwp_fast.py`。训练（规划）与评估的初态相同：参考首帧的物体姿态、IK 机器人初态、零速度、无 warm-up；规划在私有 MJWarp 世界以 0.01 s 步长进行，评估在共同模型上以评估步长进行，两者的接触求解不同，plan 是开环回放，不随评估状态修正。没有在线执行入口：真实评估动作不能撤销，无法保留上游回退。

保留的原生限制：IK 没有碰撞避免或速度约束（首帧穿透计为失败，见上）；HOT3D、TACO 没有上游 fast 配方，基础默认值每 0.4 s 重规划 32 轮，规划耗时明显长于 ARCTIC／OakInk2 配方。数据集配方存在不代表对应任务规划成功。

已验证范围（2026-11-15，suite `h2r-v1-00df5729`，Sharpa Wave，MuJoCo `sim`、seeds 0／1、300 Hz）只说明链路可执行，不是方法成绩：

| 任务 | 规划 | 两个评估 seed |
| --- | --- | --- |
| OakInk2 右手单手 `scene_01__A005…st06` | 原生配方，103 s | `target_end` |
| OakInk2 双手 `scene_02__A007…st01` | 原生配方，122 s | `target_end` |
| ARCTIC `s01-box_use_01` | 原生配方 22 min 未完成（15.0–16.5 s 处未通过原生跟踪门槛，逐级重试中）后停止；改用关闭跟踪门槛与重试的调试配置，444 s | `object_deviation`（18.97 s） |
| HOT3D `P0001_a9d6c83d_seg017` | 原生配方第一个重规划步 378 s 未通过跟踪门槛后停止；改用 8 轮并关闭跟踪门槛与重试的调试配置，248 s | `target_end` |
| TACO `seq_20230930_121` | prepare 被初态预检拒绝（手—桌面穿透 20–25 mm） | 未运行 |

对整个 suite 的 prepare 与 sanity check 诊断：40 个任务中 12 个被初态预检拒绝（TACO 7、OakInk2 4、HOT3D 1），另有 3 个不满足 sanity check。以上是第一轮的结果；之后预检不通过改为计为失败、sanity check 默认关闭，见下方第二轮。右手任务的 plan 还在 600 Hz 评估步长与 `sim-dr` 下完成回放和核验。其余 suite 任务的规划与评估、左手单手任务、MJWarp 评估 backend 以及 ARCTIC／HOT3D 原生配方的完整规划尚未运行。

第二轮（2026-11-15，SPIDER `d8e1ccc` 起：IK 初态穿透计为失败，上游 sanity check 默认关闭；suite `h2r-v1-15c73556`，四个数据集统一滑动摩擦 2.0）：

| task | 规划 | 两个 seed 的结束原因 |
| --- | --- | --- |
| TACO `seq_20230930_121` | 初态预检不通过，plan 只封存初态（15 s，不运行 MPC） | `initial_collision`：右手掌与桌面 25.5 mm、左手食指近节 24.6 mm，均超过 20 mm |
| OakInk2 `scene_03__A004…st07`（此前不满足 sanity check） | 原生配方 40 min 未完成，期间反复出现 `nefc overflow`（OakInk2 配方的约束容量 350 不足） | 无 plan |
| HOT3D `P0011_cd22f5e0_seg006`（此前不满足 sanity check） | 调试配置（关闭跟踪门槛、8 轮），398 s | `target_end` |
| TACO `seq_20231103_139`（此前不满足 sanity check） | 调试配置，371 s | `target_end` |

三个 rollout 的 `spider.h2r.check` 均确认提交控制与 plan 一致；`initial_collision` 一例没有提交任何控制。

## 适配实现

面向开发者：fork 内 H2R 入口的模块分工与实现要点。

SPIDER fork 有两个配方，在评估清单中声明为不同的 variant。正式配方是上游的 CPU workflow：`spider.h2r.prepare --reference-from` 从同一 task 的 FlashCHORD prepared 导入 V2D Sharpa IK 的关节参考（核对 `task_id` 与文件 hash，不运行 IK）；`spider.h2r.cpu_plan` 由 `task.scene_xml` 在内存中编译私有模型，只改私有步长并按 task 的 `compiled.json` 设置执行器阻尼（该值随 MuJoCo 版本变化），再调用上游的 `run_cpu.track` 在 MuJoCo CPU 批量接口上规划。规划为 20 Hz 控制、100 Hz 私有物理，纯 CPU，使用独立环境（MuJoCo 4.0.1）；循环、回退和 pass 判定是上游文件，判定只记入 plan，不是成绩。plan 封存每个控制帧最终的具名关节位置目标，同样离线回放。下面两段描述可选的 fast MJWarp 配方。

SPIDER fork 的 `spider.h2r.prepare`（不带 `--reference-from`）只读取 bench 分发的完整 task，通过 `preprocess/ik_fast.py` 调用 upstream Mink IK、3 帧平滑与差分。方法侧 `spider.quaternion` 在平滑前对齐 free-root 四元数符号、平滑后归一化，再差分 qvel；`kinematics`／`reference` 保留原插值位置、标量处理及源时间映射，旋转采用符号对齐后的归一化线性插值（NLERP）。方法平滑参考与共同物体初态分开。prepared 只封存参考、标定、配置和机器人初态，不含物理场景；规划与回放都要求 `sign-continuous-mean-nlerp-v1` 标记，`scene` 重新验证 task，在共同模型内存中添加 tracking sites；MJWarp 只调整私有 timestep。配置从固定基础 YAML 和对应数据集 fast override 解析；HOT3D 没有专用 override。

`spider.h2r.plan` 通过 `sampling_fast` 选择最后一轮的最佳样本，`controller` 复用其 post-step 状态与快照，`fast_loop` 保留原生 local retry、boost、固定锚点回退及失败退出。默认 `num_dr=1` 保持 nominal，不产生上游非零偏移。规划失败保留诊断，不封存不完整 plan，也不缩短共同计分分母。plan 按 100 Hz 的私有控制周期保存，客户端在 start 中声明该周期，它须是评估物理步长的整数倍。`evaluation --plan` 在 CPU 上向独立评估器回放控制，sim／sim-dr 全部 seeds 复用同一 plan_id；新版不支持不能完整回退的 `--prepared` 在线模式。产物版本为 v6，绑定 `task_id`、`demo_id`、`robot_id` 并记录参考种类与配方，更换 task 后需重新 prepare／plan；两个配方的 prepared 不能互换。所有方法逻辑留在 SPIDER；bench 持有任务、独立物理评估与共同指标。

SPIDER 的 `spider.h2r.check --plan --task --run` 在 CPU 上读取 plan、bench 的 `events.jsonl` 与实际物理记录，核对任务／产物身份、具名初态、提交控制及时间覆盖，物理步长与每周期步数取自 rollout 的 `run.json`；支持 sim／sim-dr 的全部 seeds 或指定 episode。提前失败只确认已执行前缀的一致性，保留终止原因与覆盖率；检查结果不代替共同计分，也不创建在线 MPC 或物理世界。
