# 共同物理评估

`prepare-task` 把一个 demo 包和一个 robot 包装配成任务包：共同示范、机器人和两者装配后的完整物理模型。任务不含方法、控制频率或评估设置，同一任务供所有方法使用，格式见[格式规格](formats.md#task)。`evaluate-server` 持有选定 backend 的物理世界，并固定评估设置：物理步长、初始化准入、DR、终止与记录网格。方法在独立进程中声明自己的控制周期，接收评估观测（`sim-dr` 可含噪声与延迟），只提交具名机器人关节目标（位置、base 的速度或腕部位姿，按 `hello.joint_controls`）；计分始终读取真实状态。`prepare-metrics` 固定共同计分配置，`score-evaluation` 和 `summarize-evaluations` 读取实际 rollout 计算指标。最小协议示例见 [examples/clients/hold_pose.py](../examples/clients/hold_pose.py)，各方法入口的状态见[方法使用](methods/README.md)。完成 rollout 不表示任务成功。

单个任务由 `prepare-task` 生成；`prepare-suite` 生成整个有序的任务列表，[对整个 suite 的评估](#评估整个-suite)直接读取其中的 task。

统一评估默认声明 **`method-sim` 与 `sim`**。`method-sim` 导入方法自己的 rollout，`sim` 在 MuJoCo 或 MJWarp 上独立运行。需要共同 DR 时显式选择 `sim-dr`。`sim2sim` 保留为实验性路径，待物理语义与支持完善后再纳入标准流程。

## 评估批次与目录

共同评估统一使用 `runs/evaluation/<batch_id>/`，一个批次可包含多个任务、方法、backend 和多次计分。开发试跑也使用这个入口；故障注入和功能检查使用 `runs/checks/`。目录位置不代表正式成绩。

```bash
BATCH=$(uv run --no-sync h2r-bench create-evaluation-batch --label sharpa-box-dev)
```

命令打印新批次的绝对路径。默认根目录是当前工作目录下的 `runs/evaluation`，通常从仓库根目录运行；可用 `--root /path/to/evaluation` 指定其他根目录。`batch_id` 为 `YYYYMMDD-HHMMSS-<label>`，取创建时的太平洋时间 `America/Los_Angeles`，自动处理 PST/PDT。同秒同名追加 `-02`、`-03`，并发创建也不覆盖已有目录。批次创建后名称不变；清单的 `created_at` 保留 UTC offset。目录按本地时间排序，夏令时回拨的重复小时内，精确先后应读取 `created_at`。

```text
<batch_id>/
├── evaluation_set.json                 # 预定评估集合；创建时 entries 为空
├── inputs/
│   ├── tasks/<name>/                   # 任务包，含 demo 与 robot 的副本
│   └── metric-specs/<name>/            # 固定计分规格
├── rollouts/<name>/
│   ├── run.json
│   ├── resolved_config.yaml            # mode/backend、物理步长、初始化准入、DR 配方、轨迹数及 seeds
│   ├── compiled.json                   # 名义物理与有效参数核验
│   ├── effective_physics.npz            # 启用物理 DR 时的逐 world 参数
│   ├── events.jsonl
│   └── seed-N/                        # physical.npz/.jsonl、result.json、randomization.json
├── reports/<report_id>/
│   ├── summary.json                  # 逐 sequence／总体、轨迹摘要与输入清单快照
│   └── results.md                    # 同数据生成的完整表格
└── logs/                              # 启动命令重定向的日志
```

下列命令可把输出放进批次，显式输出路径仍受支持：

| 命令 | 批次选项 | 输出位置 |
| --- | --- | --- |
| `prepare-task` | 没有批次选项，用 `--output "$BATCH/inputs/tasks/box-sharpa"` | `inputs/tasks/box-sharpa/` |
| `prepare-metrics` | `batch="$BATCH" name=box-sharpa` | `inputs/metric-specs/box-sharpa/` |
| `declare-evaluation` | `--batch "$BATCH" --run-prefix box-flashchord-mujoco-01` | `evaluation_set.json` 中每个 mode 一个 entry |
| `evaluate-server` | `batch="$BATCH" name=box-flashchord-mujoco-01` | `rollouts/box-flashchord-mujoco-01/` |
| `summarize-evaluations` | `--batch "$BATCH"` | `reports/<Pacific timestamp>/` |
| `score-evaluation` | `--batch "$BATCH"` | `reports/<Pacific timestamp>/seed-N/`，单 run 明细 |

除 `prepare-task` 只接受 `--output` 外，`--batch` 与 `--output` 二选一；Hydra 对应 `batch=` 与 `output=`。省略 `--name`／`name=` 时生成太平洋时间戳名称，已有同名目录追加序号；显式名称已存在时拒绝覆盖。名称只接受字母、数字、点、下划线和连字符，并以字母或数字开头。准备输入和执行 rollout 时建议显式命名，以便提前写入评估清单。每次重新计分生成新报告，原始轨迹保持不变。

例如，在统一的 bench 环境中运行：

```bash
# demo 包由 preprocess-human-demo 生成，robot 包由 prepare-robot 生成；两条命令都打印包目录。
# robot 包的手须与 demo 的 task.hand_sides 相同。
uv run --no-sync h2r-bench prepare-task \
  --demo /path/to/demo --robot /path/to/robot \
  --output "$BATCH/inputs/tasks/box-sharpa"

uv run --no-sync h2r-bench prepare-metrics \
  task="$BATCH/inputs/tasks/box-sharpa" batch="$BATCH" name=box-sharpa

# 运行前声明集合：每个 mode 一个 entry，条件身份由同一 Hydra 配置解析。
uv run --no-sync h2r-bench declare-evaluation --batch "$BATCH" --method flashchord \
  --case box-sharpa --task inputs/tasks/box-sharpa --spec inputs/metric-specs/box-sharpa \
  --run-prefix box-flashchord-mujoco-01 --backend mujoco --modes sim --training-seed 42
uv run --no-sync h2r-bench evaluate-server \
  task="$BATCH/inputs/tasks/box-sharpa" spec="$BATCH/inputs/metric-specs/box-sharpa" \
  mode=sim backend=mujoco training_seed=42 socket=/path/to/shared/eval.sock \
  batch="$BATCH" name=box-flashchord-mujoco-01-sim > "$BATCH/logs/box-flashchord-mujoco-01-sim.log" 2>&1

# 方法客户端完成执行后汇总；自动读取批次根目录的清单。
uv run --no-sync h2r-bench summarize-evaluations --batch "$BATCH"
```

### 预先声明评估集合

批次清单使用[指标说明](evaluation-metrics.md)中的 `h2r-evaluation-set-v1`，由 `declare-evaluation` 在启动评估前追加：每个 mode 一个 entry，run 为 `rollouts/<run-prefix>-<mode>`，group 为 `<group-prefix>-<mode>`（省略时为 mode）。`--method` 必须是客户端 start binding 上报的方法身份（各方法见[方法使用](methods/README.md#运行与结果约定)）。命令按 `evaluate.yaml` 与 `--override KEY=VALUE` 解析评估条件，写入 `evaluation_mode`、`backend_implementation`、`dr_config_sha256`、该 task 的物理步长 `dt_s`、初始化准入规则 `initialization`、seed 外扰 `disturbance` 和物体偏离终止规则 `termination`。`--override` 可重复，接受 `dr.*`、`physics_hz=`、`initialization.*`、`disturbance.*` 与 `termination.*`，须与传给 `evaluate-server` 的同名 override 相同；run 记录的条件与声明不一致时汇总报错。`--seeds` 默认 0–9，另有 `--training-seed`、`--training-backend`、`--variant`、`--checkpoint-environment-steps`，以及关联构建耗时记录的 `--build-record`（见[记录构建与在线计算耗时](#记录构建与在线计算耗时)）。task／spec 路径存为相对批次的路径，可引用其他批次已封存的输入；对应 rollout 已存在、或重复声明同一 run／method-case-group 时拒绝。声明前先执行 `evaluate-server` 在创建评估世界之前所做的同一组检查（metric spec 属于该 task、按同一物理步长准备，记录网格覆盖任务终点），评估跑不起来的条目在声明时即报错，不进入集合。程序不扫描已完成目录来推导分母。上例只声明 `sim`，rollout 名为 `box-flashchord-mujoco-01-sim`。同一 task 和规格供所有方法引用，无须按方法复制。报告将输入清单快照内嵌于 `summary.json`，按报告目录重新计算路径；可将该文件直接传给 `--evaluation-set` 再次计分。

### 评估整个 suite

`declare-evaluation --suite` 一次声明一个方法在 suite 全部 case 上的评估，代替 `--case`、`--task`、`--spec` 和 `--run-prefix`：

```bash
SUITE=/path/to/suite
uv run --no-sync h2r-bench declare-evaluation --batch "$BATCH" --suite "$SUITE" \
  --method flashchord --backend mujoco --training-seed 42
uv run --no-sync h2r-bench list-suite "$SUITE"    # 每行：case_id <TAB> task 目录，按分发顺序
```

命令按 suite 的顺序处理每个 case：`case_id` 取 suite 中的 `<dataset>/<profile>/<robot>`，把其中的 `/` 换成 `-`、`+` 换成 `_` 得到名称 `<name>`；以默认指标配置和声明的物理步长在 `inputs/metric-specs/<name>/` 准备 metric spec，已存在时直接复用，因此同一批次里各方法共用同一份；rollout 声明为 `rollouts/<method>-<name>-<mode>`。其余选项（`--modes`、`--seeds`、`--override`、`--training-seed` 等）与单个 case 的声明相同；`--build-record` 的路径须含 `{case_id}`，逐 case 替换为该 case 的 `case_id`，每个 case 一个记录。task 路径记为 suite 内的 task 目录，不复制到批次。

评估仍按 case 逐个启动：对 `list-suite` 的每一行，以该 task、`inputs/metric-specs/<name>` 和 `name=<method>-<name>-<mode>` 启动 `evaluate-server` 并连接方法客户端，完整循环见 [README](../README.md#example-suite)。报告按数据集分节，每节的 Overall 只汇总该数据集的 case。

默认批次对每个 seq × 训练 seed × checkpoint 声明 `method-sim` 和 `sim`。两组共用 task、metric spec 和部署产物，分别导入方法内 rollout、执行 bench 物理评估，再汇总成绩。

`prepare-metrics` 将解析配置和覆盖参数保存在计分规格中。其他日志由启动命令重定向到 `logs/`。

### 记录构建与在线计算耗时

方法的构建阶段（准备与训练）在 bench 之外运行，用 `time-stage` 从外部计时：它在前台运行 `--` 之后的命令，命令结束后向该 case 的 JSONL 记录追加一行，并以命令自己的退出码退出。

```bash
timed() { /path/to/bench/.venv/bin/h2r-bench time-stage --record "$RUN/build.jsonl" "$@"; }
timed --stage prepare --artifact "$PREPARED/h2r_binding.json" -- env PYTHONPATH=... /path/to/method/python ...
CUDA_VISIBLE_DEVICES="$GPU" timed --stage train --artifact "$CHECKPOINT" -- bash /path/to/method/wrapper.sh ...
```

- 每行是一条 `h2r-build-stage-v1` 记录：阶段（`prepare`／`train`）、完整命令与工作目录、起止时间（太平洋时间）、单调时钟测得的墙钟 `wall_s`、退出码与状态（`succeeded`／`failed`／`missing_artifact`）、主机名与 CPU 数、`CUDA_VISIBLE_DEVICES` 及 `nvidia-smi` 列出的可见 GPU。`--artifact` 在命令成功后计算该文件的 sha256；命令成功却没有生成该文件时，状态为 `missing_artifact`，退出码为 1。
- 计时覆盖命令的全部子进程、编译与启动，不解析方法日志。失败和中断的尝试也会追加，汇总时单独计数；续训追加新的 `train` 行，成功耗时累加。终端中断由命令自己处理，发给 `time-stage` 的 SIGTERM／SIGHUP 转发给命令。
- 直接调用 bench 环境中的 `h2r-bench` 可执行文件（例如 `.venv/bin/h2r-bench`），不要经 `uv run` 启动：`uv run` 会改写子进程的 `VIRTUAL_ENV` 与 `PATH`。方法专用环境变量写在 `--` 之后的 `env` 中，只作用于被计时的命令；`CUDA_VISIBLE_DEVICES` 写在 `timed` 之前，`time-stage` 才能记录可见 GPU，命令继承同一设置。未设置时记录本机全部 GPU，表示可见而不代表实际使用。
- 一个记录对应一个 case 的一次构建（同一 prepared 与 checkpoint）；不同 case、训练 seed 或配方使用不同文件。
- 一次构建同时服务多个 case 时（例如一个策略在一组任务上联合训练），该阶段计入一份共享记录，用 `--cases` 列出它服务的全部 `case_id`，这些行写入 `cases` 字段。逐 case 的阶段（如逐任务准备）照常写入各 case 自己的记录；共享记录只含带 `cases` 的行。同一阶段可以两处都有（例如逐任务准备加上按组打包），该阶段的耗时为两者之和。

```bash
CUDA_VISIBLE_DEVICES="$GPU" /path/to/bench/.venv/bin/h2r-bench time-stage --record "$GROUP_RUN/build.jsonl" --stage train \
  --artifact "$CHECKPOINT" --cases taco/seq_20230930_121/vw_free_sharpa_wave ... -- bash /path/to/method/train.sh ...
```

声明时用 `--build-record` 关联逐 case 记录，用 `--shared-build-record` 关联共享记录（路径不替换 `{case_id}`，`--suite` 时每个 case 都须在记录的 `cases` 中）；两者可同时使用。汇总时共享部分并入它服务的每个 case 的构建，标出共享记录的 hash、服务的 case 数与共享部分的耗时，逐 case 显示该部分的全部耗时；分组合计中同一共享部分只计一次。`summarize-evaluations` 要求记录中最新一次成功的 `train` 产物 hash 等于 run 上报的 checkpoint hash（`binding.controller.sha256`），不一致时报错；任一方没有 hash 时标为 `unverified`。`prepare` 的产物 hash 只作来源记录。

在线计算由评估服务记入 `run.json`：`controller_start_wait_s` 是发出 hello 到收到 start 的等待（控制器加载与初始化），`controller_step_wait_s` 是等待控制指令的累计时间（不含物理与记录），另有已接受的控制步数 `control_steps` 与推进的物理 tick 数 `physics_ticks`。它们是同一 run 内全部 episode 一起推进的批次耗时，包含协议编解码；方法逐个 episode 推理时，数值随 seed 数增长。

耗时取决于硬件和同机负载：记录可见 GPU，但不记录同一 GPU 上的其他进程，比较资源时应固定硬件或并列说明。这些字段不改变 SR、AUC 等指标及比较分组；构建记录给出效率指标 `synthesis_time_ratio`（每 1 s 人类数据的成功构建耗时，CPU 阶段计入，失败尝试和评估 rollout 不计入；构建从未成功或全部轨迹都在初始化被拒的 sequence 不参与汇总），定义见[指标说明](evaluation-metrics.md#效率指标)。未用 `time-stage` 记录构建的方法，该指标显示为 unrecorded。报告字段见[指标说明](evaluation-metrics.md#统一报告与逐-sequence-结果)。

## 物体偏离终止

`conf/evaluation/evaluate.yaml` 的 `termination.object_deviation_m` 默认 1.0 m：计分物体自由根的 body 原点在记录网格上偏离同一时刻的共同参考超过该距离时，记录该帧并以 `object_deviation` 结束对应 seed。所有方法相同；`termination.object_deviation_m=null` 关闭。规则见[评估协议](evaluation-protocol.md#物体偏离终止)，对计分的影响见[指标说明](evaluation-metrics.md#物体偏离终止对指标的影响)。

## 接触采集

接触采集是只读观测：它决定 bench 采集并向控制器提供哪些接触，不改变碰撞检测、接触力求解或物理 rollout。各方法可按自己的观测需要选择，不同方法的选择不同时仍属同一比较条件。默认设置在 `conf/evaluation/evaluate.yaml`：

```yaml
contact_sensing:
  enabled: true
  include_robot_robot: false
```

默认采集机器人—物体与机器人—环境接触，排除同手内部和双手之间的接触信息。需要包含机器人之间接触的方法，在启动该方法的 `evaluate-server` 时加 `contact_sensing.include_robot_robot=true`（完整覆盖 `robot-all-v1`）；不使用接触的方法可加 `contact_sensing.enabled=false`。这些设置只用于启动评估服务，不进入 `declare-evaluation` 和评估条件身份；`run.json` 记录每次运行的实际设置与覆盖。

在示例 OakInk2 双物体任务上，以同一控制器分别用默认覆盖和完整覆盖运行 `sim` 与 `sim-dr`（各两个 seed），`physical.npz` 逐字节相同。完整覆盖增加机器人之间的接触传感器，即使控制器不请求接触，物理与记录耗时也约增加一倍，因此不作为所有方法的默认值。

任务允许接触观测（task 的观测许可为 `robot-all-v1`），实际采集范围由上述设置决定。控制器自行声明是否消费接触：`requirements.contacts=false` 只关闭向该控制器传输，不改变已注入的传感器与物理。接触只进入发给控制器的帧，因此 bench 仅在控制器请求时、于每个控制周期最后一个物理 tick 读取并解码，中间 tick 不读取。实际配置和覆盖保存在 `resolved_config.yaml`、`run.json`、`compiled.json`，并在 hello 中声明。

需要完整净接触力的客户端可能要求机器人之间的接触，例如 ManipTrans 的配方要求 `robot-all-v1` 覆盖。这类客户端应核验 hello 的覆盖声明并拒绝默认的缩减覆盖；它们的评估服务须以完整覆盖启动，不静默补零或修改 checkpoint。尚未实现接触观测的实验性 backend 在采集开启时仍明确拒绝。

## 物理步长与方法控制周期

任务的名义物理步长来自 demo 场景，公共默认为 300 Hz；计分采用共同的 30 Hz 规格。评估物理步长是评估设置：`conf/evaluation/evaluate.yaml` 的 `physics_hz` 默认为 `null`，使用任务的名义步长；显式数值覆盖它，对所有方法相同。任务终点须落在整数物理 tick 上。

控制周期由方法在 `start.requirements.control_dt_s` 中声明，bench 不为方法配置控制频率。它必须是物理步长的正整数倍，否则 start 被拒绝，不静默取整；最后一个控制区间可少于完整子步数。`run.json` 记录实际的 `dt_s` 与 `control_ticks`。

```bash
h2r-bench prepare-metrics task=/path/to/task output=/path/to/spec
h2r-bench evaluate-server task=/path/to/task spec=/path/to/spec \
  mode=sim backend=mujoco socket=/path/to/eval.sock output=/path/to/rollout

# 覆盖物理步长时，三处使用同一数值：
#   prepare-metrics ... physics_hz=240
#   declare-evaluation ... --override physics_hz=240
#   evaluate-server ... physics_hz=240
```

命令均在同一个 bench 环境运行；服务启动后连接方法客户端。metric spec 绑定 task 和物理步长，不绑定方法：`evaluate-server` 拒绝按其他步长准备的规格。

同一比较组固定任务、物理步长、backend、机器人能力、初始化准入、目标和扰动条件，只允许方法控制周期不同。控制周期不同的方法使用同一 task 和 metric spec，以 `task_id` 配对；物理步长和初始化准入规则属于评估条件，二者不同的结果不归入同一组。记录网格与计分网格不随控制周期变化。

## 环境与运行

资产准备、准入检查、任务准备和评估共用 [bench 环境](../README.md#install)：MuJoCo／MJWarp 4.0.1、UniSim（在 `pyproject.toml` 中以 git commit 固定，安装时需访问 GitHub）、CUDA 12.8 Torch 2.9。方法继续使用自己的环境。评估按 task 的 `compiled.json` 核对实际运行的模型；其他 MuJoCo 版本生成的物理输入须重新准备。

UniSim 2.8.4 在 MJWarp 上只接受 `data="found force pos" num="1"` 形式的 body 对接触传感器，bench 注入的手指接触力与接触观测传感器在创建世界时被拒绝，`backend=mjwarp` 无法运行（[unisim #552](https://github.com/unilabsim/unisim/issues/552)）。该问题在 UniSim 2.8.5 修复，当前固定的版本已包含修复，但 `backend=mjwarp` 尚未在其上重新运行验证。本文与[评估协议](evaluation-protocol.md)中关于 MJWarp 的行为说明在 UniSim 2.2.4／MJWarp 3.11 上核对，尚未在当前版本重新验证。

```bash
# 在统一 bench 环境中运行；输出目录必须不存在。
uv run --no-sync h2r-bench prepare-task \
  --demo /path/to/demo --robot /path/to/robot --output /path/to/task

uv run --no-sync h2r-bench evaluate-server \
  task=/path/to/task mode=sim backend=mujoco training_seed=42 \
  socket=/path/to/shared/eval.sock output=/path/to/rollout
```

`evaluate-server` 只接受 Hydra 的 `key=value` 写法，字段见 [evaluate.yaml](../conf/evaluation/evaluate.yaml)；未知字段被拒绝。

每个 **seq × 训练 seed × checkpoint × 评估条件** 默认评估 **10 条轨迹**。默认批次导入 10 条 `method-sim` 轨迹，再用服务执行 10 条 `sim` 轨迹；确定性方法可用 `--method-sim-trajectories 1` 声明一条方法内轨迹。一次 `evaluate-server` 调用服务一个任务、一个 checkpoint 和一种条件；多个 seq、训练 seed 或条件分别启动，并使用独立的输出目录和 socket。`training_seed` 标记该 checkpoint 的训练来源，不修改物理初态或控制器随机流；无训练的方法可留空。checkpoint 仍由方法客户端选择，bench 不读取或切换权重。

轨迹数由 [evaluate.yaml](../conf/evaluation/evaluate.yaml) 的 `num_trajectories` 与 `seeds` 共同确定：两者均为 null 时使用 10 条；只给 `'seeds=[11,23]'` 时自动使用列表长度；只给 `num_trajectories=20` 时生成 seed `0..19`。同时显式给出两者时必须一致，seeds 必须唯一、非负。每个 seed 对应一条独立轨迹；例如两个训练 seed 在每种条件下各 10 条，标准两种条件共 40 条。训练 seed 与评估 seed 分别记录。

### 评估服务模式与共同 DR

场景编译选项属于 suite 版本（`suites/<version>/physics/mujoco.yaml`），Motrix 运行设置在 `conf/evaluation/backends/`，参数归属与生效时机见[数值配置与封存](evaluation-protocol.md#数值配置与封存)。MuJoCo／MJWarp 使用任务中的封存 MJCF，切换 backend 不会重新加载数值默认值。

| mode | backend | 默认值 | 评估条件 |
| --- | --- | --- | --- |
| `sim` | `mujoco`、`mjwarp` | `mujoco` | 名义物理加微小的 seed 外扰，关闭 DR |
| `sim-dr` | `mujoco`、`mjwarp` | `mujoco` | 同样的 seed 外扰，加共同配置的观测、时序与物理扰动 |

省略模式时使用 `sim`，单次调用不会自动执行两种条件。非法组合及 `sim` 下的 `dr.enabled=true` 在创建世界前报错。用进程级 `CUDA_VISIBLE_DEVICES` 选择 MJWarp GPU；一次创建 N 个 GPU world 并批量推进。MuJoCo 经 UniSim／mjbatch CPU 线程池推进 N 个独立环境；`workers=0` 使用 backend 默认线程数，显式 worker 数独立于轨迹数。内存不足不会自动减小 N 或切换 backend。两种模式都对物体施加按 seed 寻址的微小分段常值外力（`disturbance.*`，见[Seed 外扰](evaluation-protocol.md#seed-外扰)），使确定性控制器在不同 seed 下也有少量差异；`disturbance.enabled=false` 时名义条件下不同 seed 可以产生相同轨迹。评估重复不代表独立训练。

```bash
# 同一完整控制器，两个 seed，在 MJWarp 中施加共同扰动。
uv run --no-sync h2r-bench evaluate-server \
  task=/path/to/task socket=/path/to/shared/eval.sock output=/path/to/sim-dr \
  mode=sim-dr backend=mjwarp training_seed=42 training_backend=mjwarp \
  num_trajectories=2 'seeds=[11,23]'

# 以下普通 Hydra override 可追加到上述命令。
# dr.shared.observation_noise.finger_joint_half_range_rad=0.015
# dr.shared.action_lag.choices_s=[0,0.01,0.02]
# dr.shared.object_force.enabled=false
# dr.shared.object_mass.multiplier_range=[0.95,1.05]
```

共同扰动的分布、单位、时序与随机流见[评估协议](evaluation-protocol.md#共同-dr)，seed 外扰见[Seed 外扰](evaluation-protocol.md#seed-外扰)。初始化的固定规则和穿透阈值 `initialization.max_penetration_m` 见[初始化](evaluation-protocol.md#初始化与初始帧碰撞检查)。

### 方法客户端与视频

服务就绪后，在方法自己的环境启动完整控制器，调用及部署产物见[方法接入](methods/README.md)。socket 目录须存在，两端应能访问同一文件。

物理评估关闭连接与 backend 后默认自动导出视频，开启物体参考，关闭机器人参考。需要 IK 参考时显式设置 `video.references.robot_hand.enabled=true`、`path` 和所需手侧，启动前会校验参考文件及其任务绑定。配置、外观、重渲染与错误处理见[评估视频](evaluation-video.md)。运行后的渲染错误不改变物理记录和计分。

## 计分与汇总

运行前用 `prepare-metrics` 冻结计分规格，并将其传给 evaluator；集合分母由运行前声明的 `evaluation_set.json` 决定。指标、失败处理和报告字段见[指标说明](evaluation-metrics.md)。

```bash
uv run --no-sync h2r-bench prepare-metrics \
  task="$BATCH/inputs/tasks/box-sharpa" batch="$BATCH" name=box-sharpa
uv run --no-sync h2r-bench score-evaluation \
  --run /path/to/rollout --spec /path/to/metric-spec --output /path/to/new-scores
uv run --no-sync h2r-bench summarize-evaluations --batch "$BATCH"
```

单次计分产生逐 seed 明细；集合汇总默认只生成 `summary.json` 和 `results.md`，每次重算创建新报告。报告包含输入集合快照，可作为再次汇总的 `--evaluation-set`。原始轨迹和旧报告保留。

## 方法内 rollout（method-sim，自报）

除独立评估外，每个方法还可以交出它在自己仿真里的 rollout：同一个 task、同一个部署产物，只有物理世界换成方法训练或规划时所用的仿真。bench 不重新 rollout，只导入方法交来的状态并用共同指标计分，条件名为 `method-sim`。它是自报结果：不进排名，不与 `sim`、`sim-dr` 合组，报告和看板都标明“self-reported”。它与规则里的“原生复现”不同，后者指方法在自己的任务和场景上复现原论文结果。

方法内 rollout 须满足以下条件，并在包里逐项写明，否则导入被拒绝：

| 项目 | 要求 |
| --- | --- |
| 任务 | 同一个 `task_id`；从参考第 0 帧开始，1 倍速，覆盖完整任务时长 |
| 部署产物 | 与提交给独立评估的是同一个 checkpoint 或 plan（hash 相同），确定性动作 |
| 物理世界 | 方法训练或规划时所用的仿真器、步长与求解设置 |
| 初态 | 评估初态：方法交给评估的机器人初态、物体取参考首帧、全部速度为零、没有 warm-up |
| 辅助与扰动 | 没有虚拟物体控制、辅助力、课程重力、重置或按参考写入状态；没有扰动和随机化 |
| 提前结束 | 方法自己的失败终止可以保留并如实记录；不得因“已成功”而提前结束 |
| 记录 | 每个物理步记录一次广义坐标，首个状态为 0 s 的初态；方法不自己重采样 |
| 条数 | 确定性仿真 1 条；不完全确定的 GPU 仿真从同一初态并行 10 个 world，各算一条 |

方法用 `h2r_io.method_rollout.write_method_rollout` 写出[方法内 rollout 包](formats.md#方法内-rollout-包)，其中还带方法按自己的标准给出的判定。各方法的导出入口见[方法使用](methods/README.md)。

```bash
bench() { uv run --no-sync h2r-bench "$@"; }
# 与 sim 一起预先声明；确定性仿真用 --method-sim-trajectories 1，默认 10。
bench declare-evaluation --batch "$BATCH" --method spider --case demo --task "$TASK" \
  --spec inputs/metric-specs/demo --run-prefix spider --backend mujoco \
  --method-sim-trajectories 1
bench import-method-rollout --package /path/to/method-rollout --task "$TASK" \
  --spec "$BATCH/inputs/metric-specs/demo" --batch "$BATCH" --name spider-method-sim
bench summarize-evaluations --batch "$BATCH"
```

`import-method-rollout` 不创建仿真，写出一个普通的 rollout 目录（`mode: method-sim`、`provenance: self_reported`），之后的计分、汇总、回放与独立评估的 rollout 相同：

1. 校验包的格式、文件 hash、task 身份、名称和运行条件；声明确定性的仿真只能有一条轨迹。
2. 首个状态的物体须等于 task 的参考首帧，否则整个包被拒绝；机器人初态用 task 模型做与评估相同的准入检查，超出关节限位记为 `invalid_initialization`，穿透超限记为 `initial_collision`，该条没有有效帧。
3. 状态重采样到共同记录网格（默认 30 Hz）：网格时刻恰好是记录时刻时直接取该状态，否则用经过全部记录状态的三次样条插值（姿态用旋转样条），不外推。记录间隔大于网格间隔的包被拒绝。240 Hz、120 Hz 的记录每个网格时刻都对齐，100 Hz 的记录每三个网格时刻有两个需要插值。
4. 部件与腕部位姿由 task 模型对重采样后的广义坐标做正向运动学得到，与同一时刻的关节位置一致。
5. 事后施加 bench 的物体偏离终止：物体偏离参考超过 `termination.object_deviation_m` 的那一帧起截断，原因记为 `object_deviation`；方法自行提前结束的记为 `method_terminated`。两者都按提前终止计分。

`run.json` 的 `method_rollout` 记录原包的位置与清单 hash、方法上报的仿真说明、成功标准、每条轨迹的方法判定和重采样情况。tick 只是计分时钟上的时间标签，步长取自 metric spec；方法自己的物理步长在仿真说明里。

汇总时每个方法的 `method-sim` 单独成组，不与其他方法配对，也不参与跨方法的加速度与 jerk 配对。同一批次里同一方法、同一 case、同一训练 seed 的 `method-sim` 与 `sim`／`sim-dr` 必须是同一个部署产物（controller 上报的各个 `*sha256` 相同），否则汇总报错。报告在各组表格之前给出一张对照表“Method rollouts (self-reported)”，每个方法 × case 一行：方法判定通过的条数、`method-sim` 的 SR 与 AUC、`sim` 与 `sim-dr` 的 SR 与 AUC，以及 SR 差（`sim` 减 `method-sim`）。这个差值里除了仿真器的差别，还有 bench 的 seed 外扰；各方法的仿真器不同，`method-sim` 一列不能在方法之间比较。

导入的 run 可以用 `view-evaluation` 回放。结果面板在发布视图中把 `method-sim` 显示为第一个条件列，`sim`、`sim-dr` 在它之后（单条件视图默认仍是 `sim`）；在不选发布的视图里，它的 backend 记为 `method／method`，因此单独成为一个 context。

## HTML 结果面板

```bash
uv run --no-sync h2r-bench view-evaluation-results \
  --root runs/evaluation --releases runs/results --host 127.0.0.1 --port 11119
```

浏览器打开 `http://127.0.0.1:11119`；远程机器可转发此端口。顶部的 Results 默认显示最新创建的[结果发布](#结果发布release)（`--release <name>` 指定其他发布），也可切换到 `All reports (exploration)` 浏览全部报告；没有发布时直接显示全部报告。该入口只需要 bench 核心环境，使用标准库 HTTP server 与包内 HTML／CSS／JavaScript（ES modules，无构建步骤），不加载 simulator、方法 runtime 或 GPU，不进行计分与物理推进。

面板以 `--root` 下全部 `h2r-summary-v2` 报告为数据源，按「报告组 × sequence」建立结果索引。`reports/` 下只有含 `summary.json` 的目录算报告，`score-evaluation` 的单 run 明细目录不列入；其他格式的报告显示为错误，需重新生成。已保存的 comparison 复用来源 rollout，只在 Reports 中按报告范围打开，不进入默认矩阵。

| 页面 | 行为 |
| --- | --- |
| Matrix | 行按 dataset 分组列出 sequence，列为方法（`method`，有 variant 时为 `method · variant`）。单元格显示所选指标：百分比按 0–100% 着色，其他指标按可见范围、指标方向着色，深色为更好；效率显示为倍率（如 `1600×`），没有构建记录时显示 `unrecorded`，悬停给出构建耗时、人类时长、已记录与计入的 sequence 数及未计入的原因；`Not evaluated` 与数值 0 分开显示。dataset 行为该方法的合并结果并显示覆盖度 k/N，覆盖不全时弱化。有已录视频的单元格带 ▶，点击在当前页弹窗播放，←/→ 在同一方法列、同一条件内切换 sequence |
| Sequence | 单个 sequence 下各方法、各训练 seed 的全部指标，按三组指标（Tracking Accuracy、Efficiency、Action Quality）切换；同一行各方法的 `task_id` 不一致时给出警告；有已录视频时，每个条件下按同一 evaluation seed 并排各方法的视频，可同时播放 |
| Method | 单个方法在全部 dataset／sequence 上的结果，每个 dataset 先列合并结果，再逐 sequence 列出；未评估 sequence 保留为空行 |
| Result | 单元格的来源报告、checkpoint、条件与全部版本，可指定矩阵使用的版本；有多个已记录训练进度时绘制指标随 checkpoint 的变化；逐 evaluation seed 查看成功状态、失败原因、指标与逐手加速度、jerk、逐手指接触事件计数明细，标出并直接显示有视频的 seed |
| Reports | 浏览批次与报告、打开 Markdown、只看单份报告，并组装跨批次对比 |

顶部的 Context 固定机器人（`robot_id`）、评估 backend 与计分协议，不同 context 只能切换，不能在同一矩阵中并列。Condition 选择评估条件：`sim`、`sim-dr` 等模式，以及 DR 配置、物理步长和初始化准入规则；同一模式下这些设置不同的结果列为不同条件。也可选 `Side by side` 在每个方法下并列各条件。所有选择写入 URL，可直接分享链接。

单元格默认取同一 context、条件、sequence 与方法下 `created_at` 最新的报告；每个训练 seed 单独取值和显示，不合并。Result 页可改用较旧版本（单元格标记 `pinned`），仅影响当前浏览会话。多个 checkpoint 不生成合并均值，也不按评估成绩自动选 best。曲线横轴使用已记录的训练进度，iterations 与 environment_steps 不混在同一轴上，不表示不同方法具有相同训练预算。

Matrix 表头下的 `All sequences` 按方法、条件与训练 seed 分别汇总，并遵循共同 sequence 筛选。Efficiency 在跨数据集、单个数据集和方法页都用所选序列的总处理耗时除以总演示时长。其他指标在矩阵顶行显示逐序列等权均值，计入数值 0，排除缺失或不适用的值。

dataset 合并结果由服务端从所选单元格的逐轨迹记录重新计算，复用 `summarize-evaluations` 的 seed-first 汇总：每个 sequence 只计一次，相同 rollout 去重，失败轨迹保留预定分母；计分代码、汇总口径、context、条件、方法或训练 seed 不一致时不合并，并显示为不可用。默认每个方法合并自己已评估的 sequence；勾选「sequences common to all visible methods」后只用所有可见方法都已评估的 sequence，这一交集只在用户显式选择时使用。

方法显示名与顺序来自可选的 [results_view.yaml](../conf/evaluation/results_view.yaml)，可用 `--view-config` 指定其他文件。列表顺序同时固定方法颜色，未列出的方法按名称排在后面，使用中性色；该文件不影响计分或比较身份。面板不在每份报告中复制网页资源；逐轨迹详情按需加载，视频支持 Range 请求。`Refresh` 重新发现报告并清空合并结果缓存，不读取物理数组。视频是 run 的附件（`seed-<k>/video.mp4` 与 run 根目录的 `video.json`），面板只读取 `video.json` 判断哪些 seed 可播放：要求该 seed 状态为 complete、MP4 存在，且视频记录的 `run.json` hash 与计分时相同；不满足时显示不可用，不触发渲染。补录视频用 `render-evaluation-video`（见[评估视频](evaluation-video.md#独立重渲染)），不改变 release 选定的结果。没有报告的批次在 Reports 中显示为未计分；坏文件保留错误提示，不影响其他报告。

## 跨批次对比

Batch 保存执行来源，report 保存一次计分结果，comparison 引用多个报告中的选定结果。对比复用 `h2r-summary-v2`，仍只生成 `summary.json + results.md`，不复制 rollout、视频或网页资源。

在 Reports 页对报告点击 `Select groups for comparison`，逐组 `Add` 到对比选择。可选 cohort label 用于命名实验；同名、同方法／训练 seed／训练进度／机器人／backend 的分批结果会汇入同一组。不同 checkpoint 或条件不能在同一 case 内混合；独立执行复用同一 case/evaluation seed 时需使用不同 label。

`Preview comparison` 读取所选报告的逐轨迹摘要，重算每个 sequence 和 Overall，并以该预览为报告范围打开矩阵；`Save previewed comparison` 将预览保存为新的 comparison 批次。来源报告以路径和 SHA-256 固定，原始数据保持原位。表格将各方法对齐到 sequence，未评估的 sequence 显示 `Not evaluated`，不补零或自动取交集。训练 seeds 始终分别显示，std 仍指 evaluation seeds，不产生训练 seed 的隐式混合均值。

相同的规范化 run 路径和 evaluation seed 只计一次，包括通过符号链接或其他报告复用的轨迹；按选择顺序保留首次出现的记录，并显示去重数。不同分数或来源版本会报错。复制到另一条路径的独立 run 不按数值相同自动合并。失败及缺失轨迹的预定分母保留，Overall 从逐轨迹摘要计算，不平均多个 report 的 Overall。

对比是描述性并列展示，不推断配对关系。页面与 Markdown 显示任务／参考／机器人／backend／观测、样本数和 evaluation seed 的差异及缺失记录；缺失 backend 配置不被视为一致。计分协议、汇总口径或计分代码不同的报告不能直接合成，需要先显式生成一致版本的报告。原有严格比较组与 Action Quality 指标配对的规则保持不变。

保存的 `evaluation_set.json` 和报告都内嵌 `comparison.selections`，每项包含 `report`、`groups`、`sha256` 和可选 `label`。路径相对包含它的文件。复现保存的选择：

```bash
uv run --no-sync h2r-bench compare-evaluations \
  --evaluation-set /path/to/comparison/reports/report-id/summary.json \
  --batch /path/to/comparison
```

也可在普通 evaluation set 中声明 `comparison: {"title": "Experiment", "selections": [...]}`，使用上述入口生成对比；`groups` 使用来源 `summary.json` 中的 group ID。此入口不重新计分。来源报告缺少逐轨迹明细或计分代码记录时，先对来源批次运行 `summarize-evaluations --batch ...`，然后选择新报告。

## 结果发布（release）

批次与报告在 `runs/evaluation/` 原地保留，作为全部执行与计分记录；确认用于看板和论文的结果单独整理成发布，位于 `runs/results/<name>/`。发布只引用来源报告和 rollout，不复制、不重新计分；未被任何发布引用的批次就是备份。

发布先固定目标表格，再逐格填入结果：

| 文件 | 内容 |
| --- | --- |
| `release.json` | 创建后不再修改：suite 的 case 与 `task_id`、方法列表（即列顺序）、训练 seeds、evaluation seeds、评估 backend，以及每个 mode 的完整评估条件（实现、DR hash、物理步长、初始化准入、seed 外扰） |
| `selections.jsonl` | 只追加：每格选用的报告与 group、报告 SHA-256、rollout、checkpoint、计分协议与代码版本、加入时间；替换时记录原选择与原因 |
| `efficiency.jsonl` | 可选，只追加：`training_iterations` 发布中每格的效率 checkpoint，记录内容与 `selections.jsonl` 相同 |
| `frozen/` | 冻结后生成：`summary.json` 与 `results.md`（`h2r-summary-v2` 对比格式），作为论文表格来源 |

一格是 mode × case × 方法 × 训练 seed，最多一个结果。评估条件按与 `declare-evaluation` 相同的方式解析（默认配置加可选 `--override`），因此分多次、多批跑出的结果只要条件一致就能填入同一发布：

```bash
bench() { uv run --no-sync h2r-bench "$@"; }
bench create-release --name paper-v1 --title "Paper v1" --suite /path/to/suite \
  --method my-method --method flashchord --method flashdexretarget   # 默认 method-sim、sim，训练 seed 42，evaluation seeds 0–9
bench add-to-release runs/results/paper-v1 --report "$BATCH/reports/<report-id>"
bench show-release runs/results/paper-v1                                 # 每个方法 × mode 的已填／目标格数
```

同一训练方法的 checkpoint 消融可在创建发布时指定 `--efficiency-metric training_iterations`。该发布的看板在 Efficiency 栏显示控制器上报的已完成训练迭代数。数据集和全体序列按所选序列等权求均值；缺少迭代记录时显示未记录。默认的 Efficiency 栏使用处理时长与示范时长之比。

这类发布可以为每格另选一个效率 checkpoint，例如各项指标取成绩最好的 checkpoint，效率取最早达到要求的 checkpoint：

```bash
bench add-to-release runs/results/my-ablation --report "$BATCH/reports/<best>"                    # 格子的结果
bench add-to-release runs/results/my-ablation --report "$BATCH/reports/<earliest>" --efficiency   # 效率 checkpoint
```

`--efficiency` 把报告中的结果记入 `efficiency.jsonl`，检查与普通加入相同，并要求 checkpoint 记录了训练迭代数。Efficiency 栏只统计效率 checkpoint 的迭代数，其余指标、视频与轨迹明细仍来自格子的结果；格子下方注明效率 checkpoint 的成功条数，结果页列出其路径与来源报告。发布一旦有 `efficiency.jsonl`，没有效率 checkpoint 的格子显示未记录，不回退到结果的 checkpoint。`create-release --from` 一并复制效率 checkpoint；冻结报告不含训练迭代数。

`create-release --modes method-sim sim sim-dr` 在默认两列之外加入共同 DR 条件；`--modes` 的顺序就是发布的列顺序，`paper-v1` 把 `method-sim` 放在第一列，之后是同一部署产物的 `sim` 与 `sim-dr`。`method-sim` 的条件只固定各方法共有的部分（计分时钟步长与初态准入规则），各方法的仿真说明记在各自的结果里；一格有 1 条轨迹（确定性仿真）或与 evaluation seeds 同样多的条数；它与同一方法、同一 case 的 `sim`／`sim-dr` 格子须是同一个部署产物，否则被拒绝。看板把这一列标为 `method-sim (self-reported)`，格子下方显示方法判定通过的条数。

`--mode-methods MODE=METHOD[,METHOD...]` 让一个 mode 只对部分方法设目标格，记在该 condition 的 `methods` 中；未列出的方法在这一列没有格子，看板显示 `Not targeted`，冻结与进度也不计入。例如 `--modes method-sim sim sim-dr --mode-methods sim-dr=my-method`：各方法均报告 `method-sim` 和 `sim`，`sim-dr` 只报 my-method，用于额外讨论参数不确定与感知误差下的表现。

`add-to-release` 逐 group、逐 case 检查后只写入通过的格子，并列出跳过和拒绝的原因：

- 跳过：方法、训练 seed 或 mode 不在发布中，该 mode 不以此方法为目标，或 case 不在 suite 中。
- 拒绝：评估条件、评估 backend、机器人名称与发布不同；`task_id` 与 suite 不同（下述过渡情形除外）；evaluation seeds 不同；计分协议与已选结果不同；同一报告中多个 group 争用同一格（用 `--groups` 指定）。
- 计分代码版本由第一条选择固定，不同版本需要新建发布。saved comparison 不能作为来源，应加入它引用的原始报告。
- 过渡情形：2026-11-18 之前生成的 demo 包在 `scene.json` 中记录了预处理源码 hash、依赖版本与配置文件 hash（`recipe.implementation`、`recipe.versions`、`recipe.history.config_files`、`parameter_sources.config_files`），内容相同的 task 因此有另一个 `task_id`。报告记录的 task 目录仍在磁盘上、且与 suite 中同一 case 的 task 只差这些字段时（robot、task 场景与编译参数、demo 其余文件逐字节相同），结果被接受，选择记录的 `task_equivalence` 写明规则与原 `task_id`。绑定旧 `task_id` 的 checkpoint 继续在原 task 目录（如 `runs/suites/h2r-v1-15c73556`）上评估；相应方法在新 suite 上重新训练前，这些目录不能删除。
- 已有结果的格子默认不覆盖；`--replace --reason "..."` 显式替换，原选择留在记录中。同一方法的部署 variant（如 FlashDexRetarget 的 `composite-object`）填入该方法的列，并在格子与结果页标出。

来源可以通过不同路径给出（例如经符号链接）；记录的是从发布目录出发、经发布自身上级目录的相对路径，换一台机器或挂载位置仍可读取。

冻结后发布拒绝任何修改：

```bash
bench freeze-release runs/results/paper-v1                    # 存在空格时报错
bench freeze-release runs/results/paper-v1 --allow-incomplete # 截止冻结，空格列入 summary.json
bench create-release --name paper-v2 --from runs/results/paper-v1   # 基于它开新草稿：同一目标表格与当前选择
```

看板的发布视图由目标表格决定行、列与条件，空格显示 `Not evaluated`；每格的任务身份取 suite 中该 case 的 `task_id`（加入时已逐格核对），经过渡等价规则加入的格子在 Result 页另列实际评估的 `task_id`。Matrix 与 Sequence 的 task 不一致警告因此不会在发布视图中由这一过渡差异触发；全部报告视图仍按实际评估的 `task_id` 判断。顶部显示草稿／冻结状态与已填格数；冻结后可直接打开其 Markdown。dataset 行的合并结果允许同一 dataset 的 case 使用不同机器人包（例如单手任务），因为每格的 `task_id` 已与 suite 核对。来源报告移动、改变或缺失时，该格不显示并列入页面提示。

## Viser 轨迹回放

`view-evaluation` 读取 task 与评估目录，使用 CPU 回放已保存状态。使用统一 bench 环境中的 `mujoco`、`viser` extras。回放不导入方法 runtime 或 UniSim，也不需要 GPU、checkpoint 或原始数据集。

```bash
uv run --no-sync h2r-bench view-evaluation \
  --run /path/to/evaluation-run \
  --task /path/to/task \
  --seed 11 --host 127.0.0.1 --port 11111
```

默认端口为 `11111`，浏览器打开 `http://127.0.0.1:11111`；远程访问可使用 SSH 端口转发。省略 `--task` 时读取 `run.json` 的 `task_path`，相对路径按评估目录解析；跨机器读取时用 `--task` 提供可访问的位置，仍严格核对 task ID 和资源校验和。`--seed` 只决定最初选择，界面保留全部 seed。

英文面板提供 seed 切换、播放／暂停、循环开关、记录帧滑块、上一／下一帧、播放倍率、终止原因和实际时域覆盖。`Preprocessed human demo` 展示共同示范的数据集、sequence（`profile`）、参与手、参考频率与 demo ID；`Recording` 展示 task ID、机器人、rollout 保存目录、当前 seed 目录与实际读取的 NPZ／JSONL 绝对路径，切换 seed 时同步更新。信息来自已校验的 task 及其 demo，无需访问原始预处理目录。

机器人、实际物体、桌面、参考物体和参考人手可分别显隐；参考默认隐藏，物体参考为绿色半透明。机器人按具名关节位置做正向运动学，实际物体直接使用记录的部件位姿，模型取 task 的完整视觉场景；不依赖运行时丢弃视觉几何的 `materialized.xml`。

默认开启 `Play` 和 `Loop`，加载或切换到有至少两个状态的 seed 后自动循环播放其实际记录区间；关闭 `Loop` 后在最末有效状态暂停，手动拖动／逐帧操作会暂停播放。失败轨迹只循环已有前缀，空 episode 或单状态记录不自动播放。物理状态按记录网格（默认 30 Hz）回放，倍率只改变观看速度。参考人手／部件位置做线性插值、部件旋转做 quaternion SLERP，按当前物理时间对齐并显示对应源帧。回放只计算几何变换，不调用物理 `step`／动力学 `forward`，不重新计算控制或生成评估成绩。

优先读取 `seed-N/physical.npz`；尚未封存时读取 `physical.jsonl` 的有效前缀，只忽略最后一条未写完的 JSON，拒绝中间损坏的记录。Viewer 加载的是文件快照，不实时跟随仍运行的 evaluator。没有有效物理状态的 seed 仍可选择，显示原因并隐藏动态对象；提前失败的轨迹不会被补齐到任务终点。

源码位于 `evaluation/visualization/viser.py`。当前核对范围是 Sharpa 双手／box 的 MuJoCo、MJWarp 和 MotrixSim 记录，以及中断前缀和空 episode；显示支持该路径使用的 mesh 与 box 几何，其他几何类型明确报错。

任务、在线消息、backend 支持与限制见[评估协议](evaluation-protocol.md)；方法自身训练环境的诊断结果与共同评估成绩分别保存。
