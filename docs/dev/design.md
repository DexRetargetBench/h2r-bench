# h2r_bench 架构设计

本文说明 h2r_bench 的结构、设计理由和已知取舍，供 review 代码与框架时参考。用法见 [README](../../README.md) 与 [integrate-a-method.md](../integrate-a-method.md)，模块与调用链见 [architecture.md](architecture.md)，字段级规格见 [formats.md](../formats.md)、[evaluation-protocol.md](../evaluation-protocol.md)、[evaluation-metrics.md](../evaluation-metrics.md)。

## 1. 定位与边界

bench 要回答的问题是：给定同一段人手—物体示范、同一个机器人和同一套物理条件，各方法的**完整重定向流水线**（各自的 IK、参考处理、训练或规划、部署控制器）在物理闭环中能让物体复现示范运动到什么程度。

```text
共同示范与任务 ──► 外部方法（自己的仓库、环境、simulator）：IK、训练、规划 …
                        │ 控制器进程
                        ▼ Unix socket：观测 ⇄ 关节位置目标
          bench 物理评估（MuJoCo / MJWarp）──► rollout ──► 指标 ──► 报告 / 发布
```

| 归 bench | 归方法仓库 |
| --- | --- |
| 数据集解码、坐标与单位规范化、共同去噪、物体物理、机器人资产 | 方法专用参考、机器人 IK、接触特征、平滑 |
| task 封存、评估场景、初始化准入、物理推进、扰动、终止、记录 | 训练／规划环境、奖励、网络、MPC、checkpoint |
| 计分、汇总、结果发布 | 观测特征、归一化、策略状态、动作解码、滤波 |

这样划分的原因：

- **方法依赖互不兼容。** 各 baseline 依赖不同的 Python 版本、simulator（IsaacGym、Genesis、MJLab、Newton 等）和 RL 框架。装进同一环境会让 bench 承担全部依赖维护，并可能改变方法行为。
- **重写方法不可信。** 把方法搬进统一 runtime 成本高，且结果难以算作原方法的结果。bench 不随方法数量增长而积累 IK、奖励或控制算法。
- **只汇总各仓库原生成绩不可比。** 各仓库的任务裁剪、物理、初态和指标都不同。
- **完整控制器无法只导出 actor。** 观测构造、内部状态、低频策略与高频反馈的调度都是控制语义的一部分，因此 bench 接收的是一个完整的控制器进程，而不是一个网络。

代价是：结果衡量的是“方法从自己的训练／规划环境迁移到共同评估环境”后的整体表现，不能直接归因于某个算法模块；共同环境中的失败也不等于算法本身无效。

## 2. 核心不变量

| 不变量 | 落实方式 |
| --- | --- |
| 同一比较组固定任务、完整机器人能力、初始化和评估物理 | 以 `task_id` 配对方法；手型与手集合不同即为不同机器人条件；条件身份字段不一致则拒绝汇总（第 5 节） |
| 计分时钟、目标轨迹、速度、片段归 bench | 目标来自 task 内 demo 的参考，metric spec 由 bench 封存；方法的内部参考不参与计分 |
| 方法只能提交关节目标 | 协议只有 `start.initial_robot` 与 `step.joint_targets`；标量关节由模型中的位置（或 base 的速度）执行器驱动，free joint 虚拟腕的目标是世界系腕部位姿，由 bench 声明的 UniSim 浮动根位姿伺服驱动 |
| 方法不能 reset、加力、改场景或提前结束 | 协议没有这些消息；评估场景只取自封存 task，方法提交的模型或路径不会进入 evaluator |
| 初始化固定 | 物体取参考第 0 帧、全部零速度、无 warm-up；方法只给一次机器人初态，bench 检查关节限位与穿透 |
| 所有声明的轨迹都计入分母 | 运行前用 `declare-evaluation` 写入集合；崩溃、超时、初态被拒都记为失败，汇总不扫描目录反推分母 |
| 主要指标只来自 bench 的物理 rollout | 计分读取 bench 在共同网格上记录的真实状态；观测噪声和延迟不影响记录与计分 |

## 3. 数据模型

### 四种封存包

| 包 | 格式 | 内容 | 身份 |
| --- | --- | --- | --- |
| demo | `h2r-demo-v1` | 一条 sequence 的 30 Hz 人手（MANO）与物体参考、名义物理场景、预处理报告 | `demo_id`：清单（含配方 key 与全部文件 hash）的 hash |
| robot | `h2r-robot-v2` | 一种手型中参与任务的手：MJCF、编译参数、关节语义 | `robot_id`：同上 |
| task | `h2r-task-v1` | 一个 demo、一个 robot 及两者装配后的 `scene.xml`、`compiled.json` | `task_id`：由 `demo_id`、`robot_id`、场景 hash、编译参数 hash 决定 |
| suite | `h2r-suite-v1` | 有序的 case 列表，内含共享的 demo、robot 与 task | `suite_id`：由名称和有序的 `(case_id, task_id)` 决定 |

- **内容寻址。** id 由清单内容按规范化 JSON 计算（`h2r_io/files.py` 的 `content_hash`），每次读取重新计算并核对全部文件 hash，被改动的包直接被拒绝，不会被悄悄评估。demo 的 `input_key` 不含预处理代码、依赖版本和配置文件 hash，因此只有内容变化才会产生新 id。suite 的 `provenance`（配置 hash、bench commit）不进入身份。
- **摆放无关。** task 可以引用 suite 内共享的 demo／robot，也可以独立打包；`scene_sha256` 按独立打包时的路径写法计算，两种摆放的 `task_id` 相同。
- **task 不含方法、控制频率和评估设置。** 物理步长覆盖、穿透阈值、DR、扰动、终止和记录频率都属于评估配置。这样同一 task 可以供所有方法和所有评估条件使用，评估设置的变化不会改变任务身份。
- **五个数据集同一格式。** ARCTIC、OakInk2、HOT3D、TACO、DexterHand 的包在文件、键和数组名上完全相同；数据集差异只存在于预处理适配器中。

### `h2r_io`：唯一读取实现

`packages/h2r-io/src/h2r_io/` 负责读取上述四种包、核对身份，并实现在线协议的收发（`client.py`）。bench 自己的任务准备、评估、计分和查看工具也通过它读取，因此读取逻辑只有一份。它只依赖 NumPy 和标准库，支持 Python ≥ 3.10、NumPy 1.23–2.x，比 bench 本身的依赖范围更宽（bench 要求 Python 3.11、NumPy < 2）。

`h2r_io` 是同一仓库中的独立包 `h2r-io`（`packages/h2r-io/`），bench 以 uv workspace 依赖它，方法以 `h2r-io @ git+…@h2r-io-v<版本>#subdirectory=packages/h2r-io` 写进自己的依赖。方法不安装 bench，原因：

- bench 的基础依赖（`numpy<2`、`hydra-core==1.3.2`、Python 3.11）与部分方法环境冲突；这些方法依赖 NumPy 2 或 Python 3.10。`h2r-io` 只要求 NumPy，两者都兼容。
- 读取格式和协议是数据约定，方法只需固定与所评估 task 匹配的加载器版本，不必跟随 bench 的其他改动。

过渡期间，尚未改用依赖的方法仍可用 `h2r-bench export-loader` 复制加载器（附带记录来源 commit 与文件 hash 的 `SOURCE.json`），用 `check-loader` 核对副本；副本可能落后于 bench，这是改用依赖的原因。

## 4. 运行时模型

| 要素 | 设计 |
| --- | --- |
| 进程 | `evaluate-server` 加载一个 task，持有物理世界；方法控制器是独立进程 |
| 传输 | AF_UNIX socket，只接受一个连接；每条消息为 4 字节大端长度加 UTF-8 JSON，上限 32 MiB |
| 协议 | `h2r-evaluation-v2`：`hello` → `start` → (`frames` ⇄ `step`)* ；出错回 `error` 且不推进物理 |
| 批量 | 多个 evaluation seed 各为一个独立 world，在同一连接上同步推进；`step` 必须恰好覆盖全部仍活动的 episode。MJWarp 在一张 GPU 上批量运行 N 个 world，MuJoCo 经 UniSim 在 CPU 上运行同样的 N 个 world |
| 控制周期 | 方法在 `start.requirements.control_dt_s` 中声明，须为物理步长（默认 1/300 s）的正整数倍，否则拒绝，不取整；实际每周期步数记入 `run.json.control_ticks` |
| 记录网格 | 所有方法统一 30 Hz（`record_hz`），与控制周期无关；计分网格须是其子集 |
| 时间语义 | 按仿真时间推进：等待控制器不推进物理时间，等待耗时另行记录；单条消息超时默认 120 s |
| 故障隔离 | 初态或控制目标无效只结束对应 seed；连接或批次故障终止剩余 seed，保留已记录的物理前缀 |

观测只包含具名、带单位与坐标约定的状态，不传 simulator 对象。方法须在 `start` 中声明读取的全部 body，frame 只包含这些 body；接触观测按需请求，不可用时明确拒绝，而不是返回空值。

**为什么用独立进程加 socket，而不是 Python API 或 gym 接口：**

- **依赖与 simulator 隔离。** 方法可以留在自己的解释器、CUDA 栈和 simulator 中，bench 的环境也不被方法依赖污染。
- **任意语言和环境。** 协议是长度前缀 JSON，`examples/clients/hold_pose.py` 只用标准库就能实现完整客户端。
- **世界的所有权清晰。** gym 式接口通常把 `reset`、`step` 和环境对象交给调用方；这里方法拿不到世界对象，协议里也没有 reset、施力或终止的入口，不变量由结构保证，而不是靠约定。
- **控制语义完整保留。** 方法在自己的进程里维持策略状态、历史与多频率调度，bench 只看到具名位置目标。

代价：每个控制周期一次 JSON 往返，其开销计入 `run.json` 的控制器等待时间；只支持同一台机器上的进程通信，不同隔离环境之间须共享 socket 所在目录；一次 `evaluate-server` 只服务一个 task、一个 checkpoint 和一种条件，整个 suite 的评估由调用方逐 case 启动。

## 5. 评估条件

| 条件 | 物理 | 是否排名 |
| --- | --- | --- |
| `sim` | 名义物理加微小的 seed 外扰 | 是 |
| `sim-dr` | 同样的 seed 外扰，加共同的观测噪声与偏置、观测／动作延迟、摩擦、质量惯量、质心、执行器与关节参数随机化和外力脉冲 | 是 |
| `method-sim` | 方法在自己 simulator 中对同一 task、同一部署产物的 rollout，由 bench 导入并用共同指标计分 | 否，自报，单独成组 |

- **seed 外扰。** 名义物理是确定性的，确定性控制器在各 seed 下会得到相同轨迹。bench 对每个自由物体施加分段常值的微小外力（默认线加速度标准差 0.1 m/s²），使 seed 之间有少量差异，暴露“恰好走通”的脆弱结果。它是评估设置，与 DR 分开配置，方法不能选择或关闭。
- **DR 只依赖 task、seed 和配置。** 随机流按 `task_id`、evaluation seed、扰动项、实体和 tick 寻址，与方法、控制周期、checkpoint、backend 和其他 episode 无关，所以同一 task／seed 的所有方法拿到相同的扰动样本。唯一与状态有关的是外力脉冲的门控：脉冲开始时物体若接触桌面或固定支撑，这次脉冲就被跳过。
- **条件身份。** `conditions.py` 定义的条件身份为 `evaluation_mode`、`backend_implementation`、`dr_config_sha256`（只含启用且非零的项）、物理步长 `dt_s`、初始化准入规则、seed 外扰参数和物体偏离终止阈值。`declare-evaluation` 与 `evaluate-server` 用同一 Hydra 配置解析这些字段，分别写入声明和 `run.json`；两者不一致时汇总报错，不同条件的结果不会合成一组。接触采集范围等只读观测设置不属于条件身份，各方法可按需选择。
- **`method-sim` 的边界。** 它须使用与独立评估相同的部署产物（hash 一致），从评估初态开始，不得有辅助力、扰动或 reset。bench 只校验格式与初态、重采样、做正向运动学并事后施加物体偏离终止，无法核验方法 simulator 的动力学，因此它只作为参照，不进排名，各方法之间也不比较。

## 6. 计分与结果

处理顺序固定为 **声明 → 运行 → 计分 → 汇总 → 发布**：

1. `prepare-metrics` 为一个 task 封存 metric spec：表面采样点、计分网格、阈值。spec 绑定 `task_id` 与物理步长，不绑定方法；`evaluate-server` 拒绝按其他步长准备的 spec。
2. `declare-evaluation` 在运行前写入 `evaluation_set.json`，固定方法、case、seed 和条件身份，即分母。
3. 运行只产生记录（`run.json`、逐 seed 的 `physical.npz`、`result.json`），物理执行与计分分离；修改展示或增加诊断指标不需要重新仿真。
4. `score-evaluation`／`summarize-evaluations` 只读 spec 和记录，每次生成新报告，原始轨迹不变。

主要指标：SR（每个 30 Hz 帧上物体表面平均误差 ≤ 5 cm、各部件姿态和各 hinge ≤ 30°，且 rollout 完整）、ADD-AUC₁₀ 的 All／SR 两列、仅对成功轨迹统计的跟踪误差、对全部完整 rollout（不论成败）统计的机器人加速度、jerk、接触抖动率（CCR）、接触力波动、接触覆盖率与抓握力，以及由 `time-stage` 构建记录给出的处理耗时比。汇总先在每个 evaluation seed 内对 case 等权平均，再对 seed 等权平均并报告样本标准差。提前失败的轨迹在 AUC 中保留完整参考帧数作分母，不能靠只在成功前缀上计算误差获益。

**结果发布（release）。** 用于看板和论文的结果单独整理：`create-release` 先固定目标表格（suite 的 case 与 `task_id`、方法列、训练 seed、evaluation seed、backend 和每个 mode 的完整条件身份），`add-to-release` 逐格核对后追加来源报告（只追加，替换须写明原因），`freeze-release` 生成冻结报告，之后拒绝任何修改。发布只引用来源报告和 rollout，不复制、不重新计分。

## 7. 物理 backend

- 标准评估使用 MuJoCo（CPU）和 MJWarp（GPU），均通过 UniSim 访问，由 `backend=` 选择；二者运行同一份封存 MJCF。
- 场景装配、初始化准入、任务和指标只使用普通数据（MJCF、NumPy 数组、JSON）；simulator 相关代码集中在 `evaluation/backends/`。共同的初始穿透检查对所有 backend 都使用 MuJoCo 几何。
- `sim2sim`（MotrixSim）仅为实验性路径：不纳入标准评估，未实现接触观测和 DR。
- DR 参数有跨 backend 的共同物理定义，放在一份 `dr/shared.yaml` 中；各 backend 施加后回读实际生效值。相同参数下 MuJoCo 与 MJWarp 使用相同样本，但物理轨迹可以不同。

公共核心不绑定单一 simulator 的考虑：评估 backend 与方法的训练／规划 backend 分开定义，不因某个方法原生支持某引擎就把它定为共同 backend；同时也不预建通用的多 backend 框架或任意资产转换器，只覆盖实际比较所需的引擎和资产。

## 8. 配置

- 使用 Hydra；`conf/` 在 wheel 中打包为 `h2r_bench/_conf`，`config.config_directory()` 同时支持源码目录和安装包，安装后可在仓库外运行。`evaluate-server` 只接受 `key=value` 写法，未知字段被拒绝。
- 物理默认值的传递链：

```text
suites/<version>/physics/mujoco.yaml（公共默认：300 Hz、CCD、solver、接触参数）
  → suites/<version>/preprocess/scene_defaults.yaml 合入 scene（数据集／物体／序列层可显式覆盖，来源记入 parameter_sources）
  → demo 包封存的 scene.json / scene.xml
  → prepare-task 原样装配进 task（不接受数值覆盖）
  → 评估只能用 physics_hz 改变步长
```

- 机器人碰撞几何的摩擦与执行器参数来自机器人配置；物体、桌面和支撑的摩擦来自场景配置；其余接触参数对全部碰撞几何统一取场景值。
- 修改公共默认值只影响重新生成的 demo，已有 demo 和 task 不变；要采用新设置须重新预处理，并产生新的 `task_id`。MuJoCo／MJWarp 运行时读取 task 中的 MJCF，不重新加载当前默认值；编译参数核验包含 MuJoCo 版本。

## 9. 已知取舍与局限

| 项 | 说明 |
| --- | --- |
| 安装体积 | `evaluation` extra 在只有 CPU 的机器上也会安装 MJWarp 和 CUDA 版 PyTorch（数 GB） |
| 训练初态与评估初态不同 | 评估从参考第 0 帧、零速度开始；各 baseline 保留原生训练配方，其训练 reset 分布（带参考速度、随机张开手指等）与评估初态的差异不作修正，读结果时须一并考虑 |
| 迁移差距计入成绩 | 方法的训练／规划物理频率与评估不同，部署只要求控制周期是评估步长的整数倍；sim-to-sim 迁移损失属于被比较的内容 |
| `sim-dr` 的公平性 | 各 baseline 训练时的 DR 不一致，`sim-dr` 上的横向对比不一定公平；发布可用 `--mode-methods` 只为部分方法设置 `sim-dr` 目标格 |
| `method-sim` 无法核验 | bench 不重新 rollout，只能检查格式、初态与产物 hash；方法判定与共同 SR 口径不同 |
| 脉冲门控依赖状态 | `sim-dr` 中同一 task／seed 下不同方法实际受到的外力脉冲可以不同；物体始终不离开桌面的任务不受脉冲 |
| 逐位确定性 | MJWarp 在接触闭环下不保证固定 seed 的逐位重现；支持声明覆盖物理执行和观测语义，不覆盖逐位确定性 |
| 计分时刻离散 | SR 只检查 30 Hz 网格上的时刻，不保证两帧之间无短暂越界；更换为更高或不整除的计分频率须重新执行物理 |
| 指标覆盖 | 指标衡量物体运动复现与机器人运动平滑性，不评价是否保留了示范中的抓法 |
| 机器人范围 | 手型只有 Sharpa Wave：v0.1 只有 free joint 虚拟腕 `vw_free_sharpa_wave`，只打包双手（v0.0 的 6 关节虚拟腕 `vw_xyz_sharpa_wave` 已移除，见 tag `suite/v0.0`）；schema 支持带 base 与躯干的真实双臂，当前版本没有这样的机器人；机器人按 `<arm>_<hand>` 命名，手型相关配置按 `hand` 共用 |
| 接触采集开销 | 包含机器人之间接触的完整覆盖使物理与记录耗时约增加一倍，因此不是默认值 |
| 耗时可比性 | 构建与在线耗时取决于硬件和同机负载；记录可见 GPU，但不记录同一 GPU 上的其他进程 |
| 产物绑定 task | 方法产物通常绑定 `task_id`；demo、robot 或场景内容任何变化都会产生新 id，相应产物须重建 |
| 批次命名 | 批次名与报告名使用太平洋时间（`America/Los_Angeles`）；夏令时回拨的重复小时内须以清单中的 `created_at` 判断先后，环境缺少时区数据时创建批次会失败 |

## 10. 代码阅读入口

| 主题 | 文件 |
| --- | --- |
| 总览 | [README](../../README.md)、[architecture.md](architecture.md)、`pyproject.toml` |
| 数据模型与身份 | `packages/h2r-io/src/h2r_io/files.py`、`packages/h2r-io/src/h2r_io/task.py`、`packages/h2r-io/src/h2r_io/demo.py`、`packages/h2r-io/src/h2r_io/suite.py`、`src/h2r_bench/evaluation/task.py`、`src/h2r_bench/loader.py` |
| 运行时与协议 | `src/h2r_bench/evaluation/server.py`、`packages/h2r-io/src/h2r_io/client.py`、`src/h2r_bench/evaluation/episode.py`、`examples/clients/hold_pose.py` |
| 评估条件 | `src/h2r_bench/evaluation/conditions.py`、`src/h2r_bench/evaluation/declaration.py`、`src/h2r_bench/evaluation/randomization.py`、`conf/evaluation/evaluate.yaml`、`conf/evaluation/dr/shared.yaml` |
| 计分与发布 | `src/h2r_bench/evaluation/specification.py`、`src/h2r_bench/evaluation/scoring.py`、`src/h2r_bench/evaluation/aggregate.py`、`src/h2r_bench/evaluation/release.py`、`src/h2r_bench/evaluation/method_rollout.py` |
| 物理 backend | `src/h2r_bench/evaluation/backends/unisim.py`、`src/h2r_bench/evaluation/backends/randomization.py`、`src/h2r_bench/evaluation/initialization.py` |
| 配置 | `src/h2r_bench/config.py`、`suites/<version>/physics/mujoco.yaml`、`suites/<version>/preprocess/scene_defaults.yaml`、`suites/<version>/robot/vw_free_sharpa_wave.yaml` |
