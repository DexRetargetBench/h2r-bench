# 方法使用

每个方法的文档记录源码路径、独立环境、输入准备、规划／训练、部署、共同评估和产物。算法与方法专用控制仍由外部 codebase 维护。

各方法的 H2R 入口只读取一个 task 目录，经 [`h2r_io`](../formats.md#加载器-h2r_io) 读取：各方法依赖 `h2r-io` 包，固定在前开发仓库 `dex-synth/h2r_bench` 的 tag `h2r-io-v1`（ManipTrans 仍携带复制的副本；本仓库从 `h2r-io-v3` 起发布，尚未有方法改用），并使用 `h2r-evaluation-v2` 协议。H2R 适配代码（含方法内 rollout 导出）位于各方法公开 fork 的 `main` 分支：

| 方法 | fork | 分支 |
| --- | --- | --- |
| FlashCHORD | [dex-synth/video_to_data](https://github.com/dex-synth/video_to_data)，`robotic_grounding/flash_chord` | `main` |
| SPIDER | [dex-synth/spider](https://github.com/dex-synth/spider) | `main` |
| ConTrack | [dex-synth/ConTrack](https://github.com/dex-synth/ConTrack) | `main` |
| ManipTrans | [dex-synth/ManipTrans](https://github.com/dex-synth/ManipTrans) | `main` |
| FlashDexRetarget | [dex-synth/FlashDexRetarget](https://github.com/dex-synth/FlashDexRetarget) | `main` |

**已验证范围**：每个方法至少在五个任务上（四个数据集各一条 sequence，另加一个右手任务）用缩短的预算跑通“准备 → 规划／训练 → 部署 → `sim` 评估”，用于确认链路，不代表方法成绩。各页记录了该方法实际验证过的任务、结果与原生限制。这些验证都在 v0.0 的 `vw_xyz_sharpa_wave`（六关节虚拟腕）上；该机器人已从当前版本移除，各方法页中的命令与结果只能用 git 历史中的代码复现（tag `suite/v0.0`，或 vw_xyz 仍在 v0.1 中的最后一个提交 `cb1c94d`）。当前 v0.1 唯一的机器人 `vw_free_sharpa_wave`（腕部以世界系位姿控制，[机器人](../robots.md#vw_free_sharpa_wave)）尚无方法适配。

各页末尾的“适配实现”一节面向开发者，说明 fork 内 H2R 入口的模块分工。

| 方法 | 完整流程 | 交给评估的产物 |
| --- | --- | --- |
| FlashCHORD | [flashchord.md](flashchord.md) | 完整 prepared 与配套 policy checkpoint |
| SPIDER | [spider.md](spider.md) | 每条 sequence 规划一次的完整 plan 与绑定 task；CPU 配方（正式）与 fast MJWarp 配方（可选）各自声明为一个 variant |
| ConTrack | [contrack.md](contrack.md) | prepared、checkpoint 及同名 JSON |
| ManipTrans | [maniptrans.md](maniptrans.md) | 两侧通用 base、逐任务 prepared 与完整 deployment |
| FlashDexRetarget | [flashdexretarget.md](flashdexretarget.md) | 每个数据集一个训练组：逐任务 prepared、打包组、训练 run（最终 checkpoint 与原生成功归档） |

## 从 sequence 准备共同输入

各页命令使用下列变量，执行前按自己的机器设置：

| 变量 | 含义 |
| --- | --- |
| `BENCH` | 本仓库的 checkout，已按 [README](../../README.md#install) 安装 bench 环境（`$BENCH/.venv`） |
| `OUT` | 输出根目录；方法产物、批次、日志和 socket 都放在它下面 |
| 各页的 `<方法>_ROOT`、`<方法>_ENV` | 该方法 fork 的 checkout，与按 fork 内说明安装的独立环境 |

`bench` 是调用 bench 环境中 `h2r-bench` 的 shell 函数：

```bash
bench() { "$BENCH/.venv/bin/h2r-bench" "$@"; }
```

方法的训练、规划和评估客户端都在方法自己的环境中运行，不安装 bench；bench 与方法之间只通过 task 目录、方法产物和评估 socket 交互。

正式比较使用同一份 suite：`bench prepare-suite` 生成全部任务，方法以 `h2r_io.load_suite` 按分发顺序读取，评估用 `declare-evaluation --suite` 声明，见[格式规格](../formats.md#suite)与[评估整个 suite](../evaluation.md#评估整个-suite)。示例 suite 由 `bench prepare-suite suite_version=v0.1 suite=examples` 生成（见[一键数据下载](../dataset/hf.md)）。下面是只准备单条 sequence 的步骤。

已有封存的 demo 包和 robot 包时直接使用。尚未生成时，在 bench 环境按对应数据集的预处理说明运行：[ARCTIC](../preprocess/arctic.md)、[OakInk2](../preprocess/oakink2.md)、[HOT3D](../preprocess/hot3d.md)、[TACO](../preprocess/taco.md)。例如，生成配置已纳入的 ARCTIC sequence 和 Sharpa 双手机器人包：

```bash
cd "$BENCH"
bench preprocess-human-demo suite_version=v0.1 dataset=arctic profile=s01-box_use_01 \
  output_root="$OUT/preprocess"
bench prepare-robot suite_version=v0.1 robot=vw_free_sharpa_wave \
  output_root="$OUT/preprocess/robots"
```

两条命令各自打印包目录，下文记为 `DEMO` 和 `ROBOT`。`DEMO` 是 `<output_root>/demos/<dataset>/<profile>/<配方 key 前 12 位>/`，其中包含 `demo.json`、`reference.json/.npz`、`scene.json`、`scene.xml` 和资源；不能传原始 sequence 目录或仅源参考的包。`ROBOT` 是 `<output_root>/<name>-<hands>/<key>/`；v0.1 的机器人包总是含双手，单手任务只让 `task.hand_sides` 中的手参与并计分。当前只提供 `sharpa_wave`。输入身份、完整时间范围和准入要求见[共同预处理](../preprocess/README.md)与[机器人](../robots.md)。

再把二者装配成任务包，固定计分规格，声明评估集合并启动评估服务。任务不含方法或控制频率，同一 task 和 metric spec 供所有方法使用：

```bash
DEMO="$OUT/preprocess/demos/arctic/s01-box_use_01/<key>"
ROBOT="$OUT/preprocess/robots/vw_free_sharpa_wave-left-right/<key>"
BATCH=$(bench create-evaluation-batch --label box-sharpa --root "$OUT/evaluation")

bench prepare-task --demo "$DEMO" --robot "$ROBOT" --output "$BATCH/inputs/tasks/box-sharpa"
bench prepare-metrics task="$BATCH/inputs/tasks/box-sharpa" batch="$BATCH" name=box-sharpa

# METHOD 是客户端在 start binding 中上报的方法身份。
bench declare-evaluation --batch "$BATCH" --method "$METHOD" --case box-sharpa \
  --task inputs/tasks/box-sharpa --spec inputs/metric-specs/box-sharpa \
  --run-prefix box-run --backend mujoco --training-seed 42

# sim 启动独立评估服务；method-sim 按方法页导出并导入。
bench evaluate-server task="$BATCH/inputs/tasks/box-sharpa" spec="$BATCH/inputs/metric-specs/box-sharpa" \
  mode=sim backend=mujoco training_seed=42 socket="$OUT/sockets/eval.sock" \
  batch="$BATCH" name=box-run-sim > "$BATCH/logs/box-run-sim.log" 2>&1
```

`prepare-task` 生成的任务目录内含 demo 与 robot 的副本，可整体交给方法读取；方法通过 [`h2r_io`](../formats.md#加载器-h2r_io) 读取这一个目录。suite 内的 task 引用 suite 共享的 demo 与 robot，读取方式相同，但须连同 suite 目录一起使用，或用 `h2r_io.export_task` 导出为独立包。socket 所在目录须已存在，路径须短于 108 bytes：suite 的 case 名较长，不要把它写进 socket 路径。命令与目录约定见[评估工作流](../evaluation.md)。

## 运行与结果约定

各方法页的命令按顺序执行，使用同一 Bash 会话。方法输出目录须为新目录，已有有效产物可跳过对应构建步骤。长训练使用持久会话，GPU 按实际空闲设备选择。

示例为每条 sequence 创建独立批次，用 `bench declare-evaluation` 默认声明 `method-sim` 和 `sim`，复用同一方法产物。`sim` 默认使用 seeds 0–9，方法内轨迹数量见下表。`--method` 填客户端在 start binding 中上报的方法身份，汇总时与 rollout 逐项核对：

| 方法页 | `--method` |
| --- | --- |
| FlashCHORD | `flashchord` |
| SPIDER | `spider` |
| ConTrack | `ConTrack-H2R` |
| ManipTrans | `maniptrans-mjlab` |
| FlashDexRetarget | `flashdexretarget`（闭环）、`flashdexretarget-replay`（开环回放） |

准备与训练可经 `time-stage` 计时，并在声明时用 `--build-record`（一次构建服务多个 case 时另用 `--shared-build-record`）关联，报告会给出逐 sequence 的耗时，见[评估工作流](../evaluation.md#记录构建与在线计算耗时)；目前 FlashCHORD 与 FlashDexRetarget 页写入了这些命令；FlashDexRetarget 一次训练服务一个数据集的全部 case，使用共享构建记录。同一批次只能声明一次相同 run 或 method／case／group；声明须早于 rollout，失败轨迹仍保留在分母中。训练 seed 与评估 seed 分开。多条 sequence 分别设置输入、方法输出和批次；同一比较组固定目标、机器人、初始化、评估 backend 与物理条件。各页的示例条件不自动构成同一比较组。ManipTrans 与 FlashDexRetarget 消费含机器人之间接触的完整接触观测，其评估服务须加 `contact_sensing.include_robot_robot=true`，见[ManipTrans](maniptrans.md)与[FlashDexRetarget](flashdexretarget.md)。

评估物理步长默认取任务的名义步长（公共默认 300 Hz），可用 `physics_hz` 对所有方法统一覆盖，此时 `prepare-metrics`、`declare-evaluation` 与 `evaluate-server` 使用同一数值。各方法的控制周期由其客户端在 start 中声明，bench 侧不为方法配置控制频率。训练物理和共同计分时钟分别解释，见[评估工作流](../evaluation.md#物理步长与方法控制周期)。

评估从参考第 0 帧、零速度开始，没有 warm-up。各 baseline 保留原生训练配方，其训练重置分布与这一评估初态的差异不作修正，记录在各方法页，读结果时须一并考虑：ConTrack、ManipTrans 与 FlashDexRetarget 的训练重置带参考速度（ManipTrans 还只以约 1/N 的概率从第 0 帧开始），FlashCHORD 的训练重置随机张开手指；SPIDER 的规划与评估使用同一初态。

下表列出方法内 rollout 的导出入口，把同一部署产物在方法自己仿真里的 rollout 写成[方法内 rollout 包](../formats.md#方法内-rollout-包)，由 bench 导入为自报的 `method-sim` 结果，规则与命令见[方法内 rollout](../evaluation.md#方法内-rolloutmethod-sim自报)。导出只回放与记录，不改变训练配方和产物：

| 方法 | 导出入口 | 方法的仿真 | 轨迹条数 | 方法判定 |
| --- | --- | --- | --- | --- |
| FlashCHORD | `flash_chord.h2r.method_rollout` | Newton／MuJoCo-Warp，100 Hz | 10 | 原生参考跟踪成功 `chord_sr`（含腕部阈值） |
| SPIDER（CPU 配方） | `spider.h2r.method_rollout` | MuJoCo 4.0.1（CPU），100 Hz | 1 | 上游 `evaluate_cpu` 的 `success` |
| ConTrack | `contrack_h2r.method_rollout` | MJLab／MJWarp，120 Hz | 10 | 到达参考末尾且没有原生 pose-break |
| FlashDexRetarget（闭环、开环回放） | `flashdex_h2r.method_rollout --deployment policy\|replay` | mjlab／MJWarp，240 Hz | 10 | 原生评估的物体判据（平均误差 3 cm、30°） |

导出入口都在各 fork 的 `main` 分支。方法判定与共同 SR 的口径不同，二者可以不一致；各页列出了已验证的任务与数字。

| 共同产物 | 含义 |
| --- | --- |
| `inputs/tasks/`、`inputs/metric-specs/` | 固定任务与计分规格 |
| `rollouts/<方法>-<条件>/seed-N/physical.npz`、`result.json` | 实际物理轨迹、终止原因和时间覆盖 |
| `reports/score-<条件>/` | 单次运行的逐 seed 计分 |
| `reports/<时间戳>/summary.json`、`results.md` | 按预定集合汇总的指标与表格 |

服务就绪标记为 `Evaluation ready:`。启动或客户端失败时先读对应日志；汇总保留预定集合与失败分母，不从已成功目录反推评估集合。完整执行、训练收敛诊断和方法回放均不代替[共同指标](../evaluation-metrics.md)。
