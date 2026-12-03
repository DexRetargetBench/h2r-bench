# h2r_bench 架构与代码导航

本仓库持有共同输入、任务、评估物理执行和计分；方法算法与 runtime 位于外部 codebase。实际用法从 [README](../../README.md)进入。

## 目录与依赖

```text
src/h2r_bench/
├── cli.py                  # 总命令与参数路由
├── config.py               # 源码／安装包的工具配置与 suite 版本目录定位、版本内容 hash
├── preprocess/             # 共同示范、固定场景、资产与只读查看
├── robots/                 # 机器人包与场景装配
├── evaluation/             # 任务包、独立执行、记录、计分与结果查看
├── suite.py                # prepare-suite：按 suite 版本生成有序的任务列表；freeze-suite-version 写发布记录
├── data/                   # download-data：官方原始源与预处理产物的 manifest 校验下载
└── loader.py               # 过渡：向尚未改用 h2r-io 依赖的方法仓库导出 h2r_io 副本并核对
packages/h2r-io/           # 独立包 h2r-io：demo／robot／task／suite 的唯一读取实现与在线协议的收发（client.py）；只依赖 NumPy，方法以依赖安装
suites/                    # 决定 task 内容的输入，一个版本一个目录，随安装包分发（suites.md）
├── <version>/             # suite/、preprocess/、physics/mujoco.yaml、robot/（配置与 MJCF/URDF/manifest）；有 release.json 即已发布、冻结
└── _meshes/<hand>/        # 各版本共用的 mesh 与来源、许可：只增不改，各版本的 robot manifest 按 sha256 锁定
conf/                      # 随安装包分发的工具设置与评估协议：prepare_robot／prepare_suite 入口、view_human_demo、evaluation/
tests/                     # 按上述模块分组，共享 fixture 在对应层级的 conftest.py
examples/
├── clients/               # 参考控制器与协议客户端；示例 suite 由 prepare-suite suite_version=<v> suite=examples 生成，不随仓库分发
└── clients/hold_pose.py   # 仅标准库的最小协议客户端，接入新方法的起点
release/                   # 对外试用版导出：排除清单、禁用词扫描与 export.py（自身不导出）
```

对外试用版由 `release/export.py` 从已提交文件生成：按 `release/exclude.txt` 排除内部规则、本机配置与开发环境文件、未发表方法页，再按 `release/forbidden.txt` 扫描全部导出文本，有命中即失败，须在仓库源头修正。`--check` 只扫描当前工作树。

共同数据格式（`h2r-demo-v1`、`h2r-robot-v2`、`h2r-task-v1`、`h2r-suite-v1`）由[格式规格](../formats.md)规定，`h2r_io` 负责读取、身份核对与独立任务包导出，各包的身份规则与对应的读取函数放在同一模块。方法以依赖安装 `h2r-io`；过渡期间 `export-loader`／`check-loader` 仍可把加载器复制到尚未迁移的方法仓库（目前只有 ManipTrans）并核对副本。各环节的产物：`preprocess-human-demo` 对五个数据集输出同一种 `h2r-demo-v1` demo 包，`prepare-robot` 输出 `h2r-robot-v2` 包，`prepare-task` 把二者装配为独立的 `h2r-task-v1` 任务包，`prepare-suite` 对 suite 配置中的全部 sequence 并行预处理，再按顺序为各机器人准备包、装配 task 并封存 `h2r-suite-v1` 清单，评估服务、计分和查看工具经 `h2r_io` 读取任务，在线协议为 `h2r-evaluation-v2`。外部方法仓库依赖 `h2r-io` 包（ManipTrans 仍携带副本），入口只读取 task 目录，验证范围见[方法使用](../methods/README.md)。

`reference.json.task.hand_sides` 定义任务参与手并进入场景 recipe；原始双手数据仍保留。任务准备要求 robot 包的手集合与之完全相同，评估从任务所含 demo 读取参与手。

`preprocess` 不依赖机器人或评估模块；`robots.assembly` 消费共同场景与机器人包；`evaluation` 消费固定任务和这些包。具体 simulator 依赖与推进留在 `evaluation/backends/`，任务、指标及方法通信使用普通数据。外部方法通过文件与常驻进程接入，不导入其研发 runtime 定义共同标准。

测试中，通用采样、质量与支撑检查位于 `tests/preprocess/`，数据集读取及流水线检查位于其 `arctic/`、`oakink2/`、`hot3d/`、`taco/`、`dexterhand/` 子目录。根 `tests/conftest.py` 提供跨预处理、机器人和评估复用的合成 ARCTIC 包；`preprocess/conftest.py` 提供通用运动数据，`evaluation/conftest.py` 提供合成执行记录与模拟 backend。测试文件通过 pytest fixture 复用这些输入。

配置分两处，判断标准是改了它重新生成的 demo、robot 或 task 包会不会变。会变的属于 suite 版本目录 `suites/<version>/`：`suite/` 选择序列与机器人，`preprocess/` 管理共同输入与场景物理，`physics/mujoco.yaml` 是场景编译选项，`robot/` 是机器人配置与模型文件（规则见 [suite 版本](../suites.md)）。不变的在 `conf/`：`prepare_robot.yaml`、`prepare_suite.yaml` 两个工具入口（Hydra searchpath 加入所选版本目录，`robot`、`suite` 配置组取自那里），`view_human_demo.yaml` 查看器设置，以及 `conf/evaluation/` 的评估设置（物理步长、初始化准入、终止、记录网格、接触采集）、运行资源、`metrics/` 计分、`video/` 视频、`dr/shared.yaml` 共同扰动、`backends/motrix.yaml` Motrix 运行设置和 `hands/<hand>/` 按手型的手指与关键点划分。任务的名义物理步长默认 300 Hz；方法控制周期由客户端在 start 中声明，不在 bench 配置；计分保持共同 30 Hz 网格。`config.config_directory()` 与 `config.suites_directory()` 同时定位源码目录与 wheel 中的 `_conf/`、`_suites/`；`suite_version_directory(version)` 要求显式版本，缺少或未知时报错并列出可用版本。版本号只用于定位文件，不进入 demo recipe 或 robot 包，因此内容相同的 demo、robot 在不同版本中身份相同。

`preprocess/scene_defaults.yaml` 通过 Hydra 将同一版本的 `physics/mujoco.yaml` 合入 `scene`，保留数据集、物体、序列与显式覆盖的优先级；预处理以 `suites/<version>/preprocess` 为配置根，组合结果带 `suite_version` 字段，供字段校验与来源记录找到同一版本的文件。预处理来源记录包含公共数值配置的路径与 hash，准入检查与任务准备共用封存场景的物理设置和步长（默认 300 Hz、Native CCD／MultiCCD 开启），并使用同一个 bench Python 环境。任务装配原样保留 demo 场景的求解器选项与名义步长，评估只可用 `physics_hz` 覆盖步长；方法内部训练／规划时钟不受此限制；MuJoCo／MJWarp 执行时读取 task MJCF，不重新加载当前默认值。Motrix 的运行时专有设置由 `backends/backend_config.py` 读取。

```mermaid
flowchart LR
    D[共同示范与资产] --> T[固定任务与目标机器人]
    T --> M[外部方法准备、训练与完整控制器]
    T --> E[bench 独立物理环境]
    E -->|真实允许观测| M
    M -->|机器人控制| E
    E --> R[实际 rollout]
    T --> S[共同计分]
    R --> S
```

## 数据与接口

| 产物 | 生产与消费 | 权威说明 |
| --- | --- | --- |
| hand-motion corpus | bench 导出全部可用源手部参数与关键点；外部方法负责镜像、机器人参考与训练 | [手部 corpus](../preprocess/hand-motion.md) |
| demo 包：`demo.json`、`reference.json/.npz`、`scene.json`、`scene.xml`、`meshes/` | bench 生成并封存，方法准备与任务读取；各数据集的文件、键和数组名相同，`reference.npz` 只含参与手；不包含方法 IK | [格式规格](../formats.md#demo)、[预处理](../preprocess/README.md) |
| demo 包内的 `source_reference`、`sampling.npz`、`diagnostics.json` 与质量／支撑／碰撞／准入报告 | 共同预处理生成，保留全部源帧、非参与手、来源映射和已启用检查范围 | [质量与准入](../preprocess/quality.md) |
| robot 包：`robot.json`、`robot.xml`、`compiled.json`、`semantics.json`、`assets/` | bench 按手型和所选的手生成并封存，任务准备与方法读取；方法私有模型不覆盖评估物理 | [格式规格](../formats.md#robot)、[机器人](../robots.md) |
| task 包：`task.json`、`scene.xml`、`compiled.json`，独立打包时含 `demo/`、`robot/` | bench 把一个 demo 与一个 robot 装配并封存；不含方法、控制周期和评估设置，同一 task 供所有方法和评估读取 | [格式规格](../formats.md#task) |
| suite：`suite.json`、`demos/`、`robots/`、`tasks/` | bench 按 `suites/<version>/suite/` 生成并封存；task 引用 suite 内共享的 demo 与 robot，`cases` 的顺序即分发顺序，所有方法读取同一份 | [格式规格](../formats.md#suite) |
| 在线观测与具名控制（`h2r-evaluation-v2`） | bench 发布任务身份、物理步长及允许信息；方法声明控制周期，提交机器人初态与具名关节目标（按 `hello.joint_controls` 为位置、速度或腕部世界系位姿） | [评估协议](../evaluation-protocol.md#本地协议) |
| `physical.jsonl/.npz`、`events.jsonl`、`run.json`、`result.json` | bench 在共同记录网格上保存计分状态，另存提交控制、失败前缀与结束原因；`run.json` 记录物理步长、方法声明的 `control_ticks` 和初始化准入规则 | [执行记录](../evaluation-protocol.md#输出与范围) |
| metric spec、计分明细、`summary.json` | bench 从封存目标与实际记录计分、汇总；规格绑定 task 与物理步长，不绑定方法 | [指标与格式](../evaluation-metrics.md) |
| 方法参考、checkpoint、部署配置 | 外部方法生成并消费，不替换共同目标 | [方法接入](../methods/README.md) |

## 共同预处理

| 模块 | 职责 |
| --- | --- |
| `preprocess/hand_motion/sources.py`、`export.py` | 独立人手轨迹数据集的源盘点、手侧读取、质量分段与紧凑 corpus 导出；`export-hand-motions` 和包内 `__main__.py` 共用导出入口；保留全部非空有效片段，训练最短时长／帧数过滤归外部方法；不读取 included 或执行机器人 IK |
| `preprocess/cli.py`、`config.py` | `dataset=<name> profile=<name>` 或 `batch=true` 的选择与清单校验、逐 profile 独立组合 Hydra 配置、基于数据集默认结构的字段校验、物理参数未知字段拒绝、对象列表一致性与来源追踪；`processing_defaults.yaml` 维护各数据集的共同处理默认值 |
| `pipeline.py` | 所有数据集共用的唯一流水线：经适配器读取源序列，按缓存键（配方 key 加预处理代码、依赖与配置文件 hash）提前查找缓存，build 记录写在包外，编排共同处理、重采样、物体缩放、支撑、绑定、场景、已启用检查与封包；支撑和资产共用缩放后的几何 |
| `placement.py` | 任务坐标：`scene.table.top_height_m` 设置时，在记录配置来源之后把源数组、桌面、支撑与固定物体沿 z 平移到公共桌面高度，平移量写入 recipe 的 `scene_offset_m`；`scene.floor` 的地面平面由 `scene.py` 写入、`environment.py` 导出为实体 `floor` |
| `datasets.py`、各数据集 `__init__.py` | 数据集适配器：`roots`、`read_sequence`、`mesh_paths`、`load_mesh`、`export_visual`、`extra_inputs`、`physical_profile`；数据集之间只在这里不同。OakInk2／HOT3D／TACO／DexterHand 的物理 profile 取自配置中的显式名义值；源只记录单手时，参考只含该手，任务参与手须是其子集 |
| `arctic/{dataset,artigrasp,rgb}.py` | 源记录、由 ArtiGrasp URDF 或完整名义惯性与顶层 `hinge` 配置组成的两部件铰接物理 profile、RGB 获取 |
| `oakink2/{dataset,assets,check}.py` | 源时钟、Y 向上到基准系的变换、源网格与外观资源、源清单检查 |
| `oakink2/rigid_assemblies.py` | 按显式源帧固定部件相对姿态，合并质量／惯量和视觉，保留各部件凸分解，输出现有单刚体格式 |
| `hot3d/{dataset,mano,assets}.py` | 固定观察窗口、纳秒时钟、PCA 系数展开和 GLB 转换 |
| `taco/{dataset,assets}.py` | 完整双手与 tool/target 实例、30 Hz 源帧对应和厘米 OBJ 转换 |
| `dexterhand/{dataset,assets}.py` | 左手单刚体 60 Hz 窗口、与 20 Hz 源的帧对应、−Z 向上到基准系与绕源原点的 MANO 旋转，按 metadata 生成闭合物体网格 |
| `mano.py`、`packages/h2r-io/src/h2r_io/mano.py` | 各数据集 reader 读取后立即经 `mano.py` 换算到共同 MANO 约定，参考重采样后解码一次；唯一的 decoder 与指尖定义在 `h2r_io/mano.py`（可选模块，需要 smplx、torch 和 MANO 模型文件），hand-motion corpus 也使用它 |
| `resample.py` | 共同时间网格、插值与来源映射 |
| `quaternion.py` | 最终规范参考的单位四元数与逐轨迹符号连续性；预处理导出和 evaluation task 读取校验声明，原始审计数组保持不变 |
| `quality.py`、`smoothing.py`、`processing.py` | 源诊断、显式共同处理、最终输出质量和任务准入；处理契约对所有数据集为 `h2r-processing-v1` |
| `binding.py`、`support.py` | 具名实体、完整来源归属、首尾承载链与 fixed 支撑 |
| `physics.py`、`collision.py`、`scene.py` | 名义物理、缩放后的质心与惯量、CoACD 网格（按几何与参数寻址、跨输出目录与进程共享的 `collision_cache`）与 OakInk2 显式 capsule 碰撞体、具名 hinge 被动扭簧、MJCF 和编译核验 |
| `collisions.py` | 可选逐输出帧物体查询与有符号几何距离 |
| `appearance.py` | OBJ／MTL／图片与人工显示材质的规范化、核验和封存 |
| `environment.py` | 在物理构建和诊断之后划分静态环境与交互物体，过滤物体参考列 |
| `export.py` | 把流水线内部按数据集组织的字典写成共同 demo 包：`reference.json/.npz`、`sampling.npz`、`scene.json`、`diagnostics.json` 与配置快照，去除本机路径后交给 `h2r_io` 封存；仅源参考的运行封存为 `source.json` |
| `bundle.py` | bench 侧的 `load_bundle`：demo 包经 `h2r_io` 核验文件闭包、身份与格式契约后读取，也读取仅源参考的包；不导入 simulator。通用 hash／JSON helpers 由调用方直接从 `h2r_io.files` 导入 |
| `task.py` | 参与手声明校验 |
| `visualization/viser.py`、`text.py` | 只读示范、质量与物理来源显示，历史文字在显示层翻译 |
| `visualization/{arctic_rgb,rgb_server}.py`、`rgb_web/` | FFmpeg RGB 视频、受限图像路由与浏览器查看 |

```text
export-hand-motions → hand_motion.export → hand_motion.sources → mano / h2r_io.mano → corpus
preprocess-human-demo → cli / config → pipeline → datasets 适配器（reader / mano / assets）
  → 缓存查找 → 共同处理与 resample → 支撑、绑定、场景与已启用检查
  → MANO 解码与 quaternion 规范化 → environment → export → h2r_io 封存 demo 包
view-human-demo → visualization.viser → bundle.load_bundle → h2r_io
download-arctic-rgb → arctic.rgb → 官方 ZIP 与图像
download-data → data/download → 官方源（raw，固定 revision）／数据仓库（demos、hand-corpus，sha256 manifest 校验）
prepare-arctic-rgb / view-arctic-rgb → visualization → 视频与浏览器
```

数据集间的窗口、坐标和 MANO 来源差异分别见 [ARCTIC](../preprocess/arctic.md)、[OakInk2](../preprocess/oakink2.md)、[HOT3D](../preprocess/hot3d.md)、[TACO](../preprocess/taco.md)、[DexterHand](../preprocess/dexterhand.md)。示范回放与自由动力学检查不等于控制产生的 physical rollout。

## 机器人与任务准备

| 模块／配置 | 职责 |
| --- | --- |
| `robots/model.py`、`conf/prepare_robot.yaml`、`suites/<version>/robot/` | 每个版本中每个机器人一份双手配置（名称等于模型目录名；manifest 给出臂与手型）；`prepare-robot` 读取该版本的 `robot/<name>/`，按其 manifest 的 sha256 核对模型文件并从 `suites/_meshes/` 取用锁定的共用文件，按 `hands` 从双手 MJCF 取出所选的手（`hand_selection: all` 的机器人总是整机），核验关节分组（`base`、`body`、各手 `arm` 与 `fingers`，每个关节恰属一组，每只手的腕链为 base、链上的 body 关节与 arm）及各组的控制方式（`position`，只用于 base 的 `velocity`，以及只用于手的 `arm`、即一个 free joint 的 `pose`），应用物理覆盖（pose 关节所在 body 的质量与惯量由 `physics.pose_servo` 写入，伺服增益由零位反射惯量换算进 `semantics.pose_servos`），生成具名关节／执行器／分组／hands 语义（含 `arm`、`hand`）与编译参数，封存为 `h2r-robot-v2` 包；`h2r_io.joint_roles` 给出每个关节的分组、所属手与控制方式，评估侧的 DR 分组（base／wrist／hand）由它得出；`joint_layout` 给出每个关节在位置与速度布局中的列（pose 关节 7／6 列），`joint_addresses` 把布局映射到模型的 qpos／qvel 地址，评估、记录、计分、自报 rollout 与可视化都经它们取列；具名标量目标按控制方式映射到原生位置或速度伺服。`conf/evaluation/hands/<hand>/fingers.yaml` 按手型给出手指到 body 的划分，`finger_regions` 在 `prepare-robot` 与 `prepare-metrics` 中按编译模型校验（不写入机器人包） |
| `robots/viewer.py` | `view-robot`：在 Viser 中按关节滑条显示机器人包（运动学，不推进物理）；`geom_mesh` 把编译后的 geom 转成网格，评估回放也使用它 |
| `robots/assembly.py` | `assemble_scene`：把 `h2r_io` 读出的 demo 场景与 robot 装配为 `scene.xml` 和 `compiled.json`，应用公共接触覆盖并核验实际参数；不复制资源 |
| `evaluation/task.py` | `prepare_task`：核对 robot 的手包含 demo 的参与手、demo 准入结果，装配并封存 `h2r-task-v1` 任务包，独立打包时复制 demo 与 robot，`embed=False` 时改为相对引用。`load_task`：经 `h2r_io` 核验后给出评估使用的任务视图，物理步长可由评估的 `physics_hz` 覆盖 |
| `conf/evaluation/evaluate.yaml` 的 `physics_hz`、`initialization` | 评估物理步长与初态穿透阈值，对所有方法相同，记入 `run.json` 并属于评估条件；任务和方法都不携带这些设置 |
| `conf/evaluation/evaluate.yaml` 的 `contact_sensing`、`evaluation/contacts.py` | 接触采集默认值与严格布尔校验；只读观测，各方法可按需选择，不属于评估条件；`episode` 将选择传给 backend，在 run／compiled 中记录实际开关与覆盖，并在 hello／start 核对可用性；不改变碰撞物理 |
| `evaluation/initialization.py` | 共同初态穿透准入及具名碰撞诊断 |
| `suite.py`、`conf/prepare_suite.yaml`、`suites/<version>/suite/` | `prepare_suite`：一次只读一个版本，数据集按配置顺序、sequence 按 `included`（或显式列表）顺序、机器人按配置顺序，各 sequence 在最多 `workers` 个 spawn 进程中预处理（结果按配置顺序取回），再按参与手准备 robot 包、以相对引用装配 task；demo 与 robot 包硬链接进 suite，由 `h2r_io` 封存清单；`provenance` 记录配置、版本号与版本目录内容 hash、各 `sequences.yaml` 的 hash 与 bench commit，不进入 `suite_id`。`freeze_suite_version`：核对 suite 来自该版本的当前内容与已提交源码后写出 `release.json`，并给出与其他已发布版本的 task／robot 重叠 |

```text
prepare-robot → robots.model → robot.json / robot.xml / semantics.json / compiled.json / assets
view-robot → robots.viewer → h2r_io 读取机器人包或 task（或经 robots.model 临时准备）→ Viser 关节滑条
prepare-task → evaluation.task.prepare_task → h2r_io 读取 demo 与 robot
  → robots.assembly → scene.xml / compiled.json → h2r_io 封存 task 包
prepare-suite → suite.prepare_suite → 并行：每条 sequence 的 preprocess.pipeline → 按顺序：robots.model → evaluation.task（embed=False）
  → h2r_io 封存 suite.json
freeze-suite-version → suite.freeze_suite_version → h2r_io.load_suite → suites/<version>/release.json
list-suite → h2r_io.load_suite → case_id 与 task 目录
```

## 执行、记录与结果

| 模块 | 职责 |
| --- | --- |
| `evaluation/layout.py` | 太平洋时间戳批次、清单和输出路径 |
| `declaration.py` | `declare-evaluation`：运行前按 `evaluate.yaml` 与 override 解析条件身份（DR、物理步长、初始化准入、seed 外扰、物体偏离终止），向批次清单默认追加 method-sim（方法内 rollout，轨迹条数单独给出）与 sim 两个 entry，可显式选择 sim-dr；`--suite` 按 suite 顺序为每个 case 准备默认 metric spec 并声明 |
| `method_rollout.py`、`packages/h2r-io/src/h2r_io/method_rollout.py` | `import-method-rollout`：把方法交来的方法内 rollout 包（格式与读写在 `h2r_io/method_rollout.py`，随加载器进入各方法仓库）导入为 `mode: method-sim` 的普通 rollout 目录。只做校验、重采样到记录网格、task 模型的正向运动学、初态准入和物体偏离终止，不推进物理 |
| `cli.py`、`conditions.py` | `evaluate-server` 的 Hydra 配置校验、评估设置与 seed／数量解析；声明与 run 共用的评估条件身份（mode、实现、DR hash、物理步长、初始化准入、seed 外扰、物体偏离终止） |
| `execution_config.py` | 声明、执行、计分与 release 共用的纯校验：seed、物理步长、初始化准入、物体偏离终止和记录网格条件；不选择或实例化 backend |
| `protocol.py`、`server.py`、`packages/h2r-io/src/h2r_io/client.py` | 任务加载、启动前机器人视频参考核验、AF_UNIX 连接、握手和超时；消息 framing 与 `start` 请求的构造在 `h2r_io/client.py`，服务端经 `protocol.py` 使用它并做字段校验，方法客户端也可以直接使用 |
| `episode.py` | 每 seed 生命周期、只为参与手记录腕部位姿、方法在 start 中声明的控制周期（须为物理步长的整数倍）、逐 tick 时钟／有限值检查、控制校验、精确终点；在记录网格保存计分状态并执行共同的物体偏离终止（`termination`），控制 tick 组装只含声明 body 的 frame；每个积分区间为活动 seed 记录一行手指接触力，与控制器请求无关，结束时写入 `finger_contact_forces.npz` |
| `randomization.py`、`observations.py` | 生效 DR 项与 seed 外扰的条件身份、启动前外力目标解析、共同随机流（含 seed 外扰的分段抽样）、动作延迟、外力事件与控制器观测历史；延迟插值用闭式 slerp，frame 只替换字段不深拷贝 |
| `backends/unisim.py`、`backends/randomization.py` | MuJoCo／MJWarp 批量物理、扰动施加（DR 外力脉冲与 seed 外扰叠加为同一组物体 wrench）及实际参数回读；为每个 pose 关节声明 UniSim 浮动根位姿伺服，每个物理步写入目标、按需读回施力，DR 抽样的伺服增益由 bench 写入并回读（不进入 UniSim reset 载荷）；分别读取求解时与积分后的状态。每 tick 只读 qpos/qvel/time，body 状态只读所需 body，执行器力与接触仅在发出控制帧时读取（MuJoCo 用独立的 host-bridge 传输计划，MJWarp 用公开 sensor views）；计分用的手指接触力每 tick 在该步首个 snapshot 之前读取 |
| `backends/backend_config.py` | 从 `conf/evaluation/backends/` 读取 Motrix 运行时专有数值配置与 hash |
| `backends/cpu.py`、`unisim_cpu.py` | 实验性 Motrix 的模型转换、状态映射和执行 |
| `contacts.py` | 通用 body 对接触传感器、显式覆盖（含 robot–robot）、容量、坐标与求解时刻；统一解码：主机数据用 NumPy，CUDA 数据在设备上校验全部接触槽并只传回有效记录。`FingerForces` 为计分注入（手指 body，目标 body）接触传感器，按手指汇总压缩法向力；CUDA 数据在设备上归约，只传回每手指一列 |
| `recording.py` | 记录格式与共用网格步长、NPZ／JSONL 结构与一致性及严格回放校验；损坏记录交由计分器保留失败分母 |
| `specification.py`、`metrics.py`、`scoring.py` | 按 task 与物理步长固定表面／网格，在计分网格上计算逐轨迹指标与有效性，包括由腕部位姿和手指关节位置得到的加速度与 jerk；规格绑定 task 的手指区域与目标 body，计分从手指接触力记录计算 CCR、接触力波动、接触覆盖率与抓握力（状态在物理时钟上，帧取计分网格）；规格还绑定各手的关键点 body（`conf/evaluation/hands/<hand>/keypoints.yaml`），计分用 task 模型的正运动学由记录的关节位置得到关键点位置，计算手部关键点 jerk |
| `aggregate.py`、`reporting.py` | 预定集合汇总、分母、报告字段与 Markdown（三组指标 `METRIC_GROUPS` 及敏感性表）；轨迹指标按 seed 汇总，效率指标按 case 从构建记录汇总（共享构建 case 的人类时长取自评估清单或 task 所在 suite）。`summarize_group` 同时供 comparison 复用逐 case 与整体汇总装配。method-sim 每个方法单独成组，并核对它与同一方法 sim／sim-dr 的部署产物 hash 相同；报告另有方法内 rollout 对照表 |
| `resources.py` | `time-stage`：前台运行方法的准备／训练命令，追加 `h2r-build-stage-v1` 记录（墙钟、状态、可见 GPU、产物 hash；服务多个 case 的共享构建以 `--cases` 标出）；汇总时读取声明的记录并以 checkpoint hash 核对，与 `run.json` 的控制器耗时一起生成逐 run／sequence／分组的资源字段；共享构建按人类时长分摊，`efficiency` 由构建耗时与人类时长给出效率指标 `synthesis_time_ratio`（排除构建未成功与从未执行的 case；是否执行由 `aggregate.executed` 按轨迹的 `initial_collision` 判定），供汇总、比较和结果界面的数据集合并共用 |
| `comparison.py` | 跨报告来源固定、轨迹去重及标量重新汇总；可只取所选 group 中的部分 case |
| `release.py` | 结果发布：固定目标表格与评估条件，逐格核对并追加来源报告中的结果（含旧构建来源 task 的过渡内容等价检查），冻结时经 `comparison` 生成发布报告；method-sim 可作为一个条件列（列顺序取 `--modes` 的顺序），其格子须与同方法的 sim／sim-dr 格子是同一部署产物；`training_iterations` 发布可为每格另选效率 checkpoint，记入 `efficiency.jsonl` |
| `visualization/results_server.py`、`results_web/` | 跨报告结果索引与发布视图（目标表格、进度、来源核对）、dataset 合并汇总、矩阵／sequence／方法／结果页面、比较预览；发布可用 `efficiency_metric` 选择以 checkpoint 已完成的训练迭代数展示效率，按序列等权汇总，发布另选了效率 checkpoint（`efficiency.jsonl`）时统计后者；按 run 的 `video.json` 列出可播放 seed，矩阵弹窗、sequence 并排与逐 seed 播放（`js/video.js`） |
| `visualization/viser.py` | 任务与实际状态的只读逐 seed 回放 |
| `visualization/{video,video_cli,video_config}.py` | 视频配置、子进程、采样与编码；run 视频附件在相同配置下追加 seed |
| `visualization/{video_scene,overlays,robot_reference,appearance}.py` | 实际状态、独立参考 FK、共同外观资源与参考叠加 |

```text
evaluate-server → cli → server（task.load_task）/ episode → backend.step
  → 实际状态 → observations ↔ 外部完整控制器（start 中声明控制周期）→ 具名目标
  → run / physical / result / randomization
  → 关闭 backend → 可选视频子进程
time-stage → resources → <方法输出>/build.jsonl（方法构建阶段，外部计时）
declare-evaluation → declaration → evaluation_set.json（运行前；可用 --build-record／--shared-build-record 关联构建记录）
方法仓库的导出入口 → 方法内 rollout 包 → import-method-rollout → method_rollout → rollouts/<name>-method-sim（不推进物理）
prepare-metrics → specification → 封存 metric spec
score-evaluation / summarize-evaluations → recording / scoring / aggregate（resources 读取构建记录）
  → summary.json + results.md
compare-evaluations → comparison → 已有逐轨迹标量汇总
create-release / add-to-release / show-release / freeze-release → release
  → runs/results/<name>/（release.json、selections.jsonl；冻结时 comparison → frozen/）
view-evaluation-results / view-evaluation / render-evaluation-video
  → 已有记录的网页、回放或视频，不推进物理
```

标准与实验 backend、接触时序和验证范围只在[评估协议](../evaluation-protocol.md)维护。

## 外部方法

各方法仓库的 H2R 入口只读取一个 task 目录（经依赖包 `h2r-io` 的 `h2r_io`），在 start 中声明自己的控制周期，并按 hello 的物理步长换算每周期步数。IK、特征、训练、规划和 checkpoint 都在方法侧，bench 不维护其算法。FlashCHORD 在方法侧部署准备阶段用 `select_initial_hand` 筛选和保存首帧手型。两个原生 H2R 入口从 checkpoint 旁读取同一份具名初态，独立客户端通过通用 `start.initial_robot` 提交给 bench，bench 负责首帧可行性检查。各方法的流程、验证范围与 fork 内的模块分工见[方法使用](../methods/README.md)。

## 运行目录与依赖

`runs/` 不入库，按实体分目录：`preprocess/`（demo 包，机器人包在 `preprocess/robots/`）、`suites/`、`methods/`、`evaluation/`、`results/`、`cache/`、`checks/` 与 `visualization/`。不从目录名称推导正式成绩。

依赖由 `pyproject.toml` 和 `uv.lock` 锁定，外部方法环境保持独立；安装与测试命令见 [README](../../README.md#development)。

### 场景角色出口

`preprocess.environment` 在物理构建和诊断之后，将桌面、固定支撑及静态 mesh 统一为 `scene.json` 的 `environment`，将交互物体组织为完整树并过滤物体参考列。`recipe` 与编译物理回读保持完整；`robots.assembly` 按编译库存验证所有动态及静态 body。`evaluation.task` 绑定交互状态和计分目标，`episode` 传递环境描述，`contacts` 负责静态实体的接触归属。预处理与评估 viewer 均读取固定环境几何，不为其创建运动目标。
