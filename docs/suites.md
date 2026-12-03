# Suite 版本

一个 suite 版本就是仓库里的一个目录 `suites/<version>/`。决定 task 内容的输入全部由这个目录给出：选哪些序列、每条序列的设定、场景物理、机器人配置和机器人模型文件。目录之外的东西（工具设置、评估协议、代码、原始数据）都不决定 task 内容。

版本号 `v<主>.<次>` 只是一个批次的标签：各版本长期并存，新版本发布后旧版本不废弃，不同版本可以包含不同的 task。

## 已发布的版本

| 版本 | suite 名 | `suite_id` | 内容 | 发布 |
| --- | --- | --- | --- | --- |
| `v0.0` | `h2r_suite_v0.0` | `271f460e…` | 50 个 task：ARCTIC、OakInk2、HOT3D、TACO、DexterHand 各 10 条 `included` 序列；机器人 `vw_xyz_sharpa_wave`（X–Y–Z 串联虚拟腕的 Sharpa Wave，左手、右手、双手三种包）；DexterHand 片段含 `Ring_00_11640`；手-物摩擦 2.0、物-桌 1.0 | 2026-11-29（太平洋时间），构建提交 `545bf8a`，首个版本。只能在 tag `suite/v0.0` 上重建、读取和评估：其机器人配置早于关节分组，当前代码不读取，其产物的机器人包格式为 `h2r-robot-v1` |

每个版本的发布记录在 `suites/<version>/release.json`：版本号、suite 名、`suite_id`、每个 `case_id` 对应的 `task_id`、各 robot 包的 `robot_id`、版本目录内容的 hash、构建提交和日期。

## 目录内容

```text
suites/
├── _meshes/<hand>/        # 各版本共用的 mesh 与手的来源、许可记录：只增不改
└── <version>/
    ├── release.json       # 发布时生成；有这个文件就表示已冻结
    ├── suite/             # default.yaml：本版本的正式 suite（名称、机器人列表、各数据集的序列）；examples.yaml：示例子集
    ├── preprocess/        # 预处理配置根：config.yaml、scene_defaults.yaml、processing_defaults.yaml、<dataset>/
    ├── physics/mujoco.yaml  # 场景编译选项（步长、求解器、接触参数），由 scene_defaults.yaml 合入
    └── robot/
        ├── <arm>_<hand>.yaml  # 机器人配置：关节分组与控制方式、物理覆盖、每只手的定义
        └── <arm>_<hand>/      # 机器人模型：bimanual.xml、三份 URDF、manifest.yaml
```

判断一项配置该放哪里，只问一个问题：改了它，重新生成的 demo、robot 或 task 包会不会变？会，就属于版本目录。工具设置（输出目录、并行数、查看器端口）和评估协议（指标、DR、扰动、视频、Motrix 运行设置、按手型的手指与关键点划分）在 `conf/`，不随版本变化；评估有自己的 `protocol_id` 和条件字段。

**共用 mesh。** mesh 文件本体只存一份，放在 `suites/_meshes/<hand>/`。每个机器人模型目录的 `manifest.yaml` 在 `shared_files_sha256` 中列出它用到的每个共用文件及其 sha256；版本目录的内容 hash 覆盖这份清单，因此也锁定了 mesh 的内容。`_meshes/` 只增不改：内容变了的 mesh 用新的文件名加入，旧文件保留；原地修改会使引用它的版本在 `prepare-robot` 核对时报错。模型文件以固定深度的相对路径 `../../../_meshes/<hand>/...` 引用 mesh，源文件可以直接在 MuJoCo 中打开。

## 使用一个版本

生成 demo、robot 或 suite 的命令都必须显式指定版本，没有默认版本；缺少或写错时命令报错并列出可用版本：

```bash
h2r-bench prepare-suite suite_version=v0.1                    # 本版本的正式 suite
h2r-bench prepare-suite suite_version=v0.1 suite=examples     # 示例子集
h2r-bench preprocess-human-demo suite_version=v0.1 dataset=taco profile=seq_20230930_121
h2r-bench prepare-robot suite_version=v0.1 robot=vw_free_sharpa_wave
h2r-bench view-robot --suite-version v0.1
```

v0.1 的正式 suite 只含一个机器人 `vw_free_sharpa_wave`。版本含多个机器人而只要其中一个的 task 时（例如为它建[结果发布](evaluation.md#结果发布release)，发布只接受单一机器人的 suite），用 `'suite.robots=[<name>]'` 覆盖机器人列表并另起 `suite.name`；task 与正式 suite 中同一 case 的 `task_id` 相同。

产物是 `runs/suites/<YYMMDD-HHMM>-h2r_suite_<version>/`。`suite.json` 的 `provenance` 记录版本号、版本目录内容 hash 和构建提交。读取 task、评估与计分只消费封存的产物，不需要知道版本。

已发布版本的权威是它的封存产物：版本的身份是 `suite_id`，方法和评估读取的是发布出去的 suite 目录。版本目录是该版本的定义记录，说明它由什么生成，供查看、对比和复制：

```bash
diff -r suites/v0.0 suites/v0.1
```

## 版本之间的关系

demo、robot、task 的身份都由内容决定，版本号不进入任何包。两个版本里 `task_id` 相同的 case 就是同一个 task，成绩可以直接共用；`robot_id` 相同就是同一个机器人。没变的 demo 和 robot 包直接命中 `runs/preprocess` 的缓存。

| 想改什么 | 改版本目录里的哪里 | 重新生成后与原版本的差别 |
| --- | --- | --- |
| 发布另一批序列 | `preprocess/<dataset>/sequences/`、`objects/` 和 `sequences.yaml` | demo 和 task 是新的；robot 包相同 |
| 在原有序列上再加几条 | 同上，保留原有文件 | 原有 task 的 `task_id` 不变，只多出新的 |
| 换某条序列的片段窗口或桌面 | 该序列的 YAML | 该 demo 和它的 task 变化 |
| 场景摩擦等共享物理 | `preprocess/scene_defaults.yaml` 或 `physics/mujoco.yaml` | 全部 demo 和 task 变化；参考轨迹不变；robot 包不变 |
| 机器人物理（摩擦、腕增益） | `robot/<name>.yaml` | robot 包和全部 task 变化；demo 不变 |
| 机器人模型文件（MJCF、URDF） | `robot/<name>/`，同步更新 manifest 的校验和 | robot 包和全部 task 变化；demo 不变 |
| mesh | 新文件加入 `_meshes/`，模型文件和 manifest 改为引用新文件 | 同上 |
| 新增机器人 | `robot/` 下加配置和模型目录，mesh 加入 `_meshes/`，`suite/default.yaml` 加一项 | 只多出新 robot 包和新 task |
| 指标、DR、扰动 | `conf/evaluation/`，不涉及 suite 版本 | 评估的 `protocol_id` 或条件 |
| 临时消融 | 命令行覆盖，或直接改一个开发中的版本目录 | 试验产物，不发布 |

## 新建与发布（维护者）

| 状态 | 标志 | 规则 |
| --- | --- | --- |
| 开发中 | 目录里没有 `release.json` | 可以任意修改，可以反复生成 suite 做试验 |
| 已发布 | 有 `release.json` | 目录内容不再修改；测试核对目录内容 hash |

**新建版本。** 版本号由维护者决定，没有自动推导的编号规则。复制一个已有版本的目录，删掉其中的 `release.json`，把 `suite/default.yaml` 的 `name` 改为 `h2r_suite_<version>`，删去不用的序列和物体文件，再修改。

**发布。**

1. 提交版本目录与代码，在干净的工作区生成正式 suite：`h2r-bench prepare-suite suite_version=<version>`。
2. `h2r-bench freeze-suite-version <version> runs/suites/<...>-h2r_suite_<version>`：核对该 suite 来自版本目录的当前内容、已提交的源码，且名称与 `suite/default.yaml` 一致，然后写出 `release.json`，并打印与每个已发布版本共有、新增的 task 和 robot 包数量。这份重叠报告只作记录，不拦截发布。
3. 提交 `release.json`，打 tag `suite/<version>`，上传 suite 目录，在上表加一行（含重叠报告）。

**代码与已发布版本。** 代码只有一份，不随版本复制。main 上的代码保证能读取和评估所有已发布的产物（`h2r_io` 格式兼容）；但不保证重建出同一个 `suite_id`：修复预处理的 bug、升级 MuJoCo 之后，旧版本的重建结果可以不同，这些改动只在此后发布的版本中生效。精确重建用该版本的 tag，`release.json` 记录了构建提交。配置 schema 的改动要兼容已发布的目录；做不到时，不修改已发布的目录，在上表标注该版本只能在它的 tag 上重建，并把它加入 `tests/test_suite_versions.py` 的 `REBUILD_ON_TAG_ONLY`。v0.0 是例外：它只作记录与对照，当前代码既不重建也不读取它（见上表）。

`tests/test_suite_versions.py` 对每个版本检查：已发布目录的内容 hash 与 `release.json` 一致；每个机器人模型引用的共用文件都存在、在清单中且 sha256 一致；不在 `REBUILD_ON_TAG_ONLY` 中的版本，全部序列配置都能在没有原始数据的情况下完成组合与字段校验，全部机器人配置通过校验。

## 边界

- **手指与关键点划分留在评估侧**（`conf/evaluation/hands/<hand>/`）。评估拿到的是封存的 task，不知道它来自哪个版本，所以按手型名（`semantics.hand`）查找。某个版本如果改了手模型的 body 名称，必须换一个手型名。
- **原始数据的来源 revision** 写在 `src/h2r_bench/data/download.py`，不随版本变化。
- **`preprocess/config.yaml`** 混有工具设置（`output_root`、`collision_cache`）和内容默认值（采样频率、参与的手），整体随版本。
- **方法侧配置**（各方法仓库按机器人名提供的配置）不在本仓库，不受版本管理。
