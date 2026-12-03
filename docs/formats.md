# 共同数据格式：demo、robot、task、suite

本页规定 bench 分发给方法的四种封存包。五个数据集（ARCTIC、OakInk2、HOT3D、TACO、DexterHand）生成的包在文件清单、JSON 键和数组名上完全相同，方法用同一段代码读取，不需要按数据集分支。

**实施状态**：格式与读取它的加载器 `h2r_io` 已实现。方法写给 bench 的[方法内 rollout 包](#方法内-rollout-包)也在本页。预处理（`preprocess-human-demo`）、机器人（`prepare-robot`）、任务（`prepare-task`，生成独立打包的 task）、suite（`prepare-suite`）和评估服务已使用这些格式，评估、计分与查看工具都经 `h2r_io` 读取任务。示例 suite 由 `prepare-suite suite_version=v0.1 suite=examples` 按本页格式生成（一条可再分发 sequence），不随仓库分发。各方法仓库的 H2R 入口已改为读取 task 目录并使用 `h2r-evaluation-v2` 在线协议，验证范围见[方法使用](methods/README.md)。

| 包 | 清单文件 | 格式名 | 内容 |
| --- | --- | --- | --- |
| demo | `demo.json` | `h2r-demo-v1` | 一条 sequence 的人手、物体参考与名义物理场景 |
| robot | `robot.json` | `h2r-robot-v2` | 一种手型中参与任务的那几只手 |
| task | `task.json` | `h2r-task-v1` | 一个 demo、一个 robot 及两者装配后的完整物理模型 |
| suite | `suite.json` | `h2r-suite-v1` | 有序的 task 列表 |

task 不含方法信息、控制频率和评估规则。零初速度、无 warm-up、初始穿透阈值、DR、终止规则和记录频率属于评估配置，见[评估协议](evaluation-protocol.md)。

## 共同约定

- 单位为米、弧度、秒。坐标系为基准世界系，z 轴向上，重力沿 −z。
- 四元数为 `wxyz` 单位四元数，沿时间保持符号连续。
- 包内路径都是相对路径，POSIX 写法。封存文件不含本机绝对路径。
- 文件 hash 为文件字节的 sha256。清单的 `files` 列出包内除清单自身外的全部文件。
- 每个包有一个内容身份（`demo_id`、`robot_id`、`task_id`、`suite_id`），由清单内容计算；读取时重新计算并核对，任何文件被改动都会被拒绝。

## demo

```text
<demo>/
├── demo.json
├── reference.json、reference.npz    # 人手与物体参考
├── scene.json、scene.xml、meshes/    # 名义物理场景
├── quality.*、collisions.*、support.json、readiness.json、diagnostics.json   # 预处理报告
├── source_reference.json、source_reference.npz   # 源时钟上的原始观测，含非参与手的 MANO 参数
├── sampling.npz                                   # 输出帧到源帧的映射
└── resolved_config.yaml
```

`demo.json`：`format`、`demo_id`、`input_key`（预处理配方的 hash，不含预处理代码、依赖版本与配置文件 hash）、`files`。

### reference.json

| 键 | 含义 |
| --- | --- |
| `dataset`、`profile` | sequence 的统一身份。`profile` 是单个路径安全的名字 |
| `task.hand_sides` | 参与任务的手，`["left", "right"]` 的非空子集 |
| `reference_hz`、`duration_s` | 参考采样率（当前 30 Hz）和时长 |
| `coordinates` | `units`、`quaternion`、`up`、`source_to_benchmark`（4×4，源数据系到基准系） |
| `quaternion_convention` | `wxyz-unit-continuous-v1` |
| `mano` | MANO 约定，见下 |
| `object_geometry` | `part_order`（部件名，决定 `part_*` 数组的列顺序）、`object_scales` |
| `sampling`、`processing` | 重采样方式与共同处理声明 |
| `source` | 数据集专有的来源信息；方法不需要读取 |

### reference.npz

`T` 为帧数，`P` 为部件数，`<side>` 只取 `task.hand_sides` 中的手。非参与手的数组不出现在本文件中。

| 数组 | 形状 | 含义 |
| --- | --- | --- |
| `time_s` | `(T,)` | 从 0 开始的均匀时间网格，`time_s[i] = i / reference_hz` |
| `source_time_s` | `(T,)` | 对应的源数据时间 |
| `part_pos_m`、`part_quat_wxyz` | `(T,P,3)`、`(T,P,4)` | 各部件的世界位姿 |
| `joint_<name>_rad` | `(T,)` | 每个物体关节一列 |
| `<side>_joints_m` | `(T,21,3)` | 16 个 MANO 关节（模型原生顺序），随后是拇指、食指、中指、无名指、小指指尖 |
| `<side>_vertices_m`、`<side>_faces` | `(T,778,3)`、`(F,3)` | 手部网格 |
| `<side>_mano_quat` | `(T,16,4)` | 第 0 个是腕部在世界系中的旋转，其余 15 个是各关节相对父关节的旋转 |
| `<side>_mano_trans` | `(T,3)` | 腕关节的世界位置，等于 `<side>_joints_m[:, 0]` |
| `<side>_mano_shape` | `(10,)` | 形状参数，不随时间变化 |

### MANO 约定

所有数据集统一为同一约定，`reference.json.mano` 记录：

- `convention`：`h2r-mano-v1`。
- 参数在基准世界系；关节旋转是绝对旋转，不叠加平均手姿（平直平均手姿、无 PCA）。
- 解码方式：以 `mano_quat`、`mano_shape` 和零平移运行 MANO，把输出整体平移，使腕关节落在 `mano_trans`。
- `tip_vertex_ids`：`[744, 320, 443, 554, 671]`，两只手相同，决定 `joints_m` 的后五个点。
- `left_shapedirs_x_mirrored`：左手形状基的 x 分量是否做镜像修正。这一差异来自数据集各自的拟合方式，无法折算进参数，重新解码时必须按此字段处理。
- `assets`：所用 MANO 模型文件的名称和 hash。

`joints_m` 与 `vertices_m` 是按上述方式解码的结果，方法可以直接使用而不重新解码。

### scene.json

| 键 | 含义 |
| --- | --- |
| `interaction_objects` | 被操作的物体。每个物体有 `root`（`part`、`body`、`joint`、`motion`）、`parts`（部件名 → MJCF body 名）、`joints` |
| `scoring_parts` | 计分的部件，`part_order` 的子集 |
| `parts`、`resources` | 每个部件的质量、质心、惯量，以及视觉与碰撞网格文件 |
| `environment` | 静态环境。必有 `table`；额外的盒状支撑和固定 mesh 各占一项；从 suite v0.1 起另有 z=0 的地面 `floor`（`shape: plane`） |
| `settings` | 物理模型设置：`gravity_m_s2`、`contact`（物体、桌面与支撑的摩擦，以及全部碰撞几何体共用的接触参数）、求解器选项、名义步长 `timestep_s` |
| `compiled`、`parameter_sources`、`recipe`、`inputs` | 编译后的参数、各参数的配置来源、预处理配方、源文件（相对数据集根目录的路径与 hash）。场景平移到公共桌面高度时，`recipe.scene_offset_m` 是从数据集坐标到任务坐标的 z 平移（m），参考与源数据的对应关系据此可追溯 |

每个关节的记录必有以下键：

| 键 | 含义 |
| --- | --- |
| `type`、`parent`、`child` | 关节类型（当前只有 `hinge`）和它连接的两个部件 |
| `axis`、`origin_m` | 关节轴与轴上一点，在子部件坐标系中（与 MJCF 关节的 `axis`、`pos` 相同） |
| `rest_pos_m`、`rest_quat_wxyz` | 关节角为 0 时子部件相对父部件的位姿 |
| `limits_rad` | 关节限位 |
| `damping`、`friction`、`armature` | 被动动力学参数 |
| `mjcf_name`、`reference_key` | MJCF 中的关节名，以及它在 `reference.npz` 中的数组名 |

可选键：`stiffness` 与 `springref_rad`（被动扭簧）、`solimpfriction`、`actuated`，以及来源说明（`provenance`、`basis`、`source_*`）。方法读取可选键时须容许其缺失。

`resources.<part>` 含 `visual`（视觉网格）和 `collision`（凸分解网格列表）；以显式基本体碰撞的部件另有 `collision_primitive`（当前只有 capsule），此时 `collision` 为空。

MJCF 命名规则对所有数据集相同：部件的 body 为 `object_<part>`，自由根的关节为 `object_<root>_free`，物体关节为 `object_<joint>`，参考数组为 `joint_<joint>_rad`。

`scene.xml` 是只含物体和环境的可运行场景，带全部求解器选项和名义步长（默认 1/300 s）。

## robot

```text
<robot>/
├── robot.json
├── robot.xml          # 包内各手的 MJCF（整机包含整个机器人），是机器人物理的权威定义
├── compiled.json      # robot.xml 编译后的参数，按名称列出
├── semantics.json     # 臂与手型、关节名、单位、关节分组（base、body）与每只手的腕部坐标系、arm、fingers；pose 伺服
├── resolved_robot.yaml   # 生成该包所用的机器人配置
└── assets/            # 所选手的 mesh 与 URDF
```

`robot.json`：`format`、`robot_id`、`name`（机器人名，如 `vw_free_sharpa_wave`；臂与手型见 `semantics.json` 的 `arm`、`hand`）、`hands`（包内含有的手）、`mjcf`、`urdf`、`hand_urdfs`（臂手一体的机器人为空）、`files`。

`semantics.json` 与机器人配置同构（规则见[关节分组与控制方式](robots.md#关节分组与控制方式)）：`joint_groups` 只含机器人有的组，`base` 为 `{kind, joints, control}`（如移动底盘，`kind: planar`；位置控制的 base 可另有 `max_velocity` 与 `max_acceleration`），`body` 为 `{joints, control}`（不专属某一只手的关节，如躯干）；`hands.<side>` 含 `wrist_body`、`wrist_frame_in_body`、`arm` 与 `fingers`，后两者都是 `{joints, control}`。每个关节恰好属于一组。`control` 为 `position`（位置目标）、`velocity`（速度目标，目前只用于 base）或 `pose`（世界系位姿目标，只用于某只手的 `arm`，该组是一个 free joint）。`h2r_io.joint_roles(semantics)` 按 `joint_names` 的顺序给出每个关节的 `group`（`base`、`body`、`arm`、`fingers`）、`side`（`arm`、`fingers` 为所属手，其余为 `null`）与 `control`。

`joint_units` 与 `joint_names` 一一对应：slide 为 `m`，hinge 为 `rad`，pose 关节（free joint）为 `pose_wxyz`。`h2r_io.joint_layout(semantics)` 按 `joint_names` 的顺序返回 `{joint: (q 列, v 列)}`：标量关节各占一列；pose 关节在位置布局占 7 列（x, y, z, qw, qx, qy, qz，即 MuJoCo 的 `qpos`）、在速度布局占 6 列（body 原点的世界系线速度、body 坐标系角速度，即 `qvel`）。`robot_q`、目标与记录用位置布局，`robot_dq` 与执行器力用速度布局（[评估协议](evaluation-protocol.md#状态与目标的布局)）。`actuator_names`、`actuator_joint_names` 只含有执行器的关节，pose 关节没有执行器。有 pose 关节的机器人另有 `pose_servos`：`{<joint>: {body, kp_translation, kd_translation, kp_rotation, kd_rotation}}`，是驱动它的位姿伺服的 body 与增益（N/m、N·s/m、N·m/rad、N·m·s/rad）；`compiled.json` 中该关节的条目记录类型、body、伺服、六个自由度在零位的反射惯量 `dof_M0`、各轴阻尼比与六个自由度的 damping／frictionloss／armature（均为 0）。读取这些机器人需要 `h2r_io` 3 及以上。

| 文件 | 内容 | 用途 |
| --- | --- | --- |
| `robot.xml`（`mjcf`） | 运动学树、各 body 的质量与惯量、关节限位、阻尼、armature、摩擦、位置执行器的增益与力矩上限、碰撞几何体与碰撞排除 | 机器人动力学以它为准；已应用机器人配置中的物理覆盖 |
| `compiled.json` | `joints`、`bodies`、`geoms`、`meshes`、`excluded_body_pairs`，以及关节与执行器顺序 | 不加载仿真器就能按名称读取上述参数；装配进 task 后用它核对参数没有变化 |
| `urdf`、`hand_urdfs` | 整包对应的 URDF，以及每只手各自的 URDF | 供 IK 等运动学计算。它们是源资产，不含执行器增益，也不反映机器人配置中的物理覆盖，不能作为动力学依据 |

按 task 选手的机器人，左手、右手、双手三种包都从同一个双手模型取出；整机打包的机器人只有一种包。方法应按 `name` 和 `hands` 判断机器人，不比较变体名称。

评估使用的是 task 的 `scene.xml`，即 `robot.xml` 与 demo 场景装配后的模型；机器人参数与 `robot.xml` 相同（含碰撞几何体自己的摩擦），只有与物体接触的几何体改用场景统一的 condim、solref、solimp、margin 与 gap。

## task

```text
<task>/
├── task.json
├── scene.xml          # demo 场景与 robot 装配后的完整模型
└── compiled.json      # 装配后的编译参数
```

`task.json`：

| 键 | 含义 |
| --- | --- |
| `format`、`task_id` | 格式名与身份 |
| `demo.path`、`demo.demo_id` | demo 包相对 task 目录的路径及其身份 |
| `robot.path`、`robot.robot_id` | robot 包相对 task 目录的路径及其身份 |
| `scene_sha256`、`compiled_sha256` | 两个文件的 hash |

规则：

- robot 的手集合必须包含 demo 的 `task.hand_sides`；多出的手（整机包）不参与计分。
- `scene.xml` 引用的每个资源都必须是所引用 demo 或 robot 的封存文件，路径以 `demo.path` 或 `robot.path` 开头。
- 物体起始状态就是参考的第 0 帧，不另存。
- 任务的数据集、sequence、参与手、时长、名义步长都从 demo 读取，`task.json` 不重复保存。

### 两种摆放

同一种格式支持两种摆放，读取代码相同：

| 摆放 | `demo.path`、`robot.path` | 用途 |
| --- | --- | --- |
| suite 内共享 | 指向 suite 的 `demos/`、`robots/`，例如 `../../../../demos/hot3d/<profile>` | 正式任务集合，多个 task 共用一份机器人包 |
| 独立打包 | `demo`、`robot`，即 task 目录内的子目录 | 单独交付一个任务，或方法把输入封存进自己的产物 |

`task_id` 不随摆放变化。它由 `demo_id`、`robot_id`、`compiled_sha256` 和 `scene_sha256` 决定，其中 `scene_sha256` 按独立打包时的路径写法计算，所以两种摆放得到同一个值。

suite 内的 task 不能直接复制目录，用 `h2r_io.export_task` 导出为独立包。

## suite

```text
<suite>/
├── suite.json
├── demos/<dataset>/<profile>/
├── robots/<robot>-<hands>/
└── tasks/<dataset>/<profile>/<robot>/
```

`suite.json`：`format`、`suite_id`、`name`、`cases`、`provenance`。

每个 case 含 `case_id`（`<dataset>/<profile>/<robot>`）、`dataset`、`profile`、`robot`、`hand_sides`、`task_id` 和 `task`（task 目录相对 suite 的路径）。`cases` 的顺序就是分发顺序：数据集按 suite 配置的顺序，sequence 按各数据集 `included` 的顺序，机器人按配置顺序。

`suite_id` 由 `name` 和按顺序排列的 `(case_id, task_id)` 决定。`provenance` 记录生成方式（配置、suite 版本号 `suite_version` 与版本目录内容 hash `suite_version_sha256`、各 `sequences.yaml` 的 hash、bench commit 与 `bench_dirty`、生成时间 `created_at`），不影响身份。

suite 目录自成闭包，是分发单位。正式比较应分发同一份 suite 目录，各方以 `suite_id` 核对。

`prepare-suite` 按 `suites/<version>/suite/<name>.yaml` 生成 suite，`suite_version` 必须显式给出，预处理与机器人也都取自同一版本（见 [suite 版本](suites.md)）：各 sequence 在最多 `workers`（默认 40）个进程中并行预处理，随后按配置顺序为每个 demo 的参与手准备 robot 包、装配 task，最后封存 `suite.json`。完成先后不影响任何包或 `suite_id`；`workers=1` 在当前进程内依次处理。任何一条 sequence 预处理或准入失败，整个 suite 生成失败。

```bash
h2r-bench prepare-suite suite_version=v0.1                  # suites/v0.1/suite/default.yaml：五个数据集的全部 included，名称 h2r_suite_v0.1
h2r-bench prepare-suite suite_version=v0.1 suite=examples   # 生成示例 suite（runs/suites/ 下）
h2r-bench list-suite /path/to/suite                          # 按分发顺序逐行打印 case_id 与 task 目录
```

输出目录为 `<output_root>/<YYMMDD-HHMM>-<name>/`，默认 `runs/suites/`，例如 `runs/suites/261129-1945-h2r_suite_v0.0/`。时间是首次生成该 suite 的太平洋时间（`America/Los_Angeles`），按名称排序即按生成先后排列；完整时间记在 `suite.json` 的 `provenance.created_at`。目录名只用于查找，suite 的身份以 `suite_id` 为准。demo 与 robot 包在 `work_root`（默认 `runs/preprocess/`）下生成并缓存，suite 内的副本由它硬链接而来，跨文件系统时改为复制。`overrides` 是作用于每条 sequence 预处理的 Hydra 覆盖，列表元素需加引号，例如 `"overrides=['input.arctic_root=/path/to/arctic']"`。CoACD 碰撞分解另存于共享缓存（预处理配置 `collision_cache`），不随 `work_root` 改变，见[预处理](preprocess/README.md)。同样的任务按同样的顺序再次生成，得到同一个 `suite_id`，并沿用首次生成的目录，不新建目录。

## 方法内 rollout 包

方法把自己仿真里的一次 rollout 交给 bench 时使用的文件包（格式名 `h2r-method-rollout-v1`）。它不属于上面四种分发包：由方法写出，bench 导入后作为 `method-sim` 结果计分，规则见[方法内 rollout](evaluation.md#方法内-rolloutmethod-sim自报)。读写函数在 `h2r_io.method_rollout`，方法与 bench 用同一份实现。

```text
method-rollout/
  method_rollout.json          身份、仿真说明、运行条件、各轨迹的方法判定与文件 hash
  episode-0/states.npz         每个物理步的状态
  episode-1/states.npz
```

`method_rollout.json`：

| 字段 | 内容 |
| --- | --- |
| `format` | `h2r-method-rollout-v1` |
| `task_id` | 所属 task |
| `binding` | `demo_id`、`robot_id`、`method`、`controller`，与该方法在在线评估的 start 中上报的相同；`controller` 含部署产物的 hash |
| `training_seed` | 训练 seed，没有训练的方法为 `null` |
| `simulator` | `name`、`version`、`physics_dt_s`、`control_dt_s`、`device`、`deterministic` |
| `conditions` | rollout 实际采用的条件，五项都要写明：`initial_state`、`initial_velocity`、`assistance`、`disturbance`、`action` |
| `criteria` | 方法自己的成功标准，一段文字 |
| `joint_names`、`object_roots`、`object_joints` | 状态数组各列的名称，与 `state_names(task)` 相同 |
| `episodes` | 每条轨迹的 `states`（相对路径）、`sha256` 与 `verdict` |

`verdict` 是方法对该条轨迹的判定：`success`（真、假或 `null`）、`reason`、`ended_at_s`（方法在任务结束前自行结束时的时刻，否则 `null`）、`metrics`（方法自己的指标，名称到数值）。

`states.npz` 只保存广义坐标，部件与腕部位姿由 bench 用 task 模型的正向运动学得到：

| 数组 | 形状 | 内容 |
| --- | --- | --- |
| `time_s` | (N,) | 步数乘以物理步长，从 0 开始严格递增；首个状态是初态 |
| `robot_q` | (N, Q) | 机器人关节位置，按 `task.robot.semantics["joint_names"]` 的位置布局（`h2r_io.joint_layout`；只有标量关节时 Q 为关节数，pose 关节占 7 列，其四元数须为单位长度） |
| `object_root_poses` | (N, R, 7) | 各物体自由根 body 的世界位姿，位置加 `wxyz` 四元数，顺序为 `task.object_binding["roots"]` |
| `object_q` | (N, K) | 物体关节位置，顺序为 `task.object_binding["joints"]` |

```python
from h2r_io.method_rollout import state_names, write_method_rollout

write_method_rollout(output, task, method="my-method", controller=controller, training_seed=42,
                     simulator={"name": "mujoco", "version": "3.11.0", "physics_dt_s": 0.01, "control_dt_s": 0.05,
                                "device": "cpu", "deterministic": True},
                     conditions={"initial_state": "evaluation", "initial_velocity": "zero", "assistance": "none",
                                 "disturbance": "none", "action": "deterministic"},
                     criteria="object within 3 cm and 30 deg on average",
                     episodes=[{"states": states, "verdict": {"success": True, "reason": None, "ended_at_s": None,
                                                              "metrics": {"object_error_m": 0.012}}}])
```

写入时检查形状、数值有限、时间递增和四元数单位长度。`conditions` 由方法按实际运行情况填写；bench 只接受上例中的五个取值，带辅助力或非确定性动作的包在导入时被拒绝。

## 加载器 h2r_io

`h2r_io` 是读取上述格式的唯一实现，bench 的任务准备与评估也通过它读取；`h2r_io.client` 提供评估协议的收发与 start 请求的组装，供方法客户端使用。它只依赖 NumPy 和标准库，支持 Python 3.10 及以上、NumPy 1.23 到 2.x。

```python
import h2r_io

suite = h2r_io.load_suite("/path/to/suite")
for case in suite.cases:                 # 分发顺序
    task = case.load()                   # 校验 task、demo、robot 的全部文件
    task.dataset, task.profile, task.hand_sides, task.duration_s
    task.timestep_s                      # 名义步长；评估可以覆盖
    task.scene_xml                       # 装配后的 MJCF
    task.object_binding                  # 物体根、部件、关节的 MJCF 名称
    task.initial_object_state            # 第 0 帧的根位姿与关节角

    demo = task.demo
    demo.time_s
    demo.hands["right"].joints_m         # 只含参与手
    demo.part_pose("bottom")             # 位置 (T,3)，旋转 (T,4)
    for obj in demo.objects.values():    # 根、部件、关节及其参考角度
        ...
    demo.environment, demo.settings, demo.scoring_parts

    robot = task.robot
    robot.name, robot.hands, robot.semantics
    h2r_io.joint_roles(robot.semantics)  # 每个关节的分组、所属手与控制方式
    h2r_io.joint_layout(robot.semantics) # 每个关节在 robot_q／robot_dq 中的列（pose 关节 7／6 列）
    robot.mjcf, robot.compiled           # MJCF 及其编译后的动力学参数
    robot.urdf, robot.hand_urdfs         # 仅运动学
```

单个任务用 `h2r_io.load_task(path)`；`h2r_io.export_task(task, destination)` 导出独立包。原始 JSON 与数组保留在 `demo.reference`、`demo.scene`、`demo.arrays`。

清单不是 JSON 对象、格式或身份不符、字段缺失或类型错误，以及包内文件被改动时，加载函数抛 `ValueError`；清单文件本身不存在或不可读时抛 `OSError`。方法侧捕获这两类即可报告无效输入。

### 在方法仓库中使用

加载器是本仓库 `packages/h2r-io/` 下的独立包 `h2r-io`，只依赖 NumPy（Python ≥ 3.10），不带 bench 的其他依赖。方法把它加入自己的依赖并固定 tag：

```bash
uv add "h2r-io @ git+ssh://git@github.com/DexRetargetBench/h2r-bench.git@h2r-io-v3#subdirectory=packages/h2r-io"
# 或在 requirements／锁文件中写同一行，用 pip 安装
```

tag 为 `h2r-io-v<版本>`，版本即 `h2r_io.__version__`。过渡期间，尚未改用依赖的方法仓库仍可复制加载器：`h2r-bench export-loader /path/to/method/third_party` 写入 `third_party/h2r_io/` 及记录来源 commit 与文件 hash 的 `SOURCE.json`，`h2r-bench check-loader` 在副本与当前 bench 不一致时返回非零。
