# ARCTIC 接入与固定场景

本文说明现有数据、配置约定，以及 Agent 如何加入新 sequence。默认保留完整序列、双手和 30 Hz 时间轴；桌面与物理参数由 Agent 根据实际轨迹和短测试确定，再写入配置供后续复用。这些值是 benchmark 的共同假设，不代表从 ARCTIC 测得的真实物理量。

## 数据与序列配置

轨迹、元数据、MANO 与可选 RGB 的获取、目录结构和路径变量统一见[数据下载说明](../dataset/arctic.md)。预处理环境与命令见[安装与运行](README.md#安装与运行)；真人交互对照见 [RGB 查看](arctic-rgb.md)。

ARCTIC 与其他数据集走同一条预处理流水线，输出同一种 demo 包（[格式](../formats.md#demo)）；专有部分只有源数据读取和物理来源。默认 `input.physics_source=artigrasp`，需要设置 `H2R_ARTIGRASP_ROOT`，其下应有 `<object>/<object>.urdf`，包含两部件的质量、COM、惯量及铰链限位；`<object>` 为 sequence 名称的第一个下划线前部分。这是独立的物理资产来源，不随 ARCTIC 轨迹包提供；URDF 在每次预处理时读取，其 hash 进入包的配方。

先核对完整帧数、双手与物体同步、`bottom/top` 结构、铰链轴和限位。缺失或不兼容的 ArtiGrasp 资产会报错，不自动回退。已明确采用估算物理的序列可选择 `input.physics_source=benchmark_nominal`：在 `physical.bodies.bottom/top` 中逐项提供 `mass_kg`、`com_m`、`inertia_kg_m2`、`provenance: benchmark_nominal` 与英文 `basis`，并在顶层 `hinge` 中给出铰链限位、摩擦、阻尼和 armature（`limits_rad` 没有默认值，必须填写）。此路径不依赖 ArtiGrasp，保留 ARCTIC 的两部件、原点及 `-Z` 铰链约定，拒绝不完整的惯性配置。

profile 名为 `<subject>-<sequence>`，例如 `s01-box_use_01`。序列选择与排除原因见[集合清单](../../suites/v0.0/preprocess/arctic/sequences.yaml)，各序列的参数与依据见 [sequence YAML](../../suites/v0.0/preprocess/arctic/sequences)。

## 配置继承

优先级为 `suites/<version>/physics/mujoco.yaml < scene_defaults.yaml、processing_defaults.yaml < arctic/arctic_defaults.yaml < arctic/sequences/<profile>.yaml < Hydra 显式覆盖`。公共引擎数值默认值先合入 `scene`，各层只写差异；映射逐字段继承，向量整体替换，未知字段拒绝。用 `dataset=arctic profile=<subject>-<sequence>` 选择序列，`subject` 和 `sequence` 由 profile 文件给出。

铰链参数在顶层 `hinge` 配置块中覆盖，例如命令行 `hinge.friction=0.03`：

| 配置 | 含义 |
| --- | --- |
| 省略字段 | 继承父层。`arctic_defaults.yaml` 的铰链 friction／damping／armature 为 `0`，不等于沿用 URDF。 |
| `hinge.limits_rad: null` | 沿用 ArtiGrasp 限位（默认）。参考铰链角超出限位时预处理报错。 |
| `hinge.friction`、`hinge.damping: null` | 沿用 URDF 源值。显式 `0` 就是零。 |
| `hinge.armature` | 必须是数值，默认 `0`；ArtiGrasp URDF 不提供 armature。 |
| `hinge.solimpfriction: null` | 使用锁定 MuJoCo 的默认值，并在编译后回读。 |
| `scene.table.height_m: null` | 高度未补全，预处理拒绝；不会自动估计。 |

质量、COM 和惯量只来自 ArtiGrasp URDF 或显式名义配置，没有按密度重估或缩放质量的选项。`hinge` 的默认值见 [arctic_defaults.yaml](../../suites/v0.0/preprocess/arctic/arctic_defaults.yaml)，公共场景默认值见 [scene_defaults.yaml](../../suites/v0.0/preprocess/scene_defaults.yaml)；质量、平滑、支撑和碰撞检查沿用四个数据集共同的 [processing_defaults.yaml](../../suites/v0.0/preprocess/processing_defaults.yaml)。

## 接入新 sequence

### 1. 查看轨迹，估计桌面

用 [`read_sequence()`](../../src/h2r_bench/preprocess/arctic/dataset.py) 读取完整参考，找出静置、提起、操作、撤手和放回的帧区间。生成候选包后，再用下方 Viser 命令逐帧检查。

1. **高度**：首帧受桌面支撑时，以两部件世界坐标最低顶点的 Z 为初值；首帧悬空时改用可信静置帧，并记录帧号。先将网格从 mm 转为 m，再按部件姿态变换到 world。
2. **位置与大小**：根据静置和放回位置设置 `center_xy_m`、`size_xy_m`。尺寸为完整长宽；有限桌面应提供支撑并留出双手通道，无须覆盖整个运动范围。
3. **全程检查**：检查桌面范围内的穿插、悬空和手部通道。桌外下降不等于穿桌；不要通过降低桌面或删帧隐藏冲突。

### 2. 根据轨迹和短测试选择物理参数

接触参数先沿用公共默认值。Agent 重点检查铰链行为，不能只复制另一条 sequence 的参数。

| `hinge` 字段 | 含义 |
| --- | --- |
| `friction` | 干摩擦力矩，单位 N·m，映射到 MuJoCo `frictionloss`；影响撤手后能否停留，不是表面接触摩擦系数。 |
| `damping` | 粘性阻尼，单位 N·m·s/rad，控制运动衰减；静止时阻尼力矩为零，不能靠大阻尼解释持续保持。 |
| `solimpfriction` | 摩擦约束的数值阻抗。摩擦量级合理却仍蠕动时检查，不是另一个物理摩擦系数。 |

1. **找证据**：查看活动部件撤手后的保持、回落或振荡，记录帧范围、时长和角度变化。同时核对另一只手、桌面、限位和底座运动；距离较大或缺少接触标签不能单独证明无接触。
2. **估量级**：结合物体用途、质量、COM 和姿态，比较沿铰链轴的重力矩与 `friction + damping × abs(角速度)`。从源值或公共默认值选择少量候选，每次只改一类参数。
3. **做短测试**：Agent 用临时脚本测试固定底座释放、小力矩开合和速度衰减，采用候选场景的实际步长和求解设置。覆盖代表性角度，记录漂移、过冲和数值警告；需要保持时，预先写明观察时长与允许漂移，并确认仍可正常开合。固定底座仅用于诊断，不写入共同场景。
4. **记录结论**：保存源值、候选值、选定值、单位和测试结果。轨迹始终受手控制，或疑似有未建模的弹簧／卡扣时，应说明参数无法唯一确定。不得按某个方法的最终成绩反向调共同物理。

测试结果可放在 `runs/checks/arctic/<subject>/<sequence>/`。预处理自带的全帧 FK 检查以及可选的碰撞、自由动力学检查不能代替铰链测试；无人手支撑时掉落也不能单独证明参数错误。

### 3. 写入配置并登记

新建 `suites/<version>/preprocess/arctic/sequences/<subject>-<sequence>.yaml`，`profile` 与文件名相同。将模板中所有 `<...>` 替换为实际值；friction/damping 可填选定数值，或用 `null` 沿用源值。

```yaml
# @package _global_
defaults:
  - /arctic/arctic_defaults@_global_
  - _self_
subject: <subject>
sequence: <sequence>
profile: <subject>-<sequence>
scene:
  table:
    center_xy_m: [<cx>, <cy>]
    size_xy_m: [<sx>, <sy>]
    height_m: <top_z>
hinge:
  friction: <selected_friction>
  damping: <selected_damping>
evidence:
  shared:
    source: agent_review
    reference: runs/checks/arctic/<subject>/<sequence>/summary.md
    scope: full_sequence
    note: Benchmark assumptions based on source motion and diagnostic tests.
  table:
    source_frame: <support_frame>
    note: <support observations and reason for the table extent>
  joints:
    note: <source frame range, observed behavior, selected values and test summary>
```

`evidence` 展示文字使用英文，简述最终依据和局限，详细尝试留在运行目录。将 `- <subject>-<sequence>  # <任务操作>` 加入[集合清单](../../suites/v0.0/preprocess/arctic/sequences.yaml)的 `included`；若原在 `excluded`，先解决排除原因并移动原条目。登记后才能生成候选包，不代表已通过验证。

### 4. 生成、检查、固定

写好初版配置后生成候选包，结合回放和短测试继续修正。替换以下占位符和包路径：

```bash
# 查看有效配置，不读取源数据
uv run --no-sync h2r-bench preprocess-human-demo suite_version=v0.0 \
  dataset=arctic profile=<subject>-<sequence> --cfg job --resolve

# 生成完整序列，使用命令输出的真实包路径
uv run --no-sync h2r-bench preprocess-human-demo suite_version=v0.0 \
  dataset=arctic profile=<subject>-<sequence> start=0 end=null

uv run --no-sync h2r-bench view-human-demo \
  bundle=/absolute/path/to/demo viewer.port=11111
```

- **参考与回放**：核对 `reference.json/.npz` 的完整帧数、时间和双手数据，查看关键阶段的视觉／碰撞网格、桌面和铰链轴。
- **全帧诊断**：检查 `diagnostics.json.validation` 的 `frames_checked`、`max_fk_position_m`、`max_fk_rotation_deg` 与 `passed`，以及 `readiness.json` 的 `ready`、`reasons` 和 `warnings`。桌面穿透（`max_table_penetration_m`、`worst_source_frame`）只在 `collision_check.enabled=true` 时计算，自由动力学只在 `support.rest_checks_enabled=true` 时执行；二者默认关闭并标为未评估。命令成功不代表冲突已解决。
- **实际参数**：检查 `scene.json.compiled` 和 `parameter_sources` 中的惯性、限位、摩擦、阻尼及桌面是否符合配置，短测试是否支持预期行为。

将最终值和依据写回 YAML，确认无需 CLI 临时覆盖即可复现。交付配置路径、完整包路径、`demo_id`、检查摘要及未解决问题。物理配置变更会生成新的包，不直接编辑已封存包。

示范回放和物体短测试不代表机器人控制成功。机器人重定向与训练由外部方法负责，后续流程见[共同评估说明](../evaluation.md)。

## 双手、坐标与物理来源

保留左右手的 MANO 参数、表面和 21 个关节。读取后立即换算到四个数据集共同的 [MANO 约定](../formats.md#mano-约定)：ARCTIC 的轴角姿态不含平均手姿，加上 MANO 平均手姿后成为绝对旋转；源平移是 `smplx transl`，加上未摆姿手的腕关节偏移后成为腕位置；世界系不变。关节顺序为 `MANO 16 + thumb/index/middle/ring/little tips`，指尖顶点为共同的 `744,320,443,554,671`；下游按 `reference.json.mano` 解释，不沿用旧 `arctic_uni` 的重排顺序。物体平移从 mm 转 m，根旋转转为 `wxyz` 四元数，顶部绕局部 `-Z` 转动，整体保持 ARCTIC world。动态数组按同一源帧窗口切片，面索引和静态 shape 不裁剪。

视觉几何来自 ARCTIC。ArtiGrasp 路径的 URDF 只提供物理属性，惯量从 URDF inertial frame 旋转到部件局部轴，并绕 COM 表达；源 effort/velocity 仅保留为来源信息，不作为被动铰链的执行器限制。名义配置直接使用同一部件局部轴下绕 COM 的惯量，并在产物中标注 `benchmark_nominal` 来源。

初始物理默认与 `coacd_detailed_v1` 配方迁自 `physics-retarget-bench` 的 `a6bcefaa01ef4572e2edfca7592aec13d56f27c2`（`uni`／`scene_physics` 路径）。当前以本仓库 YAML 和包内快照为准，运行不导入旧仓库模块。

## 物理语义与检查范围

场景保留 ARCTIC world，以米、弧度、`wxyz` 四元数表示；物体根为自由体，顶部为无驱动铰链。惯量以部件局部坐标表达且绕 COM。桌面为有限静态 box，配置尺寸为完整尺寸，MJCF 中转为半尺寸，无隐式地板，相邻物体部件碰撞被显式排除。

包内名称遵循所有数据集共同的规则：交互物体 `bottom` 含部件 `bottom`（自由根，MJCF body `object_bottom`、自由关节 `object_bottom_free`）和 `top`（body `object_top`），铰链名为 `hinge`（MJCF 关节 `object_hinge`，参考数组 `joint_hinge_rad`）；两个部件都是计分部件。铰链角由两部件的位姿按该铰链解出，FK 容差固定为 1e-6 m／1e-4°。

配置继承和覆盖值保存在 `scene.json.parameter_sources`。源惯性、默认值、派生值和逐序列依据分别保留；MuJoCo 编译结果（`scene.json.compiled`）包含实际惯性、关节、接触、过滤规则及主要求解设置。ARCTIC 使用与其他数据集相同的质量、首尾支撑、FK 和准入处理，生成相同的 `quality`、`support`、`collisions`、`readiness` 报告，见[质量与准入](quality.md)。预处理对源帧、处理后和输出参考逐帧做 FK 检查，结果在 `diagnostics.json`；物体与桌面的穿透、跨物体碰撞和短时自由动力学由 `collision_check.enabled`、`support.rest_checks_enabled` 控制，ARCTIC 默认均关闭，报告标为未评估。几何冲突保留为诊断，不通过改变源轨迹或丢帧修正；诊断超限需要回到 sequence 设定审查。

已使用 MuJoCo 3.11.0（`uv.lock` 锁定版本）核验；MJWarp 尚未验证。回放和自由步进均不等于机器人控制的 physical rollout。MANO 保留现有 smplx 的关节顺序与开放腕网格；旧 manotorch 的解剖关节朝向、闭腕等可选特征未迁入。查看操作见[示范回放](README.md#示范回放)。

## 源数据限制

统一记录已确认存在物理不可复刻片段的 seq，后续确认的案例继续追加到本表。结论限于所列片段、机器人能力与支撑条件；rollout 失败本身不能证明物理不可行。

| 数据集 | Sequence | 片段 | 不可行原因与条件 | 依据 |
| --- | --- | --- | --- | --- |
| ARCTIC | `s07-notebook_use_02` | 约 20 s 附近（30 Hz 下约源帧 600，零基） | 人类借助手臂支撑；仅使用手、缺少手臂支撑时，无法复刻该片段。 | 人工检查源示范 |

时间为人工估计，尚未标注精确帧范围；该结论不推广到其他 notebook 序列。
