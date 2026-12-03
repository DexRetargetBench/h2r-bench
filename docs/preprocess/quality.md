# 参考质量与物理准入

本页共同机制用于 ARCTIC、OakInk2、HOT3D、TACO 和 DexterHand，五个数据集走同一条流水线；公共值由 `processing_defaults.yaml` 管理，各数据集配置覆盖实际差异。处理契约统一为 `h2r-processing-v1`（`reference.json.processing.version`、`readiness.json.format`）。共同处理保持原窗口、1× 速度和计分分母；不包含方法专用的 IK、接触修正或控制器。

## 数据集与契约范围

| 数据集 | 默认差异 |
| --- | --- |
| ARCTIC | 默认不平滑；铰链角由两部件位姿解出，FK 容差固定为 1e-6 m／1e-4°；物理来源见 [ARCTIC](arctic.md) |
| OakInk2 | 默认对源参数平滑；铰接 profile 的独立部件平滑仍受准入限制 |
| HOT3D | 默认不平滑、不追加静止 padding；纳秒源时钟与固定观察窗口见 [HOT3D](hot3d.md) |
| TACO | 默认不平滑，开启碰撞诊断；完整双手／双物体源序列见 [TACO](taco.md) |

以下阈值取公共默认值；各数据集和序列的实际值以自己的配置和封存报告为准。碰撞检查默认只在 TACO 开启，无人手静置检查默认关闭，个别序列在自己的配置中覆盖这两个开关；`ready=true` 只覆盖已启用检查，不表示控制成功。

## 处理顺序与产物

```text
完整源对象、双手 MANO 参数和源窗口
  → 物体源质量诊断与原生时间 Gaussian／SO(3) 平滑
  → 完整场景重采样（默认 30 Hz）
  → 最终首尾支撑检测、承载链保留与 fixed 原网格绑定
  → 共同碰撞资产与场景编译、最终 FK 检查、MANO 解码
  → 物体最终输出两层可靠性；按配置选择碰撞与无手静置检查（默认关闭）
  → 静态环境与交互物体划分、诊断封存与 readiness；任务准备检查准入
```

下列文件都在 demo 包内，包的其余文件见[共同数据格式](../formats.md#demo)：

| 文件 | 内容 |
| --- | --- |
| `reference.json/.npz` | 固定时钟的共同参考：参与手与交互部件；fixed 背景物体进入 `scene.json.environment`，不占参考列 |
| `sampling.npz` | 输出帧到源帧的映射（`source_frame_left`、`source_frame_right`、`source_weight`）、窗口内的源帧 ID（`source_frame`）；HOT3D 另有 `source_timestamp_ns` |
| `source_reference.json/.npz` | 所选窗口全部源帧、源对象及双手 MANO 参数（含非参与手），未经筛选或平滑 |
| `quality.json/.npz` | 最终位姿／速度两层标签、残差、有效性、原因、预测依赖及源诊断 |
| `support.json` | 输出首尾候选、保留物体、唯一冻结决定和冻结场景中的两端覆盖核验 |
| `collisions.json/.npz` | 物体组／body／geom 映射、逐帧逐对最大局部穿透、超限、查询有效性和最坏案例 |
| `diagnostics.json` | 输出参考与原始源帧的全帧 FK／场景诊断（`validation`、`raw_validation`），以及源、处理后、输出三个阶段的铰链 FK 残差（`source_fk`、`processed_fk`、`output_fk`） |
| `readiness.json` | 任务准入结果、阻止原因、警告与准入配置 |

所有附属文件都有 hash，配置、阈值、资产、参考和实现变化均生成新包身份。当前流水线不执行插入诊断，也不判断能够插入；配置拒绝 `feasibility` 字段。物体碰撞资产的 CoACD 覆盖使用顶层 `collision_overrides`，物理碰撞诊断使用 `collision_check`。

## 最终输出的两层标签

质量检查仅包含 `object:<source_id>` 物体实体。手腕、手指关节与手形不参与源运动诊断、最终位姿／速度标签、平滑变化报警或准入。双手参数和网格继续处理、保存与显示；读入和解码所需的有限值、维度及固定 shape 等格式约束仍保留。每层独立返回布尔值，true 为 reliable，false 为 unreliable。报告通过 `scope` 明确物体范围。

| NPZ 数组 | 形状与含义 |
| --- | --- |
| `pose_reliable / velocity_reliable` | `[N,E]`，全部输出帧、全部导出物体，包含首尾 |
| `frame_pose_reliable / frame_velocity_reliable` | `[N]`，分别对 JSON 中 `summary_entity_ids` 取逻辑与 |
| `pose_valid / pose_metrics_valid / pose_reason` | `[N,E]`，自身结构合法、残差可计算及原因位掩码 |
| `position_residual_m / orientation_residual_rad` | `[N,E]`，位置／旋转预测残差 |
| `linear_velocity_m_s / angular_velocity_rad_s` | `[N-1,E,3]`，区间 `j → j+1` 的向量有限差分 |
| `interval_velocity_valid / interval_velocity_metrics_valid` | `[N-1,E]`，区间速度和完整速度残差可计算性 |
| `interval_velocity_reliable / interval_velocity_reason` | `[N-1,E]`，区间原始二分类和原因 |
| `linear_velocity_residual_m_s / angular_velocity_residual_rad_s` | `[N-1,E]`，区间速度向量预测残差 |
| `pose_prediction_mode / pose_dependency_indices` | `[N] / [N,3]`，居中或单侧预测及依赖的输出帧 |
| `interval_velocity_prediction_mode / interval_velocity_dependency_indices` | `[N-1] / [N-1,4]`，速度预测方式及依赖的输出帧 |
| `position_applicable / linear_velocity_applicable` | 对应帧／区间形状；物体的平移量均适用 |

`output_time_s` 是相对输出帧时钟，`interval_time_s` 是相邻输出帧时间的中点。物体角速度在 benchmark 世界坐标表达。区间速度不能解释为某一帧的精确瞬时速度。

位姿预测使用相邻两帧在实际时间的线性／最短弧 SO(3) 插值。区间速度用相邻两个区间在**区间中点时间**作向量线性预测，不能只比较速度模长。首尾使用不含目标样本的单侧外推。位姿至少需要 3 帧、速度至少需要 4 帧；不足或依赖非法时返回 false、明确原因和 NaN，不删除帧、不填零。

速度帧视图的首／末帧分别取首／末区间标签，内部帧 `i` 取区间 `i-1` 和 `i` 的逻辑与。位姿残差超限不自动使速度层失效，速度层也不回写位姿层；只有实际数值依赖的非法数据会使对应计算不可用。

公共默认阈值位于 [processing_defaults.yaml](../../suites/v0.0/preprocess/processing_defaults.yaml)，数据集和序列可以显式覆盖：

```yaml
quality:
  output:
    pose: {max_position_residual_m: 0.01, max_orientation_residual_rad: 0.08726646259971647}
    velocity: {max_linear_residual_m_s: 0.2, max_angular_residual_rad_s: 1.7453292519943295}
    overrides: {}
```

严格超过才触发，等于阈值通过。四个值分别独立配置，旋转单位为 rad 和 rad/s。实体覆盖示例：`quality.output.overrides: {"object:C14001": {pose: {max_position_residual_m: 0.005}}}`；未知物体或手部实体覆盖会报错。JSON 保存实际生效阈值和来源。这些默认值尚未完成整个 OakInk2 集合的统计标定。

合法性默认绝对容差为四元数范数 `1e-5`、旋转矩阵 `1e-4`、齐次矩阵末行 `1e-6`、固定 MANO shape `1e-6`，均使用 `rtol=0`。无法建立同步参考的源结构仍在读入时明确报错，不静默修复。

## 源诊断与共同平滑

源检测参数在 `quality.source_audit`，仅对物体记录原生网格的步长、绝对速度、加速度、局部稳健残差和审阅证据。`source_state/source_reason`、`automatic_state/automatic_reason` 保留旧诊断含义；定义位于 JSON 的 `source_audit`。审阅仅影响源诊断，不改写最终确定性标签：

```yaml
quality:
  source_audit:
    reviews:
      - channel: object:SOURCE_ID:translation
        start_frame: 120
        end_frame: 180
        state: unreliable
        reason: Verified annotation error in the source recording.
```

审阅帧号为绝对 MoCap ID，右端不包含。`smoothing_source_ranges` 和 `source_dependency_ranges` 记录源窗口数组的半开行号范围，`sampling.npz` 的 `source_frame` 可转换为源 ID。`source_dependency_state/reason` 表示使用过哪些源异常，`source_interval_events` 保存输出样本之间的源异常；它们均不设置输出标签。数值命中源时间的容差为 `1e-10 s`，不继承近零权重邻居的证据。

平移 Gaussian 和局部 SO(3) 均值的默认 sigma 均为 `0.0167 s`，截断 3 sigma，最大旋转窗口跨度 90°。默认只在相邻平移超过 30 mm、旋转超过 30°或明确审阅边界时切段；导数警告本身不阻断平滑。人工确认错误样本隔离保留原值，不补齐、不平均 shape 或顶点。`enabled=false` 关闭平滑；单项 sigma 为零保持该通道原值。

raw 到 processed 的 10 mm／5°变化预算只检查物体，默认不否决准入；不生成手部变化预算或相对物体的手腕诊断。手部 Gaussian／SO(3) 平滑继续按 `smoothing.hand` 执行，其分段和旋转窗口限制属于处理算法，不生成手部质量标签。包含 hinge 的 profile 若启用独立部件平滑仍阻止准入；尚未实现受关节约束的共同去噪。

## 首尾支撑与 fixed 场景

支撑检测使用 `support.detection=endpoints`，检查最终输出的第 0 和 N−1 帧，包含重采样源时间映射。检测在对象筛选前使用完整源三角网格；向下射线不会把杯口补成平台。默认向上法向 z 至少 0.7、间隙最多 10 mm、候选射线局部穿透容差 2 mm。没有候选不直接断言悬空错误，手持需要结合任务语义解释。

从保留交互物体向下沿承载链保留背景对象。原 visual 网格及对应共同 collision 网格作为 fixed body，自动从原排除列表移入最终场景，在包内记为 `scene.json.environment` 中的静态 mesh。同一源物体只生成一个实例；仅末帧需要的支撑也保留，默认冻结在首次选中的输出端点。首尾支持物不同则保留并集。已有动态交互物体保持动态；计分物体不能改成固定背景。

同一支撑在两端的位姿以 5 mm／2°核对，并用冻结后的同一个场景再次检查承载采样点。冲突保留为 `unresolved`，不能通过复制、瞬移或动态跟随参考放行。固定桌面与额外支撑同时保留，桌面来源沿用 sequence 配置的显式依据。

明确的固定覆盖可配置：

```yaml
support:
  fixed_objects:
    tray:
      source_ids: [TRAY_SOURCE_ID]
      freeze_frame_idx: 0
      reason: Authored static background support for this window.
```

铰接背景需要在同一物体 ID 下明确列出所有 `source_ids`，冻结整个装配；不能只冻结一个已声明铰链部件。有限 box 代理仍需在 `scene.supports`、`support.replacements` 与 `support.decisions` 中显式配置及说明理由，核验两端承载覆盖。`irrelevant` 决定同样需要具体物体对与理由。显式无人手承载的 `support.rest_checks` 保留检查位姿与阈值；当前 `support.rest_checks_enabled=false`，不执行这些静置检查，也不执行场景的自由动力学诊断。设为 `true` 后，在统一 bench 环境中按封存场景设置执行短时自由动力学与已配置的静置检查，失败参与准入；默认使用 300 Hz、显式开启 Native CCD 和 MultiCCD，与名义 MuJoCo 评估一致；不把手持物体去手后的下落解释成数据错误。

## 全输出帧物体碰撞

`collision_check.enabled=false` 为当前默认值：不执行跨物体碰撞查询或桌面穿透诊断，不参与准入。设为 `true` 后检查全部输出帧，包括首尾，所有不同物体组的无序配对，包含交互物体、fixed 支撑、桌面，不包含双手。铰链连接的多 body 属于同一物体，组内配对排除；每个 worldbody 下独立静态 geom 保持独立物体身份。分组不修改 simulator 的实际自碰撞设置。

使用实际编译的 MuJoCo collision geom，组间深度为所有凸块配对的 `max(0, -signed_distance)` 最大值，不累加。严格超过 **0.01 m** 才超限；这是局部凸碰撞表示穿透，不是完整非凸物体的精确退出距离。

查询不依赖 solver contact 或碰撞过滤。包围球可排除明确分离的凸块；其余显式查询 `mj_geomDistance`，将正距离查询上界限定为 `1e-6 m`：本项只需穿透，过大的搜索 margin 可能使分离的 box／mesh 产生伪负距离。MuJoCo 3.7 原生 CCD 的零距离用同一编译几何的 libccd 复核，以处理完全重合凸体退化；查询后恢复原始模型选项。缺失几何、非法位姿或查询失败保留为未完成，数值为 NaN，不能当作零穿透。

质量残差超限不会跳过碰撞查询。报告只覆盖最终输出采样帧，不进行帧间路径细分，不给出插入成功、可达性或动力学结论。转换到其他 backend 的碰撞资产需另行复核；任务沿用 MuJoCo／MJWarp 编译几何约束。

## 检查开关

两项开关由 Hydra 独立管理，当前默认均为 `false`：

```yaml
collision_check:
  enabled: false
support:
  rest_checks_enabled: false
```

在 `preprocess-human-demo` 命令后追加 `collision_check.enabled=true` 或 `support.rest_checks_enabled=true` 即可单独恢复对应检查。静置开关使用各 sequence 已声明的 `support.rest_checks`，不删除其中的状态和阈值。碰撞资产生成、仿真中的真实碰撞、双手参考、首尾承载链保留及 FK／运动质量检查继续执行。

关闭时，`collisions.json` 记录 `status=disabled`、`frames_checked=0`、`passed=null`；数组保留 NaN 深度与 false 查询有效性。`support.json` 记录 `rest_checks_status=disabled` 和空结果列表；场景自由动力学报告（`diagnostics.json` 的 `validation.free_step_check`）记录零步、`finite=null`。`readiness.json.checks_enabled` 明确记录两个开关。任务不声明未经执行的碰撞验证 backend。

开关参与包身份；重新运行预处理生成新包，旧包及其失败报告保持原样，不能通过编辑旧 `readiness.json` 放行。

## 准入与查看

默认 `quality.admission.require_reliable_pose=false`、`require_reliable_velocity=false`、`source_warnings_block=false`。计分物体的完整输出时域、其余保留物体的初始化位姿仍接受质量检查；位姿和速度质量问题保留在 `quality.json/npz` 与 `readiness.warnings`，默认不单独阻止任务，供下游方法处理。显式设置 `require_reliable_pose=true` 可恢复位姿质量准入。缺失数据、非有限值和非法旋转仍按输入有效性规则拒绝；方法内部处理不改变共同评估参考。源异常、被输出网格略过的尖峰及平滑变化提示默认不阻止任务。

首尾支撑未解决、最终 FK／场景失败仍阻止准入。碰撞检查开启时，任一物体对超过 1 cm 或必要查询未完成阻止准入；静置检查开启时，已配置静置状态不稳定或自由动力学异常阻止准入。关闭的检查不阻止准入，也不记为检查通过。`ready=false` 仍保存全部参考和报告并可查看；任务准备在加载机器人和创建输出目录前拒绝。`ready=true` 不表示机器人能完成任务。

Viser 每帧分别显示 `Pose reliability`、`Velocity reliability`，异常实体的残差、阈值、预测方式及依赖帧；速度附带原始区间 idx。 `Reference quality` 同时列出两层各自的不可靠输出帧数量和完整索引（从 0 开始，连续范围包含首尾），没有异常时明确显示 `None`。可选择异常帧或循环跳到下一个异常帧，跳转自动暂停。`Scene quality markers` 默认开启：当前不可靠实体旁显示红色 `Pose unreliable` 或橙色 `Velocity unreliable` 圆点与文字，两层同时异常时并列保留；仅对物体生成标记。标记随实体移动，在可靠帧自动隐藏。`Endpoint supports` 显示冻结和两端核验，`Object collisions` 在检查关闭时明确显示 `disabled` 并禁用最坏帧跳转；开启时显示当前帧配对深度并可跳到最坏帧。`Endpoint supports` 同时注明静置检查是否关闭。源异常单独放在默认关闭的 `Source diagnostics`；不显示插入结论。

所有方法共用同一参考和时钟。消费者可以据标签调整方法内部的输入处理，但主指标不跳过帧、不改变统计分母。
