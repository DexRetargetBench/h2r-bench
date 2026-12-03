# 共同指标与结果格式

运行和重计分命令见[评估工作流](evaluation.md)，实际记录与时钟约定见[评估协议](evaluation-protocol.md)。

## 指标准备、计分与集合汇总

共同参数来自 [metrics/default.yaml](../conf/evaluation/metrics/default.yaml)：评估频率 30 Hz、每个 body 固定 128 个表面点、16,384 个面积均匀候选点再做 FPS、seed 0、无滤波。SR 默认使用 `success.position_metric: surface_mean`：每帧先计算所有物体部件上对应表面点的欧氏距离，再对全部点求平均，要求每帧均不超过 `success.position_threshold_m: 0.05`。各部件点数相同，部件因此等权；不对时间求平均。每部件姿态仍须 ≤30°，每 hinge 角差仍须 ≤30°，且 rollout 必须完整有效。ADD-AUC₁₀ 上界固定 0.10 m。角度配置使用度，计分内部转换为 rad；其余公式与失败处理见下文。

表面点在准备规格时固定于部件局部坐标，由实际姿态和共同参考姿态分别变换到世界坐标后逐点比较；采样独立于方法，所有评估 seeds 共用同一组点。SR 直接复用逐帧 `surface_error_m`，与表面 MAE 和 ADD-AUC 使用相同点和距离。`object_position_error_cm` 继续报告部件原点误差，作为辅助指标。表面位置首次越界标记为 `first_violation.kind=surface_position`、`name=object_surface`、`column=null`，全程峰值记录在 `maximum_errors.surface_error_m`（m）；姿态和关节失败仍标明具体部件或关节。

配置中的 `add_auc.max_distance_m=0.10`、`filter.type=none`、`aggregation.seed_std_ddof=1`，以及 `contact` 的 `min_duration_frames: 1`、`durations_ms: [100, 200]`、`sampling: physics_solve` 和 `window: full_task` 是当前协议固定值，用于明确记录协议；修改为其他值会被校验拒绝。

规格准备使用现有 MuJoCo 资产环境，从完整 visual mesh 和编译后的 mesh／geom 到 body 变换取得局部表面；不使用 collision pieces。调用为 `prepare-metrics task=<task 目录> [physics_hz=<数值>]` 加 `output=` 或 `batch=`／`name=`，见[评估工作流](evaluation.md)。


规格绑定一个 task 和一个物理步长，不绑定方法：物理步长是评估设置，`physics_hz=null` 时取 task 的名义步长，须与 `evaluate-server` 的 `physics_hz` 相同。`metric_spec.json` 的 `dt_s` 是该物理步长，`stride_ticks` 与 `end_tick` 按它计数；`evaluate-server` 拒绝步长不同的规格，计分时步长不同的 run 记为无效记录并保留失败分母。rollout 只在共同记录网格（`record_hz`，默认 30 Hz）上保存计分状态，300 Hz 物理对应 tick `0,10,20,…`，240／120 Hz 分别为 `0,8,16,…`／`0,4,8,…`，首末帧都保留。计分网格须是记录网格的子集，否则该轨迹标记 `metric_grid_not_recorded`。方法控制周期不改变这两个网格；控制周期不同的方法共用同一 task 和 metric spec，以 `task_id` 配对，同组须保持相同 `protocol_id`。不允许网格截短参考时域、外推或填补实际状态。所有速度、加速度和 jerk 都在取网格后从 position／pose／joint position 差分，不能先按物理频率差分再抽样，也不读取 simulator 速度计算指标。腕部旋转先用 `Log(R[t+1] R[t]ᵀ)/Δt` 求世界坐标系的角速度，对角速度做一阶、二阶时间差分分别得到角加速度和角 jerk。SR 只保证全部评估时刻满足阈值，不能保证两个时刻之间没有短暂越界。

`metric-spec/` 保存 `metric_spec.json`、`resolved_config.yaml`、`surface_points.npz`、`grid_reference.npz` 及 hash。规格记录 `task_id`、`robot_id`、`robot_name` 与物理步长 `dt_s`，读取时核对规格文件 hash 和 task 身份。后续计分只读规格；修改当前 conf 不影响已封存的规格。规格显式记录 `success.position_metric`，其值参与 `protocol_id`；`surface_mean` 为默认，`body_origin` 保留每部件原点距离判据。切换判据或调整阈值／频率应新建规格，对整组方法重算，包括基于共同完整 rollout 集合的加速度与 jerk 汇总；已有 run 绑定其他规格时输出 `metric_binding=rescored`，不重跑物理或改写原记录；只有新计分网格不是记录网格的子集时，才需要重新执行物理。首次事后计分标记 `posthoc`。

计分只需 NumPy／SciPy 和核心依赖，无需 UniSim、GPU 或方法环境；规格绑定了手部关键点时另需可选依赖 `mujoco`（与 `prepare-metrics` 相同），只用于正运动学。手腕加速度与 jerk 只使用 rollout 记录的手腕位姿；记录缺少手腕位姿，或其手腕坐标系定义与规格不一致时，相应腕部指标留空，来源写进明细的 `wrist_pose_source`。有限范围 hinge 使用直接角差；周期关节尚无展开／速度界配置，规格准备明确拒绝。

机器人加速度与 jerk 分别按腕部平移、腕部旋转和手指关节报告。腕部平移和手指关节的加速度使用 `(x[t+1] − 2x[t] + x[t−1]) / Δt²`。每只手的腕部指标取三维向量模长在时间上的均方根（RMS），手指指标对时间和该手全部手指关节取 RMS，再对各手的结果等权平均。平移加速度单位为 m/s²，角加速度和手指关节加速度为 rad/s²。T 帧产生 T−2 个加速度样本、T−3 个 jerk 样本，样本不足时对应指标留空。旧报告可从已有 rollout 重新计分得到加速度。

**手部关键点 jerk**（`hand_keypoint_jerk_m_s3`，m/s³，越低越好）把腕部平移、腕部旋转和手指运动合成一个量。每只手的关键点是腕部测量坐标系原点，加上 [conf/evaluation/hands/<hand>/keypoints.yaml](../conf/evaluation/hands/sharpa_wave/keypoints.yaml) 按手型列出的各手指 body 原点；`sharpa_wave` 每根手指 4 个，从指根到指尖，每只手共 21 点。关键点的世界坐标由 task 模型在记录的 `robot_q` 上做正运动学得到，不推进物理，也不读取速度。在计分网格上对位置做三阶差分，取 jerk 向量模长对时间和该手全部关键点的 RMS，再对各手等权平均。规格的 `keypoints` 字段固定该 task 各手的 body 列表和映射文件的 hash；没有关键点映射的手型该字段为 `null`，早于该指标的规格没有此字段，这两种情况下指标为 `unavailable`。只有完整 rollout 才计算。已有 rollout 用新准备的规格重新计分即可得到，不需要重跑物理。离手腕越远的关键点运动越大，这个量偏重手指；手腕与手指各自的差异仍看三项分项 jerk。

### 接触指标：CCR、接触力波动、接触覆盖率与抓握力

四项指标都来自同一份逐物理求解步的手指接触力记录，只对完整 rollout 计算，并对全部完整 rollout（不论 SR 成败）求集合均值。

**手指接触力。** 每根手指、每个物理求解步，把该手指全部 collision body（含固定在指端上的 body）与 task 目标物体部件（`scoring_parts` 中带碰撞几何的部件）之间每个接触的压缩法向力（N）相加。手掌、手指之间、桌面等场景和非目标物体不计入。接触在同一手指的不同 link 之间、或在不同目标部件之间移动时，仍是同一根手指的连续接触。

**接触状态。** 每根手指初始为 off；力 ≥ `force_on_n` 时转为 on，≤ `force_off_n` 时转为 off，介于二者之间保持原状态。随后把短于 `min_duration_frames` 个计分帧（30 Hz 下 33.3 ms）的内部游程并入相邻状态：先填补短暂的 off 游程，再清除短暂的 on 游程；首末游程保持不变。这一步不平滑力信号，只规定可计的最短事件：持续抓握中，MuJoCo 的穿透式软接触会在手指沿表面平滑运动时出现微米级、通常不到 10 ms 的分离（MuJoCo 在该步检测不到接触，力直接降到 0，随后以更大的力重新接触）。这类分离不随碰撞算法、求解器迭代或碰撞凸包精度消失，物理步长越小反而越多越短，不是方法的行为；短于一帧的变化在计分记录和视频中也看不到。

**CCR（contact chattering rate）**，单位为每根手指每秒的事件数（`1/(finger*s)`），越低越好。上述状态中，内部 on 游程短于时长上限记为一次短暂接触，内部 off 游程短于上限记为一次短暂脱离；首末游程只有一侧边界，不计。游程按求解区间数与严格上限比较，上限落在两个 tick 之间时同样按区间数比较。`CCR = (短暂接触 + 短暂脱离) / (K × T)`，`K` 是 task 所选手的全部手指数（方法未使用的手指也计入），`T` 是完整任务区间的物理时长。主表为 33.3–200 ms（`contact_chattering_rate_200ms`），敏感性表为 33.3–100 ms（`contact_chattering_rate_100ms`），二者来自同一状态序列。

**接触力波动**（`contact_force_fluctuation_per_s`，1/s，越低越好）衡量接触期间负载变化的快慢。每根手指先对每个计分帧内的力求平均（即每帧冲量），微米级分离几乎不改变它；在相邻两帧平均力都 ≥ `force_on_n` 的帧对上，取 `|ΔF| / Δt` 的均值，除以这些帧对平均力的均值，所有手指合并统计。

**接触覆盖率**（`contact_coverage_pct`）是至少一根手指为 on 的时间占完整区间的比例；**抓握力**（`grip_force_to_weight`）是至少一根手指负载（帧平均力 ≥ `force_on_n`）的帧上全部手指帧平均力之和的均值，除以目标部件的名义重力（含刚性附着的 body；固定在世界上的部件不计）。二者描述接触多少与按压多紧，没有好坏方向，用于解读另外两项：CCR 按全部任务时间归一，接触少的方法变化机会也少；力波动按平均力归一，按压越紧数值越低。抓握力用名义质量，`sim-dr` 的质量随机化不计入；它不是“任务所需最小力”的倍数——物体由桌面支撑或拉动铰接部件时，所需的手部力不由重力决定，需要额外记录支撑力才能定义。

阈值 `force_on_n: 0.2`、`force_off_n: 0.05` 由 2026-11-22 的校准确定：重放 24 条成功 rollout 的已记录命令（五个数据集，与原 rollout 逐位一致），在无接触、轻载稳定接触和主动松开三类片段上比较。无接触时法向力恰为零（冲击除外），`force_off_n` 只用于排除极轻的擦碰；`force_on_n` 取 0.2 N 仍能识别轻载稳定接触（这些片段的中位力 0.68 N）。一帧最短时长的依据：在同一段抓握上，物理步长取 300／1200／3000 Hz 时，不设最短时长的 CCR 为 9.8／18.1／28.6，设为一帧后为 0.20／0.10／0.30（只差几个事件），保持命令不变时为 0；接触力波动在三种步长、较软接触和单点接触下为 5.8–6.1 1/s，保持命令不变时为 0.6。用于正式比较前，应在对应的方法与任务上复核。

每个 MuJoCo／MJWarp rollout 都记录接触力，与控制器是否请求接触观测、控制周期无关（记录方式见[评估协议](evaluation-protocol.md#手指接触力)）。手指划分在 [conf/evaluation/hands/<hand>/fingers.yaml](../conf/evaluation/hands/sharpa_wave/fingers.yaml) 中按手型显式给出，`prepare-robot` 与 `prepare-metrics` 在编译模型上校验；规格的 `contact` 字段固定该 task 的手指区域（顺序、各手指的 collision body）和目标 body。没有手指划分的手型，规格中该字段为 `null`。计分读取 `finger_contact_forces.npz`，核对求解 tick 连续、行数、手指顺序、目标身份和物理步长后再计算；接触状态与 CCR 使用物理时钟；最短时长、力波动和抓握力的帧取计分网格（`stride_ticks` 个物理步）。

| 轨迹或数据状况 | CCR 处理 |
| --- | --- |
| 完整、有效且有接触的力记录 | 全部计分；没有可计事件时 CCR 为有效的 0。完整但 SR 失败的轨迹保留诊断值，不进入质量均值 |
| 完整记录，所有手指始终为 off（或从未负载） | CCR、力波动与抓握力状态 `no_contact`（不进入均值，`n_no_contact` 计数），覆盖率为 0 |
| 目标部件都固定在世界上 | 抓握力 `not_applicable` |
| 提前终止 | SR 与 AUC 照常记失败；完整区间的接触指标留空（`incomplete_or_invalid`），力记录保留观测到的前缀 |
| 缺失、不完整或无效的力记录 | 接触指标留空并记录 `reason`（`missing_trace`、`invalid_trace` 等）；其他指标不受影响 |
| 历史、CPU backend（Motrix）或自报（`method-sim`）rollout | 没有可用记录，显示为 unavailable；需要新的独立物理 rollout 才能得到 CCR |
| 规格早于接触测量（无 `contact` 配置） | unavailable，原因 `specification_without_contact_measurement`；用新规格重计分即可，无需重跑物理（若 rollout 有力记录） |

逐轨迹 `metrics.json` 的 `contact` 给出阈值、手指顺序、逐手指的覆盖率、被并入的短游程数与两种事件在两个上限下的计数，以及 33.3–200 ms 的全部事件（手指、类型、起止求解 tick、时长和计入的阈值），可对照回放检查；汇总报告的 `episodes` 保留计数，不保留事件列表。

`score-evaluation` 输出每个 seed 的 `metrics.json`、`frame_metrics.npz` 和输入／代码 hash（输入包括 `finger_contact_forces.npz`）。刚体 articulation 为 N/A；逐轨迹的耗时字段 `synthesis_time_ratio` 保持 `null/deferred`，效率指标只在集合汇总时由构建记录按 case 计算（见[效率指标](#效率指标)）。完整但 SR 失败的轨迹仍保留连续误差、加速度和 jerk 明细，供诊断使用；这些指标不进入集合质量均值，其 AUC 进入 AUC-All，但不进入 AUC-SR。崩溃／缺失轨迹 SR=0，逐轨迹 AUC 的无效帧贡献零且分母保留完整参考帧数，连续误差、加速度和 jerk 留空。部分有效轨迹的 AUC 仍包含有效帧贡献，不因 SR 失败而整条清零；完全缺失轨迹的 AUC 为零。损坏或结构错误的 NPZ／JSONL 作为失败记录保留完整分母；最终 NPZ 通过临时文件原子替换写入。NPZ 与 JSONL 矛盾、时钟错乱和缺失物理 tick 均明确报告，不通过 `nanmean` 或短前缀均值掩盖。重新定位 task 可用 `--task`；`--seeds` 可显式声明包含缺失 episode 的预期种子。

集合汇总从运行前定义的清单确定预期全集；SR 与 AUC-All 包含该全集，AUC-SR 与其他质量均值只选择其中通过 SR 且该指标有效的轨迹，再按下述 seed 等权规则汇总。路径相对于清单文件。清单由 `declare-evaluation` 在运行前写入（见[评估工作流](evaluation.md#预先声明评估集合)），它用与 `evaluate-server` 相同的 Hydra 配置解析 DR、物理步长、初始化准入规则和 seed 外扰，填好条件身份；手写清单仍按同一格式校验。例如：

```json
{
  "format": "h2r-evaluation-set-v1",
  "entries": [
    {"method": "flashchord", "case_id": "box-sharpa",
     "task": "inputs/tasks/box-sharpa", "spec": "inputs/metric-specs/box-sharpa",
     "run": "rollouts/box-flashchord-mujoco-01-sim",
     "training_seed": 42, "seeds": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
     "simulator": "mujoco", "group": "sim",
     "evaluation_mode": "sim", "backend_implementation": "unisim",
     "dr_config_sha256": "<resolved DR sha256>",
     "dt_s": 0.0033333333333333335, "initialization": {"max_penetration_m": 0.02},
     "disturbance": {"enabled": true, "hold_s": 0.03333333333333333,
                     "linear_acceleration_std_m_s2": "<std>", "angular_acceleration_std_rad_s2": "<std>"}}
  ],
  "excluded": []
}
```


`method` 应匹配 run binding；`training_seed` 应匹配 run 的同名字段，无训练的方法可同时省略。不同训练 seed 使用不同 entry 和 run 路径；同组方法必须声明相同案例和评估 seeds，包括预计存在但未生成文件的运行。方法之间以 `task_id` 配对：案例键默认为 `task_id`，`case_id` 是它的可读名称，同一比较组内同一 `case_id` 必须对应同一 `task_id`，否则报错。控制周期不同的方法使用同一 task，无须为此另设案例。重复记录和不同协议拒绝混合；缺失 run 仍生成 SR／AUC 零分与连续指标空值。

集合汇总默认只生成 `summary.json` 与 `results.md`。按机器人（`robot_id`）／dataset／声明的 group／评估条件／evaluation simulator／training_seed 分组，不同训练 seed 分表。每个 case × evaluation seed 只运行一条轨迹；不同 case 可复用同一 seed 编号。同一 seed 内先对案例等权统计，再对 seed 均值等权统计，不按帧数或成功轨迹数量加权。AUC 明确输出两列：

| 显示名称 | 汇总字段 | 统计集合 |
| --- | --- | --- |
| AUC10-All | `add_auc_10_all_pct` | 全部预定轨迹，包含完整失败、提前终止和缺失轨迹 |
| AUC10-SR | `add_auc_10_success_pct` | 仅 `success=true` 的完整成功轨迹 |

逐轨迹指标继续保存为 `add_auc_10_pct`；集合汇总不使用这个未区分统计集合的字段。AUC 阈值与统计集合分别标明，补充分析中的 AUC5 等其他阈值也同时报告 All／SR 两列。物体位置／朝向、铰链角与表面位置／速度只对 `success=true` 的轨迹等权求平均。Action Quality 组（三项加速度、四项 jerk、两项 CCR、接触力波动、接触覆盖率与抓握力）描述机器人怎么动，对全部完整 rollout（`complete_valid_rollout=true`，跑完整段任务，不论 SR 成败）等权求平均；提前终止、崩溃、初始化被拒或缺失的轨迹没有覆盖整段任务的测量，不计入。CCR、力波动与抓握力另排除 `no_contact` 轨迹，覆盖率把它们按 0 计入。没有成功轨迹时，AUC-SR 和其他成功条件质量均值为 `null`，状态为 `no_successful_trajectories`；没有完整 rollout 时，Action Quality 均值为 `null`，状态为 `no_complete_rollouts`；SR 为 0，AUC-All 仍报告全集均值。

每项汇总标明 `population`（`sr_success`、`complete_rollout` 或 `all_expected`）。`n_expected` 是全集大小，`n_excluded_failed` 是 `sr_success` 指标因 SR 失败排除的数量，`n_excluded_incomplete` 是 `complete_rollout` 指标因 rollout 未跑完排除的数量；`n_eligible` 是筛选后扣除 N/A／deferred 的数量，`n_valid` 是有效指标数量，统计集合中缺失或无效的指标仍通过 `n_invalid` 显式报告。AUC-All 不因 SR 失败排除轨迹；若输入计分值异常缺失，则均值留空并标记 `incomplete_coverage`，不缩小预定分母。正常的缺失 rollout 已由计分器生成 AUC=0，属于有效计分值。左右手加速度与 jerk 使用同一完整 rollout 筛选。接触指标另给出 `n_no_contact` 与 `n_unavailable`，分别是完整 rollout 中实测无接触与没有可用力记录的数量。覆盖率始终针对全集。某项指标对全部预定轨迹都不适用时（例如任务没有物体关节，articulation 误差），汇总状态为 `not_applicable`，与是否成功无关；只要有适用的轨迹，其中没有成功的仍记为 `no_successful_trajectories`。

跨评估 seeds 继续对各 seed 的均值等权统计，报告均值与样本标准差（ddof=1，只有一个有效 seed 时标准差留空）。AUC-SR 与其他成功条件质量均值排除没有成功轨迹的 seeds，Action Quality 均值排除没有完整 rollout 的 seeds，并通过 `n_seeds_excluded_no_success`、`n_seeds_excluded_no_complete`、`n_seeds_eligible` 与逐 seed 计数说明分母；指标不适用的 seeds 单独计为 `n_seeds_not_applicable`，全部不适用时跨 seed 状态也为 `not_applicable`，不记为 `incomplete_coverage`；SR 和 AUC-All 仍包含这些 seeds。AUC-All 若有 seed 的计分均值异常缺失，则跨 seed 均值与标准差也留空并标记 `incomplete_coverage`。`seed_axis=evaluation` 明确标准差来自评估重复，不是训练间差异。加速度与 jerk 都与 SR 一起报告。某 seed 的完整 rollout 全部无接触时，该 seed 不进入 CCR、力波动与抓握力的跨 seed 均值，计入 `n_seeds_excluded_no_contact`；所有 seed 都没有可用记录时状态为 `unavailable`。配对统计（`paired_acceleration`、`paired_jerk`、`paired_contact`）对每项指标取所有参与方法都跑完整段任务（完整 rollout，不论 SR）且均有该指标有效值的案例（`common_cases`、`n_common`），报告缺失案例与配对数量；共同集合为空时配对数为 0、均值为空。

汇总记录 `aggregation_policy=auc_all_and_success_v2`（v1 的 Action Quality 只统计 SR 成功轨迹）。该口径只属于集合汇总，不改变封存 metric spec、逐轨迹指标或 `protocol_id`；release 与 comparison 只接受当前口径的报告，旧报告重新汇总即可。

### 物体偏离终止对指标的影响

评估默认启用 bench 自有的物体偏离终止（`termination.object_deviation_m=1.0`，见[评估协议](evaluation-protocol.md#物体偏离终止)）。终止轨迹的 `reason=object_deviation`、`complete=false`，按提前终止计分：

- SR：终止轨迹必然 SR=0。触发时计分物体自由根的 body 原点已偏离参考 1 m，远超 SR 的厘米级位置阈值；不终止也已在该帧或之前判为失败，SR 不变。
- AUC-All：终止后的帧作为无效帧贡献零，分母仍为完整参考帧数。ADD-AUC 只积分到 10 cm，物体基座偏离 1 m 后在后续帧回到 10 cm 内的物理可能性可以忽略，因此 AUC 与不终止的轨迹一致。ConTrack `model_5000` 的 20 条不终止的全时域 rollout 中，首次超过 1 m 后所有帧的表面误差均不小于 0.94 m，对 AUC 的贡献本就为零。
- AUC-SR、位置／姿态／铰链／速度误差：只统计 SR 成功轨迹；Action Quality：只统计完整 rollout。终止轨迹本来就不进入这些均值。

因此该规则只缩短已确定失败的物理执行，不改变指标；它也避免物体在无地面场景中长时间自由下落导致的无意义大误差和计算开销。`run.json.termination` 记录实际阈值和检查的 body。

### 效率指标

`synthesis_time_ratio`（单位 s/s，越低越好，界面显示为倍率 ×）是处理每 1 s 人类数据所用的构建时间：

- 分子是方法构建（`prepare` 与 `train`）中成功运行的墙钟时间，由 `time-stage` 从外部计时；CPU 与 GPU 阶段都计入，失败与中断的尝试不计入，评估 rollout 和在线控制器耗时不计入。
- 分母是计入的 sequence 的人类片段时长（task 的 `duration_s`），不论 rollout 成败。
- 两类 sequence 不计入分子与分母，只计数：构建有阶段从未成功（没有可部署的产物，计入 `n_excluded_incomplete_build`），以及该 sequence 在本组的全部轨迹都以 `initial_collision` 结束（方法的产物从未执行，`executed` 为 false，计入 `n_excluded_not_executed`）。这两条按构建记录与评估结果判定，对所有方法相同；例如 SPIDER 被上游提前停止、没有 plan 的任务，以及只封存初态、初态未通过准入的任务都不计入。`n_counted` 是计入的 sequence 数。
- 服务多个 case 的共享构建，每次成功运行按其 `cases` 的人类时长比例分摊到各 case；case 的时长先取同一评估清单中的 task，清单外的 case 从该 task 所在 suite 读取。
- sequence 的值为该 case 的分摊构建时间除以其人类时长；分组 Overall 和界面中的数据集合并行为计入的各 sequence 分摊时间之和除以其人类时长之和，共享构建因此只计一次。值没有 seed 间离散度（`std` 为 null），`population` 为 `all_input`。
- 计入的 sequence 中有没有构建记录的，不给出数值：全部未记录为 `unrecorded`，部分未记录为 `incomplete_coverage`。没有可计入的 sequence 时，值为空，状态为 `incomplete_build`（有构建失败）或 `not_executed`；单个被排除的 sequence 同样显示为空。

耗时依赖硬件与同机负载，比较时应固定硬件或并列说明可见 GPU。指标定义不读取方法日志，也不按训练曲线截断，训练预算由方法的正式配方决定。

### 统一报告与逐 sequence 结果

`h2r-summary-v2` 是报告封装版本，汇总口径为 `auc_all_and_success_v2`。`summary.json` 包含：

- `groups`：各方法／训练 seed／比较组的 Overall、逐 evaluation seed 和逐 sequence 统计。sequence 按 `case_id` 区分；显示名称取参考的 `profile`。
- `inputs`：每个声明 run 的 `task_id`、规格、评估条件、backend 配置、checkpoint 身份（控制器上报的 `checkpoint`、`sha256`）、参考的 `dataset`／`profile` 与来源路径。可用的 iteration 读取控制器记录；FlashCHORD 的 environment steps 可读取清单中的 `checkpoint_environment_steps`。训练进度保留数值、单位和来源，不从文件名猜测。可选 `variant` 标明方法配置。
- `episodes`：全部预定轨迹的标量指标、有效性、失败摘要与输入引用，包括缺失轨迹。
- `paired_acceleration`、`paired_jerk` 和 `paired_contact` 分别保存共同完整 rollout 集合的加速度、jerk 与接触指标及各自的有效案例数。
- `evaluation_set`：本次使用的清单快照，路径相对该报告目录；另保留原清单定位与代码 hash。
- `resources`：墙钟资源，不参与分组；除构建的 `processing_s` 与 `human_s` 构成效率指标外，不进入其他指标。`inputs[].resources.build` 来自声明的构建记录（未声明时为 null）：各阶段成功耗时 `wall_s`、尝试与失败次数、失败耗时，全部已记录阶段都有成功时的合计 `wall_s`，checkpoint 核对结果 `verification`（`checkpoint_sha256`／`unverified`），可见 GPU、主机与记录 hash；`inputs[].resources.online` 来自 `run.json`：控制器初始化等待、控制步等待与步数、推进的模拟时长、每控制步毫秒数和每模拟秒的控制器耗时。含共享构建记录运行的阶段带 `shared`（`record_sha256`、`n_cases`、共享部分的 `wall_s`、`n_runs`、`n_failed`），阶段 `wall_s` 为逐 case 部分与共享部分之和，`shared.allocated_wall_s` 是本 case 按人类时长分到的共享耗时；构建的 `processing_s` 为逐 case 部分加分摊的共享部分（构建不完整时为 null），即效率指标的分子；`resources.human_s` 是该 case 的人类片段时长；`groups[].sequences[].resources.executed` 记录该 case 在本组是否有轨迹通过了初始化，供效率指标排除从未执行的 case（结果界面对没有该字段的旧报告按逐轨迹结果判定）。构建的 `record_sha256` 只指逐 case 记录（仅有共享部分时为 null）。`groups[].sequences[].resources` 按 case 合并，同一 case 的构建只计一次；共享部分在各 case 中以全部耗时出现，分组的 `total` 中同一共享部分只计一次，并给出 `n_shared_sequences` 与 `n_shared_builds`；`groups[].resources` 给出逐 sequence 的合计、均值、中位数和最小／最大值及已记录、已核对的 sequence 数，未记录的 sequence 只减少计数，不按零计入。同一 case 的 `sim` 与 `sim-dr` 共用一次构建，两组显示相同的构建耗时。命令与记录见[评估工作流](evaluation.md#记录构建与在线计算耗时)。

记录按评估条件分组：mode、实际 backend、实现身份、所选 DR 参数的 hash、物理步长 `dt_s`、初始化准入规则 `initialization`、seed 外扰 `disturbance` 和物体偏离终止规则 `termination`；逐 seed 的不同参数不拆组，配对方法的同一 task／seed 必须记录一致样本身份。清单中每项必须显式声明 `evaluation_mode`、`backend_implementation`、`dr_config_sha256`、`dt_s`、`initialization` 与 `disturbance`，并与 run 一致，不一致时汇总报错；即使 run 缺失，也使用声明身份留在原比较组。清单缺少这些条件身份时汇总报错；run 缺少时整个 run 记为无效记录，保留失败分母。Markdown 与 HTML 展示相同条件和训练 → 评估 backend。

[方法内 rollout](evaluation.md#方法内-rolloutmethod-sim自报)（`method-sim`）用同一个 metric spec 和同一套计分：SR、AUC、误差、加速度与 jerk 的定义、统计集合和失败处理都不变。它的条件身份只含各方法共有的部分（`backend_implementation: method`、没有 DR hash、计分时钟步长、初始化准入规则、无 seed 外扰），汇总时每个方法单独成组，不与其他方法配对，也不参与跨方法的加速度与 jerk 配对；`groups[].provenance` 为 `self_reported`，`inputs[].method_rollout` 记录方法上报的仿真说明、成功标准、方法判定的通过条数和状态是否经过插值。记录步长与 30 Hz 网格不对齐时状态经三次样条重采样；用按物理步记录的 bench rollout 核对过（300 Hz 抽成 100 Hz 再导入）：SR 与 AUC 不变，物体误差的相对偏差在 2e-5 以内，三项 jerk 的相对偏差不超过 0.3%。`results.md` 在各组表格之前给出对照表 “Method rollouts (self-reported)”。

`results.md`、跨批次对比和结果界面使用同样的三组指标（`reporting.METRIC_GROUPS`）：

| 组 | 指标 | 统计集合 |
| --- | --- | --- |
| Tracking Accuracy | SR、AUC10-All、AUC10-SR、物体位置／朝向误差、铰链角误差、表面位置／速度误差 | SR 与 AUC10-All 为全部预定轨迹，其余为成功轨迹 |
| Efficiency | 每秒人类输入的处理时间 `synthesis_time_ratio` | 按 case 的构建记录 |
| Action Quality | 腕部平移、腕部旋转、手指关节的 RMS 加速度与 jerk（六项）、手部关键点 jerk、CCR 33.3–200 ms、接触力波动、接触覆盖率、抓握力；CCR 33.3–100 ms 在敏感性表中 | 完整 rollout（不论 SR） |

每组均列出全部 sequence 和 Overall。轨迹指标为 evaluation seeds 上的 mean／sample std，效率为按 case 的构建时间倍率；空值保留原因，覆盖率详情列出有效、排除、无效及其中无接触的数量。Action Quality 之后的敏感性表并列 CCR 33.3–200 ms 与 33.3–100 ms，及其共同的有效／无接触／无记录／失败轨迹数。Efficiency 表之后是资源表，逐 sequence 列出准备、训练与合计耗时、分摊后的处理耗时、人类片段时长、checkpoint 核对和控制器耗时，并给出均值与合计。已保存的报告按其中记录的分组标签显示；早于某项指标的报告显示为 unrecorded。

Overall 沿用先在每个 evaluation seed 内跨案例平均、再跨 seeds 平均的规则；它不保证等于逐 sequence 行的算术平均。成功条件指标会受到不同 sequence 成功分布的影响。改变 sequence 等权口径需要明确区分，不能借展示调整替换已有指标。

同一比较组／方法／case 的不同 checkpoint 应声明为不同 `group`，不把不同策略混入同一个 Overall。固定 iteration 的各 sequence 可共用一个 group；每序列单独选定 checkpoint 的评估集合也可显式构成一个 group。未知 iteration 保留为空，不影响计分。

重新生成同一输入集合的报告时，将原 `summary.json` 作为 `--evaluation-set` 传给 `summarize-evaluations`。


每次生成新的报告目录。逐帧 NPZ 和逐 seed 独立 JSON 由 `score-evaluation` 显式导出；集合汇总只写 `summary.json` 与 `results.md`。
