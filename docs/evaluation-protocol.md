# 共同评估协议

运行命令见[评估工作流](evaluation.md)，计分与报告见[指标说明](evaluation-metrics.md)，任务包及其读取见[格式规格](formats.md)。本页定义任务、评估设置、在线控制、实际记录和评估 backend 的边界。

## 任务与物理语义

- 任务包（`h2r-task-v1`）固定一个 demo、一个 robot 及两者装配后的完整物理模型（`scene.xml`、`compiled.json`），身份为 `task_id`。任务不含方法、控制周期或评估设置；参考、时长、参与手、名义步长和物体起始状态都来自所含 demo。整机打包的机器人可以多出 task 不用的手：它由方法控制，评估只记录与计分参与手（`hand_sides`）的腕部、关键点和手指接触。加载时经 `h2r_io` 校验 task、demo、robot 的全部文件；方法提交的模型与场景路径不会进入 evaluator。
- 物理步长是评估设置，对所有方法相同：`physics_hz=null`（默认）使用任务的名义步长，公共默认为 **300 Hz**（步长 `1/300 s`）；显式数值覆盖它。MuJoCo／MJWarp 均以该步长运行任务模型，其余物理参数保持封存值；实际步长记入 `run.json.dt_s`，并属于评估条件。预处理的静置与自由动力学检查按名义步长进行，不要求与评估步长一致。任务终点必须落在整数物理 tick，否则拒绝，不静默取整。N 帧 30 Hz 参考覆盖 `(N-1)/30 s`，含初态记录。
- 控制周期由方法在 `start.requirements.control_dt_s` 中声明，必须是物理步长的正整数倍，否则 start 被拒绝；最后一个控制区间可缩短，物理步长保持不变。实际的每周期物理步数记入 `run.json.control_ticks`。评估步长独立于方法的训练与规划设置，训练配置和 checkpoint 不随它改变；方法控制器须在自己声明的周期上保持原有的控制语义。
- 同组方法可使用不同控制周期，但任务、物理步长、完整机器人能力、初始化准入、物理条件和指标协议一致，并使用同一 task 与 metric spec。计分读取共同记录网格上的真实物理状态，与控制周期无关。
- MJWarp／MotrixSim 记录以 `run.json.physics_time_clock=float32_sequential_v1` 标明原始 backend 时间的 float32 逐步累加语义；执行和计分按同样的加法舍入核验时间回读，避免小步长长轨迹的舍入误差被当作 reset。原始 `physics_time_s` 保留，任务／控制／计分时间仍为整数 tick × dt；MuJoCo 记录没有该标记，按 tick × dt 核验。
- 物体自由根与物体关节取共同参考的首帧，速度为零，无 warm-up。方法仅提一次完整具名机器人初态（有 base 关节的机器人包括 base 的初始放置）；bench 核对有限值、机械限位和静态接触穿透，穿透阈值是评估设置，见[初始化与初始帧碰撞检查](#初始化与初始帧碰撞检查)。无隐藏预抓取或 settling。
- 每个标量关节目标由 MuJoCo／MJWarp 原生执行器施加：位置关节为位置伺服，速度关节（只用于 base）为速度伺服。pose 关节（`vw_free_sharpa_wave` 的腕）的目标是世界系位姿，由 UniSim 的浮动根位姿伺服施加，见[执行器](#执行器)。仅在共同模型开启 `ctrllimited` 时裁剪标量目标；机械限位不自动成为目标限幅。增益、力矩上限和接触参数归共同模型。
- UniSim 注入传感器后重新核对编译物理参数。场景装配和传感器注入保留原始惯性参数，避免 XML 序列化舍入；局部适配还保留 hull 顶点上限与 option 数值精度，不改写输入包或已安装的 UniSim。
- 初态不合法或控制目标无效时仅结束对应 seed；其他 seed 继续。完成槽位不再接受控制或记录，也不会自动 reset。连接／批次故障终止剩余 seed，保留已有物理前缀。

## 执行器

标量关节的伺服写在任务模型里，由 MuJoCo／MJWarp 原生计算，增益与限幅见 `compiled.json`。pose 关节是一个 free joint，模型里没有它的执行器；bench 在创建评估世界后为每个 pose 关节所在的 body 声明 UniSim 的浮动根位姿伺服（`configure_floating_root_servo`），增益取机器人包 `semantics.pose_servos`，不设力或力矩限幅。每个物理子步、每个 world，伺服用该子步开始时的状态和当前目标计算：

```text
F = kp_t · (p* − p) − kd_t · v          世界系力，作用在 body 原点
e = Log(q⁻¹ ⊗ q*)                       body 坐标系旋转向量，|e| ≤ π
τ = kp_r · e − kd_r · ω                 body 坐标系力矩
```

`p`、`q` 为 free joint 的位置与归一化四元数，`v`、`ω` 为它的 `qvel`（body 原点的世界系线速度、body 坐标系角速度），`p*`、`q*` 为目标；`(F, τ)` 就是该关节六个自由度上的广义力。姿态误差取最短弧：`q⁻¹⊗q*` 的 `w` 为负时整体取反，`w` 恰为 0（相差 180°）时取反使虚部第一个非零分量为正。P 与 D 都是显式的，UniSim 以 float32 计算。力矩的比例项自然上界为 `kp_r·π`；力的比例项随位置误差线性增长。

- 目标来自动作延迟队列，bench 每个物理步之前写入（`set_floating_root_servo_target`），与标量关节的目标同步生效；初态位姿就是第一个目标，起始时伺服输出为零。
- frame 的 `actuator_force` 在 pose 关节的六列上是最后一次求解所用的伺服输出（世界系力、body 坐标系力矩），取自 UniSim 的施力读回，不来自传感器；初始帧为零。
- MuJoCo 后端上，UniSim 在每个子步前的回调中计算伺服；有 pose 关节的 task 创建世界时设 `refresh_pre_step_body_state=False`，因为回调前刷新 body 传感器要求 Euler 积分器（[unisim#586](https://github.com/unilabsim/unisim/issues/586)）。伺服只读 qpos／qvel，bench 的 body 状态在每步之后由 qpos／qvel 计算，不受影响。
- 控制律由固定的 UniSim 提交确定，`tests/evaluation/backends/test_pose_servo.py` 在 MuJoCo 与 MJWarp 上把它与上式的纯 MuJoCo 参照逐步对照（含 `w` 为负与恰好 180° 的目标）；升级 UniSim 时须重跑。
- `compiled.json.pose_servos` 记录伺服的实现与名义增益；`sim2sim` 尚未驱动 pose 关节，这类 task 以 `unsupported_backend` 结束。

## 状态与目标的布局

关节按 `joint_names` 排列，每个关节占的列数由 `joint_units` 决定，`h2r_io.joint_layout(semantics)` 给出各关节的列：

| 单位 | 关节 | 位置布局（q） | 速度布局（v） |
| --- | --- | --- | --- |
| `m`、`rad` | slide、hinge | 1 列 | 1 列 |
| `pose_wxyz` | free（`control: pose`） | 7 列：x, y, z, qw, qx, qy, qz，腕部在世界系的位姿（MuJoCo `qpos` 的顺序） | 6 列：body 原点的世界系线速度、body 坐标系角速度（MuJoCo `qvel` 的顺序） |

frame 的 `robot_q`、`effective_target` 与记录的 `robot_q`、自报 rollout 的 `robot_q` 按位置布局；frame 的 `robot_dq`、`actuator_force` 按速度布局。只有标量关节的机器人，两种布局都是每关节一列，与以前相同。

pose 关节的 `initial_robot` 与 `joint_targets` 值是七个实数 `[x, y, z, qw, qx, qy, qz]`；四元数模长与 1 相差超过 1e-3、个数不对、不是实数或超出 float32 范围时，初态以 `invalid_initialization`、控制以 `invalid_control` 结束该 episode。bench 把四元数归一化后使用，`effective_target` 是归一化后的值；`q` 与 `-q` 等价。free joint 没有限位：初态不做限位检查（仍做初始帧碰撞检查），`hello.ctrl_range` 在它上面为 `null`、`ctrl_limited` 为 `false`。

## 物体偏离终止

评估顶层 `termination.object_deviation_m`（[evaluate.yaml](../conf/evaluation/evaluate.yaml)，默认 1.0 m）是评估设置，对所有方法相同，不属于方法配置；阈值属于评估条件，不同阈值的结果不归入同一组，`declare-evaluation` 用 `--override termination.object_deviation_m=...` 声明相同的覆盖。检查对象是计分物体的自由根 body（`object.roots` 中属于 `scoring_parts` 的根），参考为 task 所含 demo 的参考中该部件的位置，按物理时间线性插值。每个记录网格 tick 读取 body 状态后，若 body 原点到同一时刻参考位置的距离超过阈值，先记录该 tick，再以 `reason=object_deviation` 结束该 seed，其余 seed 继续。只看真实物理状态，不受观测噪声或延迟影响。

设为 `null` 关闭该检查。实际阈值与检查的 body 写入 `run.json.termination` 和 `resolved_config.yaml`，阈值同时记入评估清单的 entry；检查的 body 随 task 而定，不属于条件。对计分的影响见[指标说明](evaluation-metrics.md#物体偏离终止对指标的影响)。

## 数值配置与封存

引擎数值设置分两处：

| 配置 | 内容与生效时机 |
| --- | --- |
| `suites/<version>/physics/mujoco.yaml`（如 [v0.0](../suites/v0.0/physics/mujoco.yaml)） | 属于 [suite 版本](suites.md)：300 Hz 步长、显式 Native CCD／MultiCCD 开关、积分器、solver、容差与接触默认值；预处理合入 `scene` 后写入 MJCF。MJWarp 评估使用同一封存 MJCF，没有独立设置 |
| [motrix.yaml](../conf/evaluation/backends/motrix.yaml) | 评估运行设置：运行时原生 solver 选择；共同物理仍从任务读取 |

共同质量、惯量、重力与几何仍由场景定义；物体、桌面与支撑的摩擦系数由场景定义，机器人碰撞几何体的摩擦与执行器归机器人配置（`physics.contact_friction`），其余接触参数对全部碰撞几何体统一取场景值。物体专属的 `solimpfriction` 等参数保留在物体／序列层，覆盖公共默认值。预处理仍使用 `scene.*` 进行显式覆盖，例如 `scene.iterations=30`。

MuJoCo／MJWarp 的参数按“公共默认值 → 场景各层覆盖 → demo 包的封存场景 → task 的装配模型”传递。`prepare-task` 原样保留 demo 场景的求解器选项与名义步长，不接受数值覆盖；各参数的配置来源记录在 demo 的 `scene.json`（`parameter_sources`）。评估只能用 `physics_hz` 改变步长，实际步长见 `run.json.dt_s`。修改公共默认 YAML 只影响重新生成的 demo，不会改变已有 demo 或 task；要采用新数值设置，须重新预处理并准备新的 task。编译参数的核验包含 MuJoCo 版本，避免相同 flags 整数在不同版本中表示不同 CCD 行为。

方法可在自己的训练／规划模型中选择其他积分频率、backend 与重规划周期；不能改写共同评估场景。参考真实时长仍须符合任务约定，部署控制周期须是评估物理步长的整数倍，例如 120 Hz 训练物理／30 Hz 控制可以部署到 300 Hz 评估物理／30 Hz 控制。

## 初始化与初始帧碰撞检查

初始化有四条固定规则，不是配置项，对所有任务和方法相同：

- 物体状态取共同参考的第 0 帧：各自由根的位姿和各物体关节的角度。
- 全部初速度为零。
- 没有 warm-up 或 settling，计分从初始帧开始。
- 机器人初态由方法在 `start.initial_robot` 中逐 episode 提出一次，须具名给出全部关节的位置（pose 关节为世界系位姿，见[布局](#状态与目标的布局)）；它同时是位置与 pose 关节的首个目标，速度关节的首个目标为 0（静止）。
- 有 base 关节的机器人（`semantics.joint_groups.base`，`kind: planar`，如 `base_x`、`base_y`、`base_yaw`）在初态中给出 base 在地面上的位置与朝向，这是方法对机器人初态的选择；物体与环境仍取共同初态。此后 base 由方法按其控制方式控制，每步的 `joint_targets` 须包含 base 关节，方法可以在操作中移动 base：位置控制的 base 取位置目标，配置了 `max_velocity` 与 `max_acceleration` 时，评估在每个物理步按这两个上限把伺服参考移向目标（从初始放置处静止起步）；速度控制的 base 取速度目标（`base_x`、`base_y` 为世界系 m/s，`base_yaw` 为 rad/s）。base 不参与 DR 与观测噪声。带速度伺服的机器人暂时不能运行执行器增益与关节 armature 随机化（UniSim 在 reset 时会把它们写成位置伺服，[unisim#584](https://github.com/unilabsim/unisim/issues/584)），启用这两项的 `sim-dr` 在启动时被拒绝。

穿透阈值是评估设置：[evaluate.yaml](../conf/evaluation/evaluate.yaml) 的 `initialization.max_penetration_m`，默认 `0.02` m（20 mm），所有任务、方法和 seed 共用。它不保存在 task 中；实际值记入 `run.json.initialization`、`resolved_config.yaml` 和评估清单的 entry，并属于评估条件，阈值不同的结果不归入同一组。同一比较组统一固定，不能逐方法调整；`declare-evaluation` 用 `--override initialization.max_penetration_m=...` 声明相同的覆盖。

在初始帧，bench 填入方法提交的机器人关节姿态，保持共同物体与场景初态，先检查关节限位，再通过 MuJoCo `mj_forward` 检查场景中所有启用的碰撞对，包括手与物体、桌面、地面、另一只手和机器人自碰撞。任一接触穿透深度**严格大于**阈值即判失败；相邻部件等由任务模型明确禁用的碰撞对继续遵循模型过滤规则。

超限 episode 在物理推进和首次控制前结束，`reason=initial_collision`，不产生有效物理帧，仍计入 SR／AUC-All 分母。`detail` 列出全部超限 geom 对；`initialization_collision` 结构化保存阈值、双方 body／geom 名、每对最大穿透深度和对应接触位置（世界坐标，m）。信息保存在 `result.json`／`run.json`，传递到逐 seed 指标、汇总 JSON／Markdown 和结果网页。其他初始化错误仍为 `invalid_initialization`。各 backend 共用此 MuJoCo 几何准入检查，运行时各引擎的接触流形仍可能不同。

## Seed 外扰

名义物理是确定性的：没有扰动时，确定性控制器在同一条件下的所有 evaluation seed 产生相同轨迹。为使 seed 之间有少量差异，bench 在 `sim` 与 `sim-dr` 中对每个自由物体施加微小的外力扰动。它是评估设置，与 DR 分开配置，对所有方法相同，位于 [evaluate.yaml](../conf/evaluation/evaluate.yaml) 的 `disturbance`：

| 字段 | 含义 |
| --- | --- |
| `enabled` | `null`（默认）在 `sim`／`sim-dr` 开启，在实验性 `sim2sim` 关闭（暂不支持，显式 `true` 被拒绝）；`false` 关闭 |
| `hold_s` | 分段常值的保持时长（秒），默认 1/30 s，须为物理步长的正整数倍，否则在创建评估世界与声明前报错，不静默取整 |
| `linear_acceleration_std_m_s2`／`angular_acceleration_std_rad_s2` | 每段、每轴独立正态分布的标准差，单位 m/s²／rad/s²；默认 0.1 与 0.3（线加速度约 1% g，角／线比例与 DR 外力脉冲相同） |

物理时间轴按 `hold_s` 分段，从 tick 0 开始。每段起点，按 `task_id`、evaluation seed、物体根 body 名和段号寻址抽取 6 个标准正态数，乘以两个标准差得到世界系线加速度与角加速度；线加速度乘以该物体（含铰接部件）的总质量，角加速度乘以段起点构型下关于组合质心的惯量，得到作用于根 body 质心的世界系力与力矩，在整段内保持。各物体的扰动彼此独立；根固定的物体不受扰动。幅度只缩放同一组抽样，因此不同幅度的条件对同一 task／seed 施加方向相同、大小成比例的扰动。随机流与方法、控制周期、checkpoint、backend、DR 设置及其他 episode 无关；`sim-dr` 的外力脉冲与它在同一物体上叠加。

它与 DR 的 `object_force` 用途不同：外力脉冲稀疏而强（平均约 3 s 一次、每次 1/30 s，线加速度均值约 0.2 g、上限 0.5 g），检验抓握承受冲击与恢复的能力；seed 外扰持续而弱（默认合成线加速度均值约 1.6% g），通常低于抓握的摩擦余量，只使确定性控制器在各 seed 下的轨迹分开，暴露名义物理下恰好走通的脆弱结果，不用于衡量鲁棒性。

关闭与两个标准差均为零是同一条件，解析为 `{"enabled": false}`；开启时解析结果包含全部参数。解析值记入 `run.json.disturbance`、`resolved_config.yaml` 与评估清单 entry，属于评估条件身份，参数不同的结果不归入同一组。`declare-evaluation` 用 `--override disturbance.*=...` 声明与 `evaluate-server` 相同的覆盖。每个 seed 的 `randomization.json` 的 `disturbance` 指向 `disturbance.npz`：受力 body、每段 tick 数、实际施加段的起点 tick、线／角加速度（m/s²、rad/s²）及换算后的世界系力与力矩（N、N·m），只包含该 seed 结束前实际施加的段。

## 共同 DR

DR 参数由 benchmark 独立管理，当前全部放在 [shared.yaml](../conf/evaluation/dr/shared.yaml)，通过 `dr.shared.*` 修改。观测噪声与偏置／时序、摩擦、质量／惯量、CoM、执行器增益、关节 damping／frictionloss／armature 和外力都有共同的物理定义，因此跨 backend 使用同一份参数。

当前为 v2：与自有方法的训练 DR 同一参数化，宽度取训练的一半（log-uniform 项按对数取一半）。可直接测量或可辨识的量（质量、执行器、armature、延迟）用窄范围；与物体相关、无法逐个辨识的量（接触摩擦、CoM、惯量）和随温度、磨损漂移的关节被动摩擦用宽范围；感知误差除逐 tick 白噪声外加每 episode 常值偏置。v1（逐组独立滑动摩擦、无偏置、外力任何时候施加）的结果有另一个 DR hash，不与 v2 同组。

每项直接声明 `enabled` 和实际范围／幅度，没有额外的全局或逐项强度变换。质量 `multiplier_range=[0.95,1.05]` 就表示名义质量的 0.95–1.05 倍；噪声半范围直接使用 m／rad，延迟和持续时间直接使用秒。`dr.enabled=null` 由模式解析，`false` 关闭全部扰动；也可逐项关闭，或将加性幅度设为零、倍率设为 `[1,1]`。`has_nonzero_randomization` 记录是否配置了非零扰动。

各 backend 先核验封存任务的 nominal 质量、惯量、摩擦、关节与执行器参数，再按共同定义施加倍率或有量纲的扰动，并回读实际生效值。相同 task／seed 取得相同扰动样本，与方法无关；不同引擎的接触、积分和求解实现仍可能产生不同物理响应。只有引擎特有、缺乏跨 backend 对应含义的 DR 项才应放入独立 backend 配置；当前没有此类项，因此不保留重复的引擎 DR 文件。Motrix 的评估 DR 仍未启用，共享参数定义不扩大其支持范围。

| 项 | 分布与粒度 | 单位与施加方式 |
| --- | --- | --- |
| `shared.observation_noise` | 每控制 tick、具名手指／物体，uniform；姿态为均匀随机轴与角度 | m／rad；先污染广义状态，再派生全部 body 状态 |
| `shared.observation_lag` | 每 episode、object／wrist／hand 各组 uniform | `range_s` 直接指定秒；连续插值，quaternion SLERP |
| `shared.action_lag` | 每控制 tick 从 `choices_s` 等概率选择 | 默认 0 或约 0.01667 s；向上取整到物理 tick，误差小于一 tick |
| `shared.observation_bias` | 每 episode 一次、具名手指／物体 uniform；姿态为固定随机轴与角度 | m／rad；叠加在白噪声之上，只作用于控制观测。手指编码器零位成对作用：观测为 `q + b`，执行的位置目标为提交目标 − `b`（frame 的 `effective_target` 仍是控制器坐标） |
| `shared.material` | 每 episode、按接触对（`hand_object`、`object_table`）采样有效摩擦；sliding uniform，torsional／rolling log-uniform | 无量纲倍率乘该接触对的名义值（两组名义值的较大者），再换算为 robot = P_ho、object = min(P_ho, P_ot)、table = P_ot，使 MuJoCo 取较大值后两个接触对恰为样本；同组 geom 名义摩擦不一致时报错。table 组包含桌面与全部静态支撑 |
| `shared.object_mass` | 每 episode、每独立物体 uniform 质量倍率，另乘一个独立的 uniform 惯量倍率 | 所有 link 的质量同倍缩放，惯量乘两者之积 |
| `shared.object_com` | 每 episode、每 link、每轴 uniform | m；AABB 全长乘相对范围，再限制绝对上限。启用时评估运行副本把物体 link 编译为非 simple body，名义惯性不变，使惯性系与 body 系重合的 link 也能移动质心 |
| `shared.actuator_gains` | 每 episode、每 actuator，stiffness log-uniform、阻尼比 uniform；pose 伺服的平移、旋转两半各算一个 actuator（地址 `<joint>/translation`、`<joint>/rotation`） | 无量纲倍率；Kd 按 Kp、阻尼比和有效 armature 派生。pose 伺服的四个增益逐 world 写入 UniSim 并读回核对，记在 `effective_physics.npz` 的 `pose_servo_gains`（world × pose 关节 × `kp_t, kd_t, kp_r, kd_r`），不进入 reset 载荷 |
| `shared.joint_damping`／`joint_frictionloss` | 每 episode、每具名 wrist／hand 关节 log-uniform 倍率 | 无量纲；零名义值仍为零 |
| `shared.joint_armature` | 每 episode、每具名 wrist／hand 关节 uniform 倍率 | 无量纲；零名义值仍为零。pose 关节没有 armature，它的对应物是承载它的 body：平移、旋转各抽一个倍率，分别乘该 body 的质量与惯量，伺服的 Kd 按反射惯量的变化重算。pose 关节没有 damping／frictionloss，这两项不作用于它 |
| `shared.object_force` | uniform 无扰动间隔、球面均匀方向；模长为半正态样本，超过 `max_*` 时取 `max_*`（不重抽） | m/s²／rad/s² 转世界系 N／N·m，保持到持续时间结束后清零。`only_when_lifted=true` 时，脉冲开始时物体与桌面或静态支撑有接触则整次跳过 |

噪声与延迟不修改 `physical.*`、终止检查或计分。初始延迟历史保持已验收的初始观测，动作队列保持已验收目标；迟到的旧指令不会覆盖已施加的新指令。外力脉冲作用于任务中的每个自由物体：每个物体有自己的脉冲序列，间隔、方向和模长各自按物体根 body 名寻址采样，与任务中其他物体无关；力作用于该物体根 body 的质心，线加速度按该物体（含铰接部件）的总质量换算，角加速度按脉冲开始时构型的组合惯量换算。不需要也不能选择受力对象；根固定的物体不受外力。`randomization.json` 的每个外力事件记录其 `body`。

`only_when_lifted=true`（默认）时，脉冲只检验抓握承受冲击的能力，不推动静置的物体：脉冲第一个 tick 之前的最后一次求解中，该物体的任一 body（含铰接部件）与静态几何（桌面、固定支撑，即焊接在世界上、不属于机器人或物体的碰撞几何体）有接触，则这次脉冲的力与力矩一起跳过。跳过的脉冲直接丢弃，不推迟，时刻表不变。接触由每个自由物体对每个静态 body 一个 MuJoCo `contact` 传感器（`data=found`）给出，只在有脉冲开始的 tick 读取；`false` 时不注册这些传感器，任何时候都施加。每个外力事件的 `applied` 记录实际是否施加（`null` 表示 episode 在其开始前已结束），`compiled.json.randomization.object_force_gate` 记录开关与传感器。是否施加取决于实际物理状态，因此同一 task／seed 下不同方法实际受到的脉冲可以不同；物体始终不离开桌面的任务在 `sim-dr` 中不受脉冲。seed 外扰不受此开关影响。

随机流按 `task_id`、evaluation seed、扰动项、实体和 tick／事件编号寻址；不依赖方法、控制周期、checkpoint、backend、batch 顺序或其他 episode 的结束。逐 episode 的抽样（质量、惯量、摩擦、质心、执行器增益、关节 damping／frictionloss／armature、观测偏置、观测延迟和外力事件）因此对同一 task 与 seed 的所有方法相同，控制周期不同也是如此；逐控制 tick 的项（观测噪声、动作延迟）按所在物理 tick 寻址。MuJoCo 与 MJWarp 在参数一致时使用相同样本，但物理轨迹可以不同。`resolved_config.yaml` 保存覆盖后的共同实际参数；`run.json` 保存 mode/backend、训练来源、实现、依赖版本、DR hash 与逐 seed 样本身份。`compiled.json` 引用 `effective_physics.npz` 并核验实际 CPU／GPU 执行数组。每个 seed 的 `randomization.json` 引用参数行并记录观测偏置、观测延迟、实际动作交付 tick 和外力事件（含是否实际施加）；受扰动控制观测另存 `controller_observations.jsonl`。

DR 条件 hash 只包含启用且非零的扰动项及其参数。修改关闭项不会拆分比较组；完全关闭与所有扰动为零使用相同 DR hash，mode 仍单独分组。完整请求（含关闭项）保留在 `resolved_config.yaml` 的 `dr.shared` 中。同组来源的 `dr_enabled` 不一致时，组级字段为 null，各来源仍保留原值。

`training_backend` 只描述训练来源，与评估条件分别展示。`evaluate-server` 只接受 Hydra 的 `key=value` 写法，评估引擎由 `backend=` 选择；`motrix` 规范化为 `motrixsim`，UniSim key 为 `motrix`。解析后的配置只有一个 backend 权威字段。

## 本地协议

在线协议版本 `h2r-evaluation-v2`；每条消息为 4-byte 大端长度加 UTF-8 JSON，上限 32 MiB。日志不进入消息流。重复键、非有限 JSON 常量、未知控制字段或错误 tick 被拒绝。服务端使用 `h2r_io.client` 中的实现，客户端也可以直接使用它（`send`、`receive`、`start_request`、`control_ticks`）；该文件只依赖标准库。[hold_pose.py](../examples/clients/hold_pose.py) 是不依赖它的最小示例。

| 消息 | 内容 |
| --- | --- |
| server → `hello` | `protocol`、`task_id`、`demo_id`、`robot_id`、`robot_name`、`hand_sides`、物理步长 `dt_s` 与终点 `end_tick`、机器人关节名称与单位、执行器限幅、物体语义映射 `object`、静态环境 `environment`、可用观测 `observation`、各 episode 的 ID、seed 与派生控制器 seed |
| client → `start` | `task_id`、绑定 `{demo_id, robot_id, method, controller}`、`requirements`：所需 body、是否需要 contact、控制周期 `control_dt_s`，以及逐 episode 的 `initial_robot` 具名位置（pose 关节为位姿） |
| server → `frames` | 逐 episode 的 tick、真实状态（`bodies` 仅含 `requirements.bodies` 声明的 body）或终止信息，批次 `done` |
| client → `step` | `commands[episode_id] = {tick, joint_targets}`，必须恰好覆盖所有仍活动的 episode |
| server → `error` | 拒绝原因；错误时钟／结构不会推进世界 |

hello 不含控制周期：`control_dt_s` 由客户端选择，须是 `hello.dt_s` 的正整数倍；之后每个 `step` 推进这么多物理步（任务终点前的最后一步可更短），并返回新的 frames。`binding.demo_id`、`binding.robot_id` 须与 hello 相同，`method` 是方法身份，`controller` 是自由格式的控制器信息，随 rollout 记入 `run.json.binding`；汇总只按名称读取 checkpoint 身份：路径 `checkpoint`、文件 hash `sha256` 和实际完成的训练进度 `completed_iterations`（或 `iteration`），其他名称（如 `checkpoint_sha256`）不被识别。

`robot_q/dq`、目标和执行器反馈按 `hello.joint_names` 排列，pose 关节占多列（[布局](#状态与目标的布局)）；`object_q/dq` 按 `hello.object.joints` 的语义顺序排列。body 状态为 `[position(3), quaternion(4), linear_velocity(3), angular_velocity(3)]`，quaternion 为 `wxyz`，速度在世界坐标、参考点为 body 原点。frame 只发送客户端在 `requirements.bodies` 中声明的 body（须为 `hello.observation.bodies` 的子集）；客户端必须声明自己读取的全部 body，未声明的 body 不出现在 frame 中。客户端应按具名映射重新排序，再构造自己的特征与策略历史。

位置／速度是积分后的当前 tick；执行器力来自最后一次 solve，`force_solve_tick=tick-1`。初态的力来自初始化 forward，此时 `force_solve_tick` 为 `null`。接触是否可用由评估设置 `contact_sensing.enabled` 决定，并在 `hello.observation.contacts` 中声明；不可用或未请求时 frame 中 `contacts=null`，不可用时请求接触的 start 被明确拒绝，不能将它解释为“没有接触”。

### 真实接触观测

任务允许的接触观测为 `contact_schema="h2r-body-contacts-v1"`、`contact_coverage="robot-all-v1"`，支持 MuJoCo CPU 与 MJWarp GPU：覆盖机器人—物体、机器人—环境、同手内部及双手之间的接触。机器人之间按无重复的无序 body 对配对；每条记录只发布一次，向 body1 累加负力、向 body2 累加正力即可得到逐 body 净接触力。Bench 注入原生 `contact` sensor，`reduce=none`；通过 UniSim 的公开传感器接口读取，不访问其私有 solver，也不重新求解接触。固定子 body 单独配对，避免把子树接触重复计入父 body。

请求接触的客户端收到 `contacts={solve_tick, records}`。每条 record 包含 `body1`、`body2`、`point1_local`、`point2_local`、`force_on_body2_world`：两点为各自 body 在最后求解时刻坐标系中的表面点，单位米；力为作用在 body2 上的世界系力，单位 N。MuJoCo 接触中点按 `±distance/2 * normal` 分为两侧点，再通过求解时 body pose 转为局部点。需要当前世界位置的方法自行使用当前 body pose 转换，不能把求解时世界点直接标记成当前点。接触局部坐标与力的来源均为 tick-1 的最后物理求解，初态为初始化 forward、`solve_tick=null`。

`hello.observation.contact_coverage` 是本次运行实际采集的覆盖：默认 `robot-object-environment`，不包含机器人内部或双手接触；`contact_sensing.include_robot_robot=true` 时为 `robot-all-v1`。需要完整净接触力的客户端必须核验该声明，不能仅看 schema 或将缺失覆盖补零。

评估顶层 `contact_sensing` 的默认值为 `enabled=true`、`include_robot_robot=false`：采集机器人—物体与机器人—环境接触，省略机器人内部和双手之间的配对；`include_robot_robot=true` 恢复完整覆盖，`enabled=false` 跳过接触传感器创建、读取和解析。两项只控制只读的观测采集，不改变物理碰撞检测、接触力求解或 rollout，因此各方法可按需选择，不属于评估条件身份。hello 发布实际可用观测，start 拒绝索取已关闭观测的客户端，run 和 compiled 记录实际开关与覆盖。单独发送 `requirements.contacts=false` 只是不请求传输，不改变统一采集设置。

有效空 `records=[]` 表示声明覆盖内没有接触，`contacts=null` 表示没有请求或不可用。零合力不删除有效接触。每个 body 对最多传 64 条原始接触，额外读取第 65 条作为超限哨兵，超限明确终止并保留原因，不静默截断。具体配对、容量和时序保存在 `compiled.json.contact_observation`；发送的控制观测保存在 `contact_observations.jsonl`，独立于计分 NPZ。不消费接触的客户端以 `requirements.contacts=false` 运行；未实现接触观测的 backend 拒绝启用该采集的配置。

FlashCHORD 仍在方法侧按原生 hand link／object part 聚合、取算术平均接触点和合力方向。Bench 不计算 FlashCHORD 的固定槽或策略特征。

每个物理 tick 都读取 qpos/qvel/time 并检查时钟与有限值；body 状态只在记录网格 tick 和控制 tick 读取，执行器力与接触只在控制 tick 读取。MuJoCo 路径使用独立的 kinematic data，从 UniSim 当前实际 qpos/qvel 更新 body 传感器，避免原生 CPU bridge 缓存落后一物理 tick；不调用动力学 forward，不改变 solver／warmstart 或最后一次求解的力。MJWarp 初始化通过公开 mask reset 的 `full_refresh=True` 发布初态接触；qpos/qvel/time 始终读取实际 GPU tensor。每步先缓存求解时的接触传感器，再读取积分后的 body 状态，避免其 frame-sensor 刷新改写接触局部坐标的依据；同一 tick 重复读取复用该缓存。run 保存 `body_state_timing=post_integration`；缺少该标记的 MuJoCo 记录不能确认时间对齐，scorer 标记记录无效并保留失败分母。

接触解析对 body pose、局部点与世界力执行批量变换。MJWarp 在 GPU 检查全部接触槽（包括未激活槽）的有限值与容量哨兵，只传回有效记录、校验状态和求解时 pose；积分后 body 状态单独读取，不重复传输整块接触数组。筛选保持 body 对／world／槽位顺序，保留零力的有效接触；采样频率、覆盖、求解时序和物理碰撞不变。

## 输出与范围

| 输出 | 用途 |
| --- | --- |
| `run.json` | `task_id` 与 task 路径、start 上报的 `binding`、物理步长 `dt_s`、方法声明的 `control_ticks`、`end_tick`、初始化准入规则 `initialization`、seed 外扰 `disturbance`、记录网格、mode／backend／DR 身份、`training_seed`、`num_trajectories`、预定评估 seed 列表、每 seed 结果、backend 版本、原生 backend 配置 hash、手腕 frame、状态时序、可选 metric_spec_id 及批次耗时：总耗时 `elapsed_s`、控制器等待 `controller_wait_s` 及其 start 前与控制步部分（`controller_start_wait_s`、`controller_step_wait_s`）、已接受的控制步数 `control_steps`、推进的物理 tick `physics_ticks`、物理与记录耗时 `physics_and_recording_s` |
| `resolved_config.yaml` | Hydra 解析后的执行配置，包含 `physics_hz`、`initialization`、`disturbance`、DR、实际评估 seeds 和输出位置 |
| `compiled.json`、`runtime.xml`、可选 `materialized.xml`／`collision_meshes/` | 实际模型参数、UniSim import report 或 native physics 审计、传感器配置或编译凸包 |
| `events.jsonl` | 初始化请求与已接受的逐控制事件 |
| `seed-N/physical.jsonl` | 记录网格上逐帧刷新的计分状态，进程异常后仍可读取有效前缀 |
| `seed-N/physical.npz` | 封存的计分数组：`tick`、`physics_time_s`、`robot_q`（位置布局）、`object_q`、`object_<part>_pose`（位置＋`wxyz`）、`wrist_<side>_pose_wxyz` |
| `seed-N/finger_contact_forces.npz` | 计分用的逐求解步手指接触力（MuJoCo／MJWarp）：`solve_tick`、`normal_force_n[区间数, 手指数]`、`regions`、`target_bodies`、`dt_s`、`error`，见[手指接触力](#手指接触力) |
| `seed-N/result.json` | 原因（含 `target_end`、`object_deviation` 等）、`last_valid_tick`（最后通过检查的物理 tick）、`last_recorded_tick`（最后记录的网格 tick）、结束 tick、覆盖率、完整时域标记和耗时 |

记录格式为 `h2r-rollout-v2`：所有方法使用 `evaluate.yaml` 的同一 `record_hz`（默认 30 Hz），在 tick `0, stride, …, end_tick` 上记录，`run.json` 保存 `record_hz` 与 `record_stride_ticks`。网格须包含任务终点，与方法控制频率无关；metric spec 的计分网格必须是其子集，因此以后更换为更高或不整除的计分频率需要重新执行物理。提交的控制保存在 `events.jsonl`，动作延迟和外力事件保存在 `randomization.json`，seed 外扰保存在同目录的 `disturbance.npz`；速度、执行器力和有效目标不写入物理记录。手腕位姿在每个记录 tick 对所有 episode 批量换算。

`complete=true` 只表示到达共同任务终点。失败 seed 始终留在 `run.json`，SR 汇总以预定轨迹集合为分母；AUC 同时报告全部轨迹与通过 SR 的轨迹两个均值，其他质量均值只统计通过 SR 的轨迹。不能将短前缀作为完整任务成绩。控制器目录中的 observation／raw action 仅用于方法诊断，物理结果以 bench 记录为准。

socket 使用 AF_UNIX，路径应短于 108 bytes，服务拒绝覆盖已有 socket。默认连接及每条消息超时为 120 s，服务端用 `timeout_s=`、客户端用 `--timeout-s` 调整；等待不推进物理时间。

### 手指接触力

每个 MuJoCo／MJWarp rollout 为接触指标（CCR、接触力波动、覆盖率与抓握力）记录 bench 自己的手指接触力，与方法的接触观测分开：控制器是否请求接触、`contact_sensing` 如何设置、控制周期多长，都不改变这份记录，也不把它发给控制器。

- 手指区域与目标 body 取自 metric spec 的 `contact`；不带规格运行时从 task 按同一规则解析（[手指划分](../conf/evaluation/hands/sharpa_wave/fingers.yaml)与 task 的 `scoring_parts`）。没有手指划分的手型和 CPU backend 不记录。
- 每个（手指 collision body，目标 body）对有一个精确 body 的接触传感器（`reduce="none"`，容量与接触观测相同，另有一个溢出哨兵槽）。读取每个有效槽在接触坐标系中的法向分量，取正部分，先按接触相加，再按手指相加。MJWarp 在设备上完成按手指的归约，只传回 `[world, 手指]` 的力。
- 每个积分的物理区间一行，读取该步求解的传感器值（与接触观测相同的“上一次求解”时刻）；初始化时的 forward 不是区间，不记录。完整 episode 的 `solve_tick` 为 `0 … end_tick − 1`；提前结束的 episode 保存已观测的前缀。
- 非有限值或传感器容量溢出只使记录失效：`run.json.finger_contact_forces.error` 与 npz 的 `error` 写明原因，rollout 与其他指标照常进行。
- 文件在 episode 结束时经临时文件原子替换写入；`run.json.finger_contact_forces` 记录格式 `h2r-finger-contact-forces-v1`、物理步长、手指区域（含 body）、目标部件与 body 及传感器对。

已用命令重放核对：MuJoCo 上控制周期为 1、5、10 个物理步，以及请求或不请求接触时，力记录逐位相同；MJWarp 的差异与同一配置重复运行的差异相同（该 backend 本身不逐位确定）。

## 具名多物体任务

各数据集的 demo 包经同一 `prepare-task` 和计分入口消费。物体绑定由加载器从 demo 给出，并随 `hello.object` 发布：`roots` 映射具名自由根的 body／joint，各根的起始位姿取参考首帧；`parts` 保留全部跟踪 body，`scoring_parts` 只选择计分目标。`joints` 可以为空，或绑定有限 hinge 及其 `reference_joint_keys`。

上下文物体保留动力学、观察与记录，但不稀释目标的等权 ADD。零关节的 articulation 指标为 `not_applicable`，不制造假铰链。参考频率和均匀终点策略进入 metric protocol 身份；SR、AUC-All／AUC-SR、提前失败覆盖及 jerk 公式不变。参考、控制、计分和物理时钟独立校验，不静默改动终点。

## 静态环境描述

`hello.object` 的 `roots/parts/joints` 只绑定交互物体，`object.scoring_parts` 保持显式计分选择。demo 场景的 `environment` 经 `hello.environment` 传递固定世界几何及接触角色（`table` 或 `environment`）；从 suite v0.1 起，场景统一平移到桌面顶面 0.75 m，并带一个 z=0 的地面平面 `floor`（`shape: plane`，角色 `environment`）。它不进入 `object_q/dq`、动态 body 目标或计分分母。环境资源随 demo 场景保存，物理碰撞始终保留。

启用接触观测时，robot–environment 接触增加 `environment_id`，仍使用相同的局部接触点与世界力约定。world 上的多个 primitive 通过具名 geom 分别选择，固定 mesh 使用其独立 body；不会将所有静态接触合并成桌面。

## 标准范围

默认评估包括方法内自报的 `method-sim` 和 MuJoCo／MJWarp 上的 `sim`。需要共同 DR 时显式选择 `sim-dr`。`sim2sim`（MotrixSim）是实验性路径，不纳入标准评估；其接口、已知缺口与安装方式见[实验性 sim2sim backend](dev/sim2sim.md)。

支持声明覆盖物理执行和观测语义，不覆盖逐位确定性：MJWarp 在接触闭环中会放大首步的微小数值差异，固定 seed 的完整轨迹不保证逐位重现。Sharpa Wave 以外的手型不在当前验证范围内。pose 关节（`vw_free_sharpa_wave`）已在 MuJoCo 与 MJWarp 的 `sim`、`sim-dr` 上跑通完整评估链路；`sim2sim` 不支持。
