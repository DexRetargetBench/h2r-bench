# 共同机器人

Bench 持有下列机器人的自包含资产与名义物理参数，加载不依赖外部方法 checkout。一个机器人是一种臂搭载一种手型；关节分为 base、body、各手的臂与手指四类（见[关节分组与控制方式](#关节分组与控制方式)）。标量关节各对应一个执行器（位置伺服，或 base 的速度伺服）；`vw_free` 的腕是一个 free joint，没有执行器，由 UniSim 的浮动根位姿伺服驱动。臂可以是虚拟腕（当前只有 `vw_free`，每手一个 free joint；此前每手六个标量关节的 `vw_xyz` 已移除，见 git 历史），schema 也支持带躯干与移动 base 的真实双臂，当前版本没有这样的机器人。机器人包是一个机器人中参与任务的那几只手，或者整个机器人（见 `hand_selection`）。

Python 入口集中于 [robots/model.py](../src/h2r_bench/robots/model.py)（准备、加载、模型信息与关节目标）和 [robots/assembly.py](../src/h2r_bench/robots/assembly.py)（装入基础场景）。机器人属于 [suite 版本](suites.md)：配置与模型文件（MJCF、URDF）在 `suites/<version>/robot/`，每个模型是一个以机器人名命名的目录（如 `vw_free_sharpa_wave`：`vw` 为虚拟腕，`free` 表示腕部自由浮动）；网格与来源、许可记录在各版本共用的 `suites/_meshes/<name>/`。

| Hydra `robot` 选择 | 版本 | 臂 | 手型 | `base` 关节 | `body`（躯干）关节 | 每手 `arm` 关节 | 每手 `fingers` 关节 | 包与控制维度 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `vw_free_sharpa_wave`（默认） | v0.1 | `vw_free` | `sharpa_wave` | 0 | 0 | 1（free joint，`control: pose`） | 22 | 只有双手包；46 个关节，位置 58 列、速度 56 列 |

手型只有 Sharpa Wave。v0.0 的 `vw_xyz_sharpa_wave`（六关节虚拟腕）只能在 tag `suite/v0.0` 上使用。Wuji1 REGRIND 与 XYHand 暂时停用：它们的配置和资产不随仓库分发，重新启用前需先让各自的单手 URDF 与双手模型一致（单手 URDF 的关节命名或底座位置与由双手模型取出的单手 MJCF 不同）。

不同的臂、手型或手集合分别定义机器人能力，不能因为腕部默认增益相同就放入同一物理比较组。

## 机器人配置与手的选择

每个版本中每个机器人只有一份配置 `suites/<version>/robot/<name>.yaml`，描述完整的双手：`name`、`hand_selection`、可选的 `base` 与 `body`、`physics`，以及 `hands` 下左右手各自的 `wrist_body`、固定局部 `wrist_frame_in_body`（xyz＋wxyz）、`arm` 与 `fingers`。同一版本内，机器人名、配置文件名和模型目录名三者相同；臂与手型取自模型目录的 `manifest.yaml`，它还在顶层给出整机 MJCF（`mjcf`）、整机 URDF（`urdf`）和每只手的 URDF（`hand_urdfs`，臂手一体的机器人为空）。

`hand_selection`：`by_task`（包只保留 task 用到的手；不写时取此值）或 `all`（包始终含全部的手，task 的手只决定参与与计分）。v0.1 的机器人都是 `all`；有 `base` 或 `body` 的机器人必须是 `all`。

### 关节分组与控制方式

关节按两个维度描述。一是位置：每个关节恰好属于一组。

| 组 | 含义 | 例子 |
| --- | --- | --- |
| `base`（可选） | 机器人整体与世界的连接，带 `kind` | 移动底盘的 `base_x`、`base_y`、`base_yaw` |
| `body`（可选） | base 之后、不专属某一只手的关节 | 双臂机器人的躯干关节 |
| `hands.<side>.arm` | 这只手独有的、到 `wrist_body` 为止的串联关节 | 虚拟腕的 x、y、z、roll、pitch、yaw，或一个 free joint；真实机械臂的各关节 |
| `hands.<side>.fingers` | `wrist_body` 之下的全部关节，都是 hinge | Wave 的 22 个手指关节 |

二是控制方式：每组的 `control` 说明方法怎样驱动它。它属于机器人能力，与分组一样不可覆盖。下例是一个带移动底盘与躯干的双臂机器人（示意，当前版本没有这样的机器人）：

```yaml
base:
  kind: planar
  joints: [base_x, base_y, base_yaw]
  control: position
  max_velocity: [1.0, 1.0, 1.0]       # 可选，m/s 或 rad/s
  max_acceleration: [1.0, 1.0, 1.0]   # 可选，m/s² 或 rad/s²
body:
  joints: [torso_joint_1, torso_joint_2]
  control: position
hands:
  left:
    wrist_body: left_hand_C_MC
    wrist_frame_in_body: [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    arm: {joints: [left_arm_joint_1, ..., left_arm_joint_7], control: position}
    fingers: {joints: [left_thumb_CMC_FE, ...], control: position}
```

规则：

- 每只手从世界到 `wrist_body` 的链依次是 `base` 的关节、`body` 中位于这条链上的关节（按 `body` 中的顺序）和这只手的 `arm`。不在任何腕链上的 `body` 关节（如人形机器人的腿）允许存在，但不能位于手的腕部子树内。
- `base.kind: planar` 是地面上的移动底盘：slide 的轴在零位时水平，hinge 的轴竖直。方法在初态中给出 base 的放置，之后在每步目标中控制它（见[评估协议](evaluation-protocol.md#初始化与初始帧碰撞检查)）。虚拟腕没有 `base` 与 `body`，每只手的 `arm` 直接从世界出发。
- `control: position` 是具名关节位置目标，每个关节须有一个单位 gear 的位置伺服（MJCF `<position>`）。位置控制的 `base` 可以为每个关节给出 `max_velocity` 与 `max_acceleration`（必须同时给出）：评估在每个物理步把伺服的参考按这两个上限移向方法的目标，从初始放置处静止起步，像底盘控制器那样加速、匀速并在目标处停下。
- `control: velocity` 是具名关节速度目标（m/s、rad/s），每个关节须有一个单位 gear 的速度伺服（MJCF `<velocity>`，`kv` 为增益）。目前只对 `base` 实现：planar base 的 `base_x`、`base_y` 是世界系速度，`base_yaw` 是绕竖直轴的转速。
- `control: pose` 是一只手腕部在世界系的目标位姿 `[x, y, z, qw, qx, qy, qz]`，只用于某只手的 `arm`：这组恰好是一个 free joint，它所在的 body 没有几何、只有自身质量与惯量，关节没有执行器、阻尼、干摩擦和 armature，`wrist_body` 与它固连且坐标系重合，所以 free joint 的位置就是腕部位姿。驱动它的是 UniSim 的浮动根位姿伺服，参数在 `physics.pose_servo`（见[物理与控制语义](#物理与控制语义)）。
- schema 中另有 `kind: floating`（经 free joint 连到世界、靠接触移动的根，如人形机器人）以及 `control: none`。bench 尚未实现它们，配置中出现时被拒绝。

`semantics.json` 与配置同构：`joint_groups` 含 `base`、`body`（只含有的组），`hands.<side>` 含 `arm` 与 `fingers`。`h2r_io.joint_roles(semantics)` 按 `joint_names` 的顺序给出每个关节的 `group`、`side` 与 `control`。`joint_units` 中标量关节为 `m` 或 `rad`，pose 关节为 `pose_wxyz`；`h2r_io.joint_layout(semantics)` 给出每个关节在位置布局（7 列：x, y, z, qw, qx, qy, qz）与速度布局（6 列：腕部原点的世界系线速度、手坐标系角速度）中的列，状态、目标与记录都按这两种布局排列（[评估协议](evaluation-protocol.md#状态与目标的布局)）。有 pose 关节的机器人另有 `pose_servos`：每个 pose 关节的 body 与四个增益 `kp_translation`、`kd_translation`、`kp_rotation`、`kd_rotation`。

`prepare-robot` 的顶层 `hands` 是 task 用到的手：`[left]`、`[right]` 或 `[left, right]`（默认）。书写顺序不影响结果；空列表、重复项和机器人没有的名称被拒绝。`hand_selection: all` 的机器人无论 `hands` 如何都打包全部的手，因此只有一种包。

`by_task` 机器人的三种包都从同一个双手 MJCF 取出（当前没有受支持的版本含 `by_task` 机器人；v0.0 的虚拟腕是）。单手包删去另一只手的 body 子树、执行器、接触排除项和不再使用的 mesh，两只手共用的 body（Sharpa 的 `base_root`）保留。保留下来的关节、执行器和 body 沿用双手模型的名称与相对顺序，编译后的 body、geom 和关节参数与双手包中同名项相同；由 `dampratio` 换算的 `kv` 在较小的模型中重新计算，只可能有末位舍入差别。同一机器人的左手包与右手包的关节合起来就是双手包的关节。

包内只带所选手的 mesh 和 URDF：单手包的 `urdf` 就是该手的 URDF，双手包另带两只手各自的 URDF。

装配任务时，机器人包的手集合必须包含 demo 的 `task.hand_sides`，缺少一只手会被拒绝；多出的手（整机包）由方法控制，评估不记录、不计分它的腕部与手指指标。

## 准备与覆盖

先按 [README](../README.md#install) 安装 bench 环境，以下命令使用同一解释器。

```bash
uv run --no-sync h2r-bench prepare-robot suite_version=v0.1
uv run --no-sync h2r-bench prepare-robot suite_version=v0.1 robot=vw_free_sharpa_wave
uv run --no-sync h2r-bench prepare-robot suite_version=v0.1 --cfg job --resolve
uv run --no-sync h2r-bench prepare-robot suite_version=v0.1 \
  robot=vw_free_sharpa_wave \
  robot.physics.pose_servo.translation.kp=400 \
  robot.physics.finger_joints.max_torque_nm=0.5
```

入口使用 [prepare_robot.yaml](../conf/prepare_robot.yaml)，`suite_version` 必须显式给出（缺少时报错并列出可用版本）；`robot` 配置组取自该版本的 `robot/` 目录（如 [v0.1](../suites/v0.1/robot)）。v0.0 的机器人配置是分组之前的格式，当前代码不读取（见 [suite 版本](suites.md)）。入口只接受 `suite_version`、`robot`、`hands` 和 `output_root`。源模型与网格不改写。配置顺序为源资产、robot 组默认值、显式实验配置、命令行；Python 不另设增益默认值。配置文件名、组选项与 `robot.name` 一致。关节分组、控制方式、每只手的定义和执行器覆盖分组的成员固定，只有 `physics` 的数值可覆盖；未知字段、被改动的分组或分组成员会被拒绝。

构建时从所选手的 MJCF 读取全部受控关节、类型、单位、关节／执行器顺序及 body 名称，并在模型上核对[关节分组](#关节分组与控制方式)：各组合起来恰好是模型的全部关节；每只手的腕链按上述顺序，slide 与 hinge 均可；`fingers` 恰好是 `wrist_body` 之下的全部关节且都是 hinge，供 `finger_joints` 物理覆盖使用；`planar` base 的轴方向；每个标量关节对应一个与其控制方式相符的伺服；pose 关节满足上文的结构，模型中的 free joint 恰好是 pose 关节，执行器数等于标量关节数。`position_actuator_overrides` 的每个分组用 `joints` 列出所含 `base`、`body` 或 `arm` 中的位置伺服（两只手的，单手包只取所选手），各组互不重叠。

需要共同实验 YAML 时，可在自选目录放置 `experiment.yaml`，使用 Hydra 的 `--config-dir /path/to/configs --config-name experiment`：

```yaml
defaults:
  - prepare_robot
  - _self_

robot:
  physics:
    finger_joints:
      max_torque_nm: 0.5
```

命令打印包目录 `<output_root>/<name>-<hands>/<key>/`，默认 `output_root` 为 `runs/preprocess/robots`。`<hands>` 是按左、右顺序以 `-` 连接的手，即 `left`、`right` 或 `left-right`；`<key>` 是配方 hash 的前 12 位，配方包括机器人配置（含物理覆盖）、所选手、模型目录的 `manifest.yaml`、构建实现和 MuJoCo 版本；不含版本号，内容相同的机器人在不同 suite 版本中得到同一个包和同一个 `robot_id`。同一配方再次运行时核验并直接返回已有目录；物理覆盖不同则在同一 `<name>-<hands>/` 下生成另一个目录。已有目录未通过文件核验时命令报错，不覆盖也不重建。源资产和其他包不会被修改。Hydra 运行日志写在 `<output_root>/hydra/` 下。

包为 `h2r-robot-v2` 格式，文件清单、`robot.json` 字段和各文件用途见[格式规格](formats.md#robot)；包的身份是 `robot_id`，目录名只用于查找已有包。`assets/` 分为 `<arm>_<hand>/`（所选手的 URDF 与模型目录的 `manifest.yaml`）和 `<hand>/`（所选手的 mesh、来源与许可文件，取自 `suites/_meshes/<hand>/`）；URDF 中的 mesh 引用改写为包内的 `../<hand>/`。`manifest.yaml` 记录完整源模型，不是包的文件清单。

`h2r_io.load_robot(path)` 核验全部文件后返回包对象，字段见[加载器](formats.md#加载器-h2r_io)。`robots.model.load_robot(path, suite_version)` 在同样的核验后返回 `(config, semantics, compiled)`，分别对应包内保存的机器人配置、生成的模型信息和编译参数，并按该版本的同名配置校验其字段和每只手的定义。`semantics` 的关节／执行器顺序由模型生成，配置不重复填写；`semantics.arm` 与 `semantics.hand` 给出臂与手型，`joint_groups` 含 `base` 与 `body`（若有）；`semantics.hands` 只含所选手，保存经模型核验的腕部测量坐标系、`arm` 与 `fingers`，供共同的加速度与 jerk 测量。手指到 body 的划分不在包内，按手型写在评估配置 `conf/evaluation/hands/<hand>/fingers.yaml`，搭载同一手型的各机器人、各 suite 版本共用（评估拿到封存的 task，不知道它来自哪个版本；版本若改了手模型的 body 名称，须换一个手型名）：每只手除腕部（手掌）body 外的全部 body 都恰好属于一根手指，包括没有碰撞几何的固定指端 body；`prepare-robot` 与 `prepare-metrics` 在编译模型上核对存在性、所属侧、互不重叠与完整覆盖，供[接触抖动率](evaluation-metrics.md#接触指标ccr接触力波动接触覆盖率与抓握力)测量。修改划分不改变机器人包和 `robot_id`，但会改变新准备的 metric spec。手部关键点同样不在包内，按手型写在 `conf/evaluation/hands/<hand>/keypoints.yaml`：每根手指从指根到指尖列出 body，腕部测量坐标系固定为每只手的第一个关键点、不必列出；`prepare-metrics` 在 task 模型上核对这些 body 存在、位于该手腕部之下且不重复，供[手部关键点 jerk](evaluation-metrics.md)测量。控制与场景核验消费 `semantics`。安装 wheel 包含 Hydra 配置和全部 suite 版本（含共用 mesh）；可在源码目录外运行。

URDF 是源资产，用于方法侧运动学读取，不能替代 MJCF 动力学，也不反映 `physics` 覆盖。

## 查看与拖动关节

`view-robot` 在 Viser 中显示一个机器人包，每个标量关节一个滑条；pose 关节在场景中它的 body 处有一个三维拖动手柄（箭头平移、圆环旋转），直接设置腕部的世界系位姿，不经过角度坐标，因此没有万向节锁，当前位置与四元数显示在对应手的 arm 栏。拖动后只做运动学更新，不推进物理。需要 `mujoco`、`viser` extras。

```bash
uv run --no-sync h2r-bench view-robot --suite-version v0.1             # 该版本的默认机器人，临时准备
uv run --no-sync h2r-bench view-robot --suite-version v0.1 --robot vw_free_sharpa_wave
uv run --no-sync h2r-bench view-robot --package /path/to/robot-or-task --port 11112
```

`--package` 接受机器人包或 task 目录（显示 task 内的机器人包）。二者必须给出其一：`--suite-version` 按该版本的配置在临时目录准备机器人包（`--robot`、`--hands` 只用于这种情形），读入后即删除。滑条先列 base 与 body，再按每只手的臂关节和手指关节分组，范围取关节限位（无限位的 hinge 取 ±180°，slide 取 ±1 m）；slide 以 m、hinge 以度显示。初始位姿是各关节零位（裁剪到限位内），pose 关节取模型零位。显示项可切换视觉几何、碰撞几何（半透明红色）、腕部测量坐标系、关节轴（左手蓝、右手橙）以及 pose 关节的拖动手柄。

勾选 `Simulate` 后，滑条与手柄改为伺服目标：只含机器人本身（不含场景，保留其重力补偿）的模型在纯 MuJoCo 中以 300 Hz、`implicitfast` 实时推进，标量关节由模型里的伺服跟随滑条，pose 关节按[评估协议](evaluation-protocol.md#执行器)的位姿伺服控制律跟随手柄，可以直观看到伺服的软硬与阻尼。它不是评估：评估在 task 场景中经 UniSim 运行。取消勾选时机器人停在物理推进到的位置，滑条与手柄随之更新。

## 物理与控制语义

- `vw_free_sharpa_wave` 的 `pose_servo`：平移 `kp=300 N/m`、`mass=2.0 kg`，旋转 `kp=20 N·m/rad`、`inertia=0.20 kg·m²`，两半均为 `dampratio=1`；腕部无力／力矩限幅。刚度与阻尼比沿用已移除的六关节虚拟腕 `vw_xyz` 的 F1 设置；`mass` 与 `inertia` 写进承载 free joint 的 body，不含手本身。计入手的质量／惯量后，零位单轴估算的自然频率约为 1.5 Hz；这是局部近似，不是实机标定。每只手的 `kd = 2·dampratio·√(kp·M̄)`，`M̄` 取 free joint 平移三轴（手与 carriage 的总质量）或旋转三轴在零位的反射惯量均值，因此是各向同性的标量；左手 62.433 N·s/m、4.071 N·m·s/rad，各轴实际阻尼比 0.992–1.014（记在 `compiled.json` 该关节的 `damping_ratio`）。伺服由 UniSim 计算，P 与 D 都是显式的。新构建的机器人包使用当前默认值，已有封存包继续使用其记录的参数。控制律见[评估协议](evaluation-protocol.md#执行器)。
- 手指 `finger_joints` 默认全部为 `null`，保留源动力学。显式 `0` 可清零 `kv`、`dampratio`、被动阻尼、关节摩擦和 armature；`kp` 与 `max_torque_nm` 必须为正数。只改 `kp` 或被动参数时，保留源编译后的有效 `kv`。`kv` 与 `dampratio` 互斥。MuJoCo 4 按耦合惯量换算 `dampratio`，源模型以 `dampratio` 给出的手指 `kv` 因此随 carriage 的质量与惯量变化。
- `actuator_ctrl_limited=false` 关闭目标裁剪，机械限位与源手指力矩限制仍生效。`max_torque_nm` 同时覆盖包内全部手指的 actuator 和 joint actuator-force 限幅，不影响腕部；位姿伺服没有力／力矩限幅。
- 源机器人 body 的 `gravcomp=1` 保留。`actgravcomp` 只选择已有重力补偿是否经过 actuator force 路径；为 `true` 时受关节总 actuator-force 限幅约束。它不打开物体重力补偿。
- `contact_friction` 是机器人碰撞 geom 的接触摩擦 `[sliding, torsional, rolling]`，默认 `[2.0, 0.01, 0.0002]`，写入包内 `robot.xml` 的每个碰撞 geom。物体、桌面与支撑的摩擦属于场景（默认 `[1.0, 0.01, 0.0002]`）；MuJoCo 对接触取双方较大值，因此手-物、手-桌为 2.0，物-桌、物-物为 1.0。Sharpa 官方模型未给指尖摩擦（即 MuJoCo 默认 1.0）。两处都取灵巧手实机项目惯例与材料典型值的 2 倍：按典型值（手 1.0、物体与桌面 0.5）时，跟踪抓起与握持接近摩擦门槛。有实机后以斜面滑动测试校准。
- 默认碰撞 hull 最多 64 个顶点，源 mesh 和视觉顶点保持不变。简化作用于机器人全部参与碰撞的 mesh：手、手臂与躯干都包括，源模型给出凸分解时逐个凸体简化。`collision_mesh_simplification.enabled=false` 保留源碰撞 hull，碰撞仍开启。

关节顺序和执行器顺序分别从包内模型读取，不能假设两者相同，也不能假设不同手型的左右手排列相同。`set_joint_targets(model, data, semantics, targets)` 接收包内全部关节的具名最终目标，按名称映射到 `data.ctrl`（pose 关节没有执行器，含 pose 关节的机器人被拒绝）；每个目标按该关节的控制方式解释，位置关节为位置（slide 为 m，hinge 为 rad），速度关节为速度（m/s、rad/s）。MuJoCo 在每个物理步计算伺服。`compiled.json` 中每个关节的 `kp` 是位置刚度（速度伺服为 0），`kv` 是速度增益。方法负责残差、归一化、滤波与位姿转换，不在控制循环中修改物理参数。

各手型的腕部名称、固定偏移和左右手镜像约定不同，均以包内模型的关节轴、body 层级和局部变换为准；编译摘要记录这些物理信息。指尖 marker 与承载碰撞几何的 body 也应从对应资产识别，不能套用另一手型的命名。

配置和生成的模型信息只包含腕部测量坐标系和关节归属，不提供掌面、指尖或指尖接触 body 等跟踪抽象；物理 frame 和碰撞几何完整保留在资产与编译摘要中。方法选择自己的跟踪点并负责 MANO 标定与 IK；若共同观测或指标需要指定跟踪点、接触区域，应在对应共同协议中定义。

## 与基础场景组合

```bash
uv run --no-sync h2r-bench prepare-task \
  --demo /path/to/demo --robot /path/to/prepared/robot \
  --output runs/preprocess/tasks/box-sharpa
```

`prepare-task` 调用 [evaluation/task.py](../src/h2r_bench/evaluation/task.py) 的 `prepare_task(demo, robot, output, embed=True)`：核对手集合与 demo 准入结果，把两个包复制为 `output/demo`、`output/robot`，装配场景并封存为独立任务包，拒绝覆盖已有目录。Python 调用可用 `embed=False` 改为不复制、按相对路径引用两个包。任务包格式和两种摆放见[格式规格](formats.md#task)。

装配由 `assemble_scene(demo, robot, output, demo_reference, robot_reference)` 完成。它接收 `h2r_io` 读出的 demo 和机器人包，在已有的 `output` 目录写出 `scene.xml` 和 `compiled.json`，自身不复制资源：`scene.xml` 中每个资源路径都以两个相对引用之一开头，demo 和机器人包须已能从 `output` 经这两个引用访问。

物体、桌面、求解器与时钟来自基础场景；公共接触配置显式覆盖机器人的碰撞 geom（condim、solref、solimp、margin、gap），其优先级高于源 pad 的接触设置。摩擦是机器人包自身的 `contact_friction`，装配时保留，不被场景摩擦覆盖。碰撞掩码和自碰撞排除保留。

装配前后分别核对机器人参数，并重新加载导出的 XML 核对最终机器人与基础场景。XML 序列化可能舍入数值或遗漏 `maxhullvert`；导出补回 hull 设置和两侧源文件中显式给出的惯量，并原样保留基础场景 option，避免改变时钟。其余浮点参数核验容差为相对 `2e-5`、绝对 `1e-9`。

保留的 `reference_initial` keyframe 对应物体参考初态与机器人零关节位置，只用于模型检查，不是任务的可行抓取初始化。`evaluate-server` 验收方法提出的机器人初态并执行 rollout；协议与计分见[共同评估](evaluation.md)。

`tests/robots` 在 MuJoCo 4.0.1 下覆盖 v0.1 的机器人：资产编译、物理覆盖、手的选择，以及与合成 ARCTIC 基础场景的装配；只有标量关节的机器人另做短位置控制检查，pose 关节的结构核对、伺服参数与查看器见 `tests/robots/test_pose_wrist.py`，其评估链路见 `tests/evaluation`。不声明外部方法适配或长训练效果。

## 资产来源与物理依据

- [Sharpa Wave](../suites/_meshes/sharpa_wave/IMPORT.md)：保留官方描述的来源、Apache-2.0 许可和源快照中的局部修正；沿用源手指动力学。

每个模型目录的 `manifest.yaml`（schema 4）在顶层给出 `arm`、`hand` 以及 `mjcf`、`urdf` 和 `hand_urdfs` 三类模型入口；`files_sha256` 记录本目录模型文件的校验和，`shared_files_sha256` 按相对 `suites/_meshes/` 的路径记录它用到的每个共用文件（mesh 与手的来源、许可记录）。模型文件以固定深度的相对路径 `../../../_meshes/<hand>/...` 引用 mesh，源文件可直接在 MuJoCo 中打开。`prepare-robot` 构建前逐项核对，只复制清单列出的共用文件。`_meshes/` 只增不改：内容变了的 mesh 以新文件名加入，原地修改会使引用它的版本在核对时报错。来源文档中的上游 profile、计数和库存摘要属于源记录，不冒充本子集的交付清单。

## 各机器人约定

配置不携带方法的跟踪点、MANO 标定或 IK 设置；共同观测与指标需要的点位由其协议定义。下列名称与偏移取自各机器人的整机模型，单手包相同。

### `vw_free_sharpa_wave`

模型由 `scripts/robots/derive_vw_free.py` 从已移除的 `vw_xyz_sharpa_wave` 一次性派生，结果入库（脚本与源模型在 git 历史中，最后见于提交 `cb1c94d`）：每只手去掉六个腕关节、十二个腕部伺服、`base_root` 与 `<side>_root_1..5`；新 body `<side>_wrist_carriage` 是世界的直接子体，位于该手原来的零位（左手 `[0, -0.15, 0]`、右手 `[0, 0.15, 0]`），带 free joint `<side>_wrist_joint`、重力补偿、没有几何，只有原点处的惯量（`prepare-robot` 写入 `pose_servo` 的质量与惯量）；`<side>_hand_C_MC` 零偏移地固连在 carriage 下。手的 body、惯量、手指关节与伺服、几何与接触排除保持派生前的模型。

关节按完整左手、完整右手排列，每只手先是腕部 free joint，再是 22 个手指关节；执行器只有 44 个手指伺服。腕部测量坐标系是 `<side>_hand_C_MC` 的 body 坐标系，与 carriage 重合。指尖 `*_fingertip` marker 没有碰撞几何，distal mesh 与 pad 位于对应 `*_DP` body。

三份 URDF 把每个 free 腕展开为三个平移加三个串联转动关节，只是同一位姿空间的运动学展开，关节值 (x, y, z, a, b, c) 对应位置 `零位 + (x, y, z)`、姿态 `Rx(a)·Ry(b)·Rz(c)`。它们不是协议坐标；方法用 URDF 的正运动学求得腕部位姿再发送。
