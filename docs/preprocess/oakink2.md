# OakInk2 预处理

OakInk2 使用共同的 `preprocess-human-demo` 入口和流水线，输出与其他数据集相同的 demo 包（[格式](../formats.md#demo)）。读取轨迹、物体网格、网格声明的外观资源和 MANO，不需要相机 RGB 视频。数据下载见[数据说明](../dataset/oakink2.md)。方法专用适配、IK 与训练由各方法 codebase 负责；输入结构与部署要求见[方法接入](../methods/README.md)。

## 准备环境

先按 [README](../../README.md#full-datasets) 安装 bench 环境与数据集 extra，以下命令使用同一解释器。

```bash
export H2R_OAKINK2_ROOT=/path/to/oakink2
export H2R_MANO_ROOT=/path/to/mano  # 目录内有 MANO_LEFT.pkl、MANO_RIGHT.pkl
```

MANO 需要自行取得许可；可以复用 ARCTIC 的同一份模型。数据集标注含 PyTorch pickle，仅加载可信的官方数据。预处理与 UniSim 评估继续使用各自的 `uv` 环境。

## 源参考与物理场景

仅查看某条示范，不要求补齐动力学：

```bash
uv run --no-sync h2r-bench preprocess-human-demo suite_version=v0.0 dataset=oakink2 profile=source \
  seq_key=scene_02__A008/seq__afea3bee7d688ce1a062__2023-04-23-09-43-47
```

`profile=source` 是 OakInk2 专有的源参考入口，用于清单之外的序列，不需要登记。这里 `seq_key` 是原始 `scene/sequence`；文件名中的 `++` 对应 `/`。源参考包保留全部物体及双手，包含可移植网格，但没有 `scene.xml`，不能直接用于物理评估；它位于 `<output_root>/demos/oakink2/source/<配方 key 前 12 位>/`，以 `source.json` 封存。

物理场景先由 Agent 按下节要求补齐配置，再运行预处理。将 `OAKINK2_PROFILE` 设为已配置且在[纳入清单](../../suites/v0.0/preprocess/oakink2/sequences.yaml)中的 profile 名称：

```bash
uv run --no-sync h2r-bench preprocess-human-demo suite_version=v0.0 dataset=oakink2 "profile=${OAKINK2_PROFILE}"
uv run --no-sync h2r-bench view-human-demo bundle=/path/to/demo
```

已有的 [objects/laptop.yaml](../../suites/v0.0/preprocess/oakink2/objects/laptop.yaml) 和 [sequences/laptop.yaml](../../suites/v0.0/preprocess/oakink2/sequences/laptop.yaml) 保留为配置示例，笔记本已不在当前纳入清单。该示例保留两个部件，底座为自由根，屏幕为有限 hinge。质量与惯量采用明确的 benchmark 名义值和包围盒近似；不是 OakInk2 测量值。碰撞使用 CoACD，不能拿凸块估算质量。

铰链可利用完整录制标定，生成时保留所选 `[start, end)` 窗口内的全部 120 Hz 源帧及诊断，正式准入检查最终重采样输出；场景初态取最终输出首帧。固定 FK 容差为 10 mm／1°，启用碰撞检查时，全部跨物体组（含桌面）的局部穿透上限为 10 mm；最终验收失败仍保存参考包，但拒绝创建 tracking 任务。原始部件位姿单独封存，不用理想铰链 FK 覆盖。当前铰接 profile 需显式关闭平滑才能通过准入，见[质量与物理准入](quality.md)。

其他物理场景需显式配置每个 body 的源 ID、质量、COM、惯量、依据、自由根和有界 hinge；`scoring_parts` 指定计分目标。必要支撑保留在共同物理场景和记录中；背景承载物默认保留原网格并 fixed，不加入 ADD 的平均以稀释误差。每个源物体必须恰好属于保留真实 body、由 `support.replacements` 指定代理替代、通过 `physical.excluded_source_ids` 显式排除三类之一，不能静默遗漏、重复或由 affordance 层级自动变成关节。暂不支持 slide、螺纹、流体、形变和电子状态。

## 当前纳入的子任务

序列可通过 `physical.rigid_assemblies.<root>` 将完整部件树合并为单刚体：
`parts` 列出除根以外的物理部件名，`freeze_source_frame` 指定窗口内的源帧，
`basis` 说明近似依据。输出保留根轨迹，固定该帧的部件相对姿态，合并质量、
质心和惯量；视觉合并并打包源纹理，碰撞保留各部件原凸分解。内部铰链及其
目标不再导出，原始部件轨迹仍保存在 `source_reference`，来源归属记录在
`object_selection.merged_source_ids`。当前仅支持网格碰撞与源外观。

清单按 `included`（10 条）、`poor_human_data_quality`（人类数据质量不佳，2 条）和 `excluded`（3 条）分类。各类均为列表，条目注释只描述任务操作。`included` 表示已经检查、可以纳入 benchmark；其他类别暂不纳入，留待未来探究，不代表永久淘汰。序列 YAML 保留供检查。

[纳入清单](../../suites/v0.0/preprocess/oakink2/sequences.yaml)中的名称同时是 Hydra profile 名称。`__stXX` 表示 `program_info` JSON 条目的零基顺序，包含 hold／rearrange 等条目，不是 PDG 节点编号。窗口默认取左右手标注区间的包络，使用官方工具的半开区间语义；显式裁剪在序列 `start/end` 和 `evidence.task.crop` 中记录。例如勺子 `scene_01__A001++seq__b29ee6fc3a226cd716ec__2023-04-27-19-39-19__st00` 只保留原子任务起点后的 0–25 s，对应源索引 `[1111, 4112)`，包含 25 s 端点。保留窗口内完整双手、参与交互的物体和必要支撑。

这批配置采用 **`interaction_geometry_motion_reproduction`（交互物体的几何运动复现）**。首先保留所选 `program_info.obj_list` 中的物体，再核对接收容器、支撑和相连部件。例如倒水保留酒杯与瓶身，盖盒盖保留盒盖和接收它的盒体；无关背景物体不进入 MJCF、碰撞和输出参考数组，但保留在原始参数包中。`reference.json` 的 `source.object_selection` 保存原始、保留、替代和排除的源 ID，原始数据文件保持不变。当前碰撞检查与无手静置检查默认关闭，分别由 `collision_check.enabled` 和 `support.rest_checks_enabled` 管理；配置与产物状态见[质量与物理准入](quality.md#检查开关)。纳入配置不表示所有检查通过，以每次导出的 `readiness.json` 及检查开关为准。

倒水、拧盖和酒精灯操作保留真实部件轨迹，但不模拟液体、螺纹啮合、卡扣和燃烧，因此不表示这些语义任务的物理成功。场景筛选属于共同预处理条件，所有方法使用相同产物。

酒精灯序列 `scene_03__A004++seq__20aed35da30d4b869590__2023-04-22-18-45-27__st00` 在自己的 `object_scales` 中采用 ManipTrans 的尺寸调整：灯帽 `O02@0206@00001` 为 `1.15`，灯体 `O02@0206@00002` 为 `0.95`。其他序列未指定时仍为 `1.0`。这是共同任务的人工几何设定，不能据此声明套合成功；用法与质量／惯量语义见[物体尺寸缩放](README.md#物体尺寸缩放)。

搅拌序列 [e177c…／st00](../../suites/v0.0/preprocess/oakink2/sequences/scene_03__A004++seq__e177c5412c3306d7d46b__2023-04-26-18-21-01__st00.yaml) 在自己的 `physical.bodies.o02_0033_00002.collision_primitive` 中固定玻璃棒的原生 capsule 碰撞体：半径 3.3 mm、中心线半长 92.6 mm（含半球总长 191.8 mm），局部 z 轴穿过原质心。保留原视觉网格、质量、质心、惯量和参考位姿；同一物体的其他序列继续使用各自配置。这是抑制开头被动滚动的名义几何近似，不表示整条抓取／搅拌已经成功。

OakInk2 的 `collision_primitive` 当前只支持 `type: capsule`，须提供 `radius_m`、`half_length_m`、`pos_m`、`quat_wxyz` 和 `basis`；长度与位置以未缩放物体的局部米制坐标声明，再统一应用 `object_scales`。该配置替代对应 body 的全部 CoACD 碰撞网格，不能同时指定其 CoACD overrides。导出的 `scene.xml` 直接使用原生 capsule；`scene.json.resources[part].collision_primitive` 保存实际尺寸与位姿，`collision` 文件列表为空。消费方须读取原生几何或场景 XML；`physics-retarget-bench` 的导入、物理场景和 IK 已接入此表示，只支持凸网格的其他适配器仍需自行接入。预处理 viewer 的显示网格仅用于可视化，不参与物理。

夹苹果片序列 [529d7…／st06](../../suites/v0.0/preprocess/oakink2/sequences/scene_01__A005++seq__529d7c756240d5a9d5b3__2023-04-24-18-30-05__st06.yaml) 保留夹子的两个部件、被移动的苹果片，以及固定的秤和接收盘。参与手只有右手（`task.hand_sides: [right]`，左手全程不接近任何物体）：`reference.npz` 只含右手，左手参数保留在 `source_reference.npz`。夹子采用自由根与被动单轴铰链，轴和支点由完整录制拟合；每臂名义质量 25 g、苹果片 60 g，铰链限位为 `[-0.45, 0.32] rad`，不推断回弹弹簧。关闭平滑以保留源铰接关系，计分只包含夹子两臂和苹果片。片段末尾夹子仍需手部支撑，因此全场无手静置会使夹子落向盘中苹果，不能等同于单独检查盘子的承载稳定性。

- `objects/` 保存可复用的名义质量、质心和惯量，序列只加载选中的物体配置。同一物体跨序列复用；闭合材质网格采用均匀密度积分，非闭合扫描采用均匀薄壳积分，均按名义质量缩放。
- `sequences/` 固定子任务窗口、物体筛选、计分物体和支撑面。桌面由完整录制中低位静止表面的聚类估计，范围覆盖物体运动。可拆卸瓶盖、盒盖保留自由刚体；其他录制背景不随整段标注自动加入场景。
- 接触摩擦系数默认继承公共 `suites/<version>/preprocess/scene_defaults.yaml`，接触求解参数继承 `suites/<version>/physics/mujoco.yaml`，序列仍通过 `scene.contact` 覆盖。搅拌 st00 使用 `condim=6` 和 `friction=[2.0, 0.005, 0.001]` 启用滚动阻力；桌面厚度 `0.02 m`，输出默认 `30 Hz`。物理步长统一取 `suites/<version>/physics/mujoco.yaml` 的 `1/300 s`，序列配置不覆盖它。这些参数及推断依据随配置封存。

批量处理纳入清单中的全部物理 profile：

```bash
uv run --no-sync h2r-bench preprocess-human-demo suite_version=v0.0 dataset=oakink2 batch=true
```

batch 逐条独立组合纳入清单中的物理 profile。单条处理使用 `dataset=oakink2 profile=<完整子任务名称>`。结果保存在 `runs/preprocess/demos/oakink2/<profile>/<配方 key 前 12 位>/`，该目录就是 demo 包；实际窗口与原始帧数以 `reference.json` 的 `source.source_frame_range`、`source.source_frame_count` 为准。

通用播放、循环与质量面板操作见[示范回放](README.md#示范回放)。

## 缺失场景与物理属性的补全

OakInk2 提供物体网格、部件位姿与任务标注，未提供可直接使用的桌面物理场景、物体 URDF／MJCF，以及完整的关节、质量、惯量和接触参数。**首次将一条 sequence 接入物理评估时，Agent 负责结合物理经验、物体类别与几何、该 sequence 的具体轨迹和交互过程，合理推断这些缺失属性，并形成可检查、可运行的 bench 场景配置。** 数据不足以唯一确定的量，采用明确说明的 benchmark 名义假设。

| 补全项 | 推断依据与要求 |
| --- | --- |
| 桌面与其他支撑 | 根据物体低位表面、静止区间、接触位置及双手运动，估计支撑面的位置、朝向和覆盖范围；区分桌面支撑与人手支撑，核验完整片段中的几何关系。 |
| 物体结构与关节 | 结合部件相对运动、网格连接位置和功能，判断自由刚体或铰接关系，拟合关节轴、原点及初始相对姿态。限位结合观测范围、几何约束与经验设置；轨迹极值仅是观测范围，不能标成测得的机械限位。 |
| 质量、质心与惯量 | 根据尺寸、材料、壁厚／空腔和常见实物质量估计。合格的材质实体网格可按密度计算；其他情况使用有依据的解析近似，并检查惯量正定性和物理可实现性。位姿轨迹本身不能唯一确定这些量。 |
| 碰撞与接触参数 | 根据接触区域和物体形状构建碰撞几何，保留容器开口、空腔等必要结构；结合材料和交互方式设定摩擦、关节阻尼等参数，并通过短时动力学检查其合理性。 |

Agent 将可复用的物体参数写入 `suites/<version>/preprocess/oakink2/objects/`，将片段窗口、桌面和序列特有设定写入 `sequences/`，据此生成 bench 的 MJCF。配置中记录推断依据、使用的源片段、近似方法和参数来源，区分轨迹拟合、几何推导与经验假设；经验补全值标为 `benchmark_nominal`，不冒充数据集测量值。配置中的说明文字使用英文，便于 Viser 直接展示。

具名 hinge 可在 `physical.joints.<name>` 设置被动扭簧：`stiffness` 单位为 N·m/rad，`springref_rad` 是固定的零弹力角，`damping` 单位为 N·m·s/rad。正刚度必须显式给出零弹力角；该角与参考初态、几何 `rest_pos_m/rest_quat_wxyz` 分开，也允许位于机械限位之外以表示预紧。导出的 MJCF 使用 `stiffness`、`springref` 和 `damping`，编译回读核对实际值；不添加物体执行器。

夹子 st06 同时引用两个夹臂 body 配置与 [tongs_hinge.yaml](../../suites/v0.0/preprocess/oakink2/objects/tongs_hinge.yaml)。名义值为 `stiffness=3.0`、`springref_rad=-0.067`、`damping=0.04`，依据及非实测声明保存在该物体配置；片段使用公共的 300 Hz 物理步长，参考采样为 30 Hz。可用 `physical.joints.tongs_hinge.stiffness=...` 等 Hydra override 调整。配置变更后重新预处理生成新包；外部方法若自行重建物体模型，也须读取编译记录中的弹簧参数。评估积分步长仍由评估 backend 配置独立管理。

生成前固定适合该场景的几何／FK 容差；核对完整源窗口、初始支撑与关节限位，并保存结果。桌面／物体碰撞与短时自由动力学、无手静置检查按 Hydra 开关执行，当前默认关闭，报告明确标为未评估。发现不一致时修正假设或明确说明当前模型的适用边界，保留原始参考轨迹。通过检查后固定配置，同一比较组的所有方法共用。`preprocess-human-demo` 读取已确定的配置并执行校验，不在每次运行时重新调用 Agent 推断。

## 无原始外观物体的显示材质

可在 `suites/<version>/preprocess/oakink2/sequences/<profile>.yaml` 的顶层 `appearance` 中，按**源物体 ID** 指定补充外观。例如 [ST07 试管配置](../../suites/v0.0/preprocess/oakink2/sequences/scene_03__A004++seq__30dbe27df1594aeb88dc__2023-04-26-19-57-17__st07.yaml)为两支试管各自设置：

```yaml
appearance:
  O02@0202@00001:
    rgba: [0.82, 0.92, 0.96, 0.38]
    specular: 0.85
    shininess: 0.8
    reflectance: 0.0
    basis: Authored translucent glass approximation; not a measured source color.
```

`rgba` 与 `basis` 必填；RGB 为显示颜色，alpha 为不透明度（0 全透明、1 不透明）。`specular`、`shininess`、`reflectance` 可省略，默认分别为 0.15、0.2、0。数值必须有限且位于 `[0, 1]`，未知字段、未保留的源物体 ID 会报错。此处使用 `O02@...`，不是物理 body 名 `o02_...`。

这些设置仅允许用于源 OBJ **没有贴图、材质声明和顶点颜色**的物体；若已有原始外观则报错，避免覆盖真实数据。`NO_TEXTURE` 或 `TRANSPARENT` 标记不会自动推导颜色和透明度。材质以 `benchmark_authored` 标明来源，`basis` 记录人工选择依据，sequence／运行覆盖的来源记录在 `parameter_sources` 中。

预处理将材质写入共同 `<mesh_stem>.appearance.json`，随资产封存并传到 task；配置变化生成新的包身份。评估视频的 `presentation` 外观从该资源加载颜色和高光，`texture="off"` 只关闭图片，不关闭人工材质。材质不改变网格、运动参考、碰撞、质量、惯量或摩擦。当前使用 MuJoCo 的半透明与高光近似玻璃，不模拟折射、透射或液体。

已有封存 task 可用 `preprocess.appearance.export_appearance(..., fallback=..., output_dir=...)`，从 sequence 设置和经核验的原始 OBJ 生成独立外观附件；将 `video.appearance.asset_root` 指向该附件目录即可重渲染已有 rollout。附件绑定封存 mesh hash，不能用于不同几何；任务内已有外观优先，不自动替换。具体显示开关见[评估视频](../evaluation-video.md)。

## 统一频率与坐标

公共配置 `suites/<version>/preprocess/config.yaml` 的 `sampling.frequency_hz` 默认 **30 Hz**。ARCTIC 源时钟为 30 Hz，OakInk2 为 120 Hz；两者都可覆盖输出频率：

```bash
uv run --no-sync h2r-bench preprocess-human-demo suite_version=v0.0 dataset=oakink2 "profile=${OAKINK2_PROFILE}" \
  sampling.frequency_hz=60 start=120 end=600
```

`start/end` 始终是零基**源数组索引**的半开区间，与输出帧数无关。窗口时长为 `T` 时，输出时间为 `k/f`，`k=0…floor(T*f)`；至少两帧。保持物理时间和 1× 速度，不追加非均匀末帧。`reference.json` 的 `sampling` 记录源时长、输出时长和不足 `1/f` 的尾段。例如 1272 个 120 Hz 帧在 30 Hz 输出 318 帧，省略尾段 0.025 s。

OakInk2 默认先在 120 Hz 源分段上对物体与 MANO 参数作 Gaussian／SO(3) 平滑，参数由 Hydra 的 `smoothing` 管理；原始值与物体质量标签单独封存；手腕和手指不参与质量报警或准入。随后平移／标量线性插值，物体与 MANO 每个关节的旋转使用 SLERP，最后解码手网格。所有动态数组共用输出网格。`sampling.npz` 保存每个输出帧的插值来源（`source_frame_left`、`source_frame_right`、`source_weight`）和窗口内的源帧 ID（`source_frame`）；物体平滑所用的额外源范围由 `quality.npz` 保存。关闭平滑使用 `smoothing.enabled=false`，详细两层标签、源审阅、首尾支撑和逐帧碰撞配置见[质量与物理准入](quality.md)。

源世界按米、Y 向上解释，统一变换为 Z 向上：`(x,y,z) → (x,-z,y)`。双手和所有物体使用相同变换，局部网格默认保持原尺寸，显式 `object_scales` 在局部原点应用；变换保存在 `reference.json.coordinates.source_to_benchmark`。OakInk2 的源 MANO 参数是 16 个 `wxyz` 绝对旋转（flat hand mean）和腕位置平移，与四个数据集共同的 [MANO 约定](../formats.md#mano-约定)只差世界系：读取后把腕旋转和平移变换到基准系，其余不变。输出关节顺序是 MANO 16 加拇指／食指／中指／无名指／小指尖，指尖顶点为共同的 `744,320,443,554,671`。

频率、窗口和实现参与配方 key。改变窗口时重新运行上面的命令，从原参数重新处理；不能按源索引直接切已重采样的数组。

参考、控制、计分和物理时钟独立。任务准备要求控制周期及参考终点落在物理 tick 上，计分要求终点也在计分网格上；不兼容时明确报错，不静默取整。默认参考／计分为 30 Hz，控制频率由方法部署配置选择，未选择时为 30 Hz；预处理检查与评估默认共用 300 Hz 场景时钟，方法内部训练／规划可自行选择物理频率，见[评估协议](../evaluation-protocol.md#任务与物理语义)。

## 数据检查

```bash
uv run --no-sync python -m h2r_bench.preprocess.oakink2.check \
  --root "$H2R_OAKINK2_ROOT" --output runs/checks/oakink2/inventory.json --workers 4
```

清单逐条检查源字段、连续 MoCap 编号、变换、完整双手、固定 shape 和网格映射，记录输入 hash 与不支持原因。相机编号不作为 MoCap 时钟，缺失数据不补零或删帧压缩时间。`source_valid` 只表示这些源检查通过，不表示动力学可行。示范查看器可回放源参考或物理包；物理成绩必须来自独立 rollout。
