# HOT3D：FlashDexRetarget 25 个来源片段

本入口读取 HOT3D v4 原始录制的 JSONL、CSV 和 GLB，经共同流水线生成与其他数据集相同的 demo 包（[格式](../formats.md#demo)），不依赖 FlashDexRetarget、CHORD 或 Project Aria 的运行环境。当前 10 条纳入、3 条人类数据质量不佳与 12 条其他排除见[序列清单](../../suites/v0.0/preprocess/hot3d/sequences.yaml)。

## 安装与运行

按[数据下载说明](../dataset/hot3d.md)准备原始数据及 MANO。路径由环境变量提供，不写入公共配置：

先按 [README](../../README.md#full-datasets) 安装 bench 环境与数据集 extra，以下命令使用同一解释器。

```bash
export H2R_HOT3D_ROOT=/path/to/hot3d
export H2R_MANO_ROOT=/path/to/mano

# 单条物理场景。
uv run --no-sync h2r-bench preprocess-human-demo suite_version=v0.0 dataset=hot3d profile=P0001_9b6feab7_seg017

# 当前 included 中的 10 条，输出目录可用 output_root 覆盖。
uv run --no-sync h2r-bench preprocess-human-demo suite_version=v0.0 dataset=hot3d batch=true

# 仅源参考：无碰撞分解或可执行 scene.xml，不能成为评估任务。
uv run --no-sync h2r-bench preprocess-human-demo suite_version=v0.0 dataset=hot3d profile=P0001_9b6feab7_seg017 reference_only=true

uv run --no-sync h2r-bench view-human-demo bundle=/path/to/demo
```

输出位于 `runs/preprocess/demos/hot3d/<profile>/<配方 key 前 12 位>/`，包含共同 `reference`、源参数、质量、支撑、碰撞和准入报告；物理模式额外包含 `scene.json`、`scene.xml` 和 `diagnostics.json`，以 `demo.json` 封存，仅源参考的包以 `source.json` 封存。包内封存 MANO 解码后的几何、物体网格和纹理，查看无需访问原始目录。首次 CoACD 较慢，后续复用输出根目录下的碰撞缓存。

## 当前纳入的 10 条

在原 25 个来源锚点中选择 10 个不同目标，覆盖 6 位参与者，Aria 6 条、Quest3 4 条。选择同时考虑人类示范质量、物体形状、运动范围、旋转量和时长。具体动作解释仍以回放为准。

所有纳入窗口均通过既有位姿准入，目标位姿不可靠帧为零。拼图玩具片段有约 16.0% 的目标速度不可靠帧，蔬菜模型片段约 8.3%，其余纳入片段不超过约 2.7%。速度可靠性按既有规则只报警，不阻止准入；警告保存在共同包和 viewer 中。

| 来源 clip | 目标 | 设备 | 时长（s） | 目标速度不可靠帧（%） |
| --- | --- | --- | ---: | ---: |
| `P0001_8d136980_seg016` | puzzle_toy | Aria | 3.50 | 16.0 |
| `P0001_9b6feab7_seg017` | keyboard | Aria | 5.03 | 0 |
| `P0001_a9d6c83d_seg017` | bottle_mustard | Aria | 5.07 | 1.3 |
| `P0001_b2bcbe28_seg015` | aria_small | Aria | 7.30 | 0.9 |
| `P0003_ebdc6ff7_seg001` | spatula_red | Aria | 13.70 | 1.9 |
| `P0010_086ff32a_seg002` | food_vegetables | Quest3 | 8.83 | 8.3 |
| `P0011_cd22f5e0_seg006` | mug_white | Aria | 7.20 | 0 |
| `P0013_a2b36677_seg007` | carton_oj | Quest3 | 6.20 | 2.7 |
| `P0018_a74d82ff_seg010` | potato_masher | Quest3 | 5.57 | 0 |
| `P0018_3271b3c2_seg004` | plate_bamboo | Quest3 | 6.40 | 0 |

清单按 `included`（10 条）、`poor_human_data_quality`（人类数据质量不佳，3 条）和 `excluded`（12 条）分类。各类均为列表，条目注释只描述任务操作。`included` 表示已经检查、可以纳入 benchmark；其他类别暂不纳入，留待未来探究，不代表永久淘汰。序列 YAML 保留供检查。当前 batch 仅处理这 10 条；若另行评估原 25 条集合，仍须使用该集合的完整分母，不能将本次子集成绩称为原全集成绩。

多个包可通过一个 [Viser 服务](README.md#示范回放)查看：用 `collection=/path/to/bundles.yaml` 指定标签到包路径的 YAML 映射，在 `Sequence` 下拉框切换。此映射只定位已封存包，不重新定义参考或物理参数。

## 固定窗口与时间

25 个 profile 与上游同名锚点对应，但共同参考身份为 `continuous_observed_v1`，不是上游 `motion.pt` 的逐帧复制。20 条保留原运动窗口；以下 5 条在缺失目标位姿处分开，选择有效帧最多的连续段，平局取较早段：

| 来源 clip | 保留有效源帧 / 上游有效源帧 |
| --- | ---: |
| `P0001_b2bcbe28_seg015` | 221 / 223 |
| `P0002_c3aec89e_seg013` | 151 / 203 |
| `P0010_1c9fe708_seg001` | 125 / 223 |
| `P0018_3271b3c2_seg016` | 79 / 85 |
| `P0021_1bad784d_seg006` | 309 / 400 |

逐 clip YAML 保存源文件 hash、native 半开窗口、纳秒端点、原上游过滤索引与帧数。native ID 是整条录制按 10 ms 去重后的候选时间戳索引，尚未过滤不完整帧。导入核验窗口内双手和录制物体完整，拒绝缺失或超过 50 ms 的间隔，不删帧后拼接。`start/end` 必须与固定窗口一致；改变任务边界需显式编写新选择配置。

`source_hz=30` 是名义频率；真实时间由整数纳秒时间戳决定：`reference.json.source.source_clock` 记录时钟类型与原点，窗口内的时间戳保存在 `sampling.npz` 的 `source_timestamp_ns`。先减录制时间原点再转秒，输出沿用 `floor_uniform_v1`，默认 `time_s=k/30`；线性／SO(3) 插值，左右源帧及权重同样保存在 `sampling.npz`。末端不足一个周期的尾段明确记录，不拉伸时间、不跨缺口补轨迹、不追加上游首尾重复帧。因此用户给出的上游 60 Hz 帧数只用于来源核对，不是共同输出长度。

## MANO、坐标与资产

- JSON 手侧 `0/1` 对应左／右手，两手均保留。读取后立即换算到四个数据集共同的 [MANO 约定](../formats.md#mano-约定)：15 维 PCA 加非零均值后展开为绝对局部旋转，均值只加一次；源平移是 `smplx transl`，加上未摆姿手的腕关节偏移后成为腕位置；腕旋转和腕位置随后变换到基准世界系。此后的插值与解码不再区分数据集。窗口内 betas 必须恒定。
- MANO v1.2 的左手 shape 基底按 [HOT3D 官方加载器](https://github.com/facebookresearch/hot3d/blob/146b34afef8c1a32adeef7e981c070109f225c87/hot3d/data_loaders/mano_layer.py)处理：若左右手 `shapedirs[:, 0, :]` 差值的绝对值之和小于 1，则在内存中将左手这一 X 分量取反。已镜像的基底不再翻转，原始模型文件与标注参数保持原值；此约定仅用于 HOT3D。包内以 `reference.json.mano.left_shapedirs_x_mirrored=true` 记录，重新解码时必须按该字段处理。
- Aria 保留 Z-up；Quest3 先将 `(x,y,z)` 转为 `(x,-z,y)`，再应用冻结的录制级 yaw。双手与所有物体共享同一世界变换，保存正逆矩阵，不强制把桌面抬至 1 m。长度为米、四元数为 `wxyz`。
- GLB 显式应用 scene graph 节点变换。目前支持一个 geometry node，遇到其他结构直接拒绝。OBJ 导出逐三角面核对几何及 UV，保存 base-color 图片及外观 sidecar；不宣称保留全部 PBR 渲染属性。
- 原始参考保留录制的全部物体；物理场景以 `target` 为动态自由根和计分对象。首尾发现必要承载物后保留原网格，且只有整个观察窗口满足静止阈值才允许冻结；未解释支撑阻止准入。其他源物体的排除身份保留在配置中。

## 共同物理和准入

19 个目标物体的[对象配置](../../suites/v0.0/preprocess/hot3d/objects)显式指定名义质量、COM、惯量及源 mesh hash。惯量来自完整变换后源三角面的均匀薄壳积分，质量按物体类别和尺度设定；它们定义共同 benchmark 世界，不是 HOT3D 测量值。

桌面为逐片段配置的有限 box。`scene.table` 定义主桌面；不同高度或分离的桌面使用 `scene.supports.<name>`，包含中心 `pos_m`、姿态 `quat_wxyz`、完整尺寸 `size_m` 和依据 `basis`。额外桌面与主桌面一样参与物理碰撞，也由 Viser 的 `Tables and supports` 开关显示；`Inspect → Scene` 可查看各桌面的编译参数及依据。

初始配置使用低速物体底部高度的主要 2 cm 聚类，并让水平范围覆盖录制几何。该估计可能混淆不同工作区，不能替代逐任务审查。以下片段已改用目标静止底面、背景支撑高度和全片段双手／目标几何分别确定高度与有限边界；它们仍是共同场景的名义支撑，不能视为实测桌面重建。表中均为 benchmark 世界坐标，单位为米。

| 来源 clip | 主桌面顶高 | 额外桌面顶高 | 依据 |
| --- | ---: | ---: | --- |
| `P0003_ebdc6ff7_seg001` | −0.679 | — | 锅铲静止底面；收窄正 Y 方向桌边，留出手部活动区域 |
| `P0010_086ff32a_seg002` | 0.765 | — | 蔬菜首尾底面；收窄正 X 方向桌边 |
| `P0011_cd22f5e0_seg006` | −0.461 | −0.772 | 白杯起始高台与结束低台；高台桌边允许手指从杯侧下探 |
| `P0018_a74d82ff_seg010` | 0.419 | — | 捣碎器首尾低台；已排除背景物体不另设桌面 |
| `P0018_3271b3c2_seg004` | 0.727 | 0.425 | 起始盘底约 0.7281，后续静止盘底约 0.4266；两桌均为 0.44 × 0.44，分别覆盖拿起和放置区域 |
| `P0021_1bad784d_seg006` | 0.393 | — | 窗口前约 5–6 秒静止盘底约 0.3946；已排除背景物体不另设桌面 |

`P0018_3271b3c2_seg004` 包含桌面静止到抬起的过程，首帧静置检查定义在该序列的 `support.rest_checks` 中。该片段末帧仍在下放，低桌高度依据窗口之后 native 帧 1023–1073 的静止观测确定；这些观测只用于支撑依据，不追加到任务轨迹。已移到 `poor_human_data_quality` 的 `P0021_1bad784d_seg006` 首帧已在抬起，不能拿该帧底面作为桌面高度；更早的静止观测仅作为配置依据，不跨后续位姿缺口补帧，也不改变所选轨迹。白杯高台允许杯底边缘少量悬出，杯体中心仍在桌面内。各片段的 `evidence.table` 保存具体选择说明。

碰撞使用共同 CoACD 配方，最多 24 块，是源网格的近似；达到块数上限时可能未满足配置的凹度阈值。不得从重叠凸块相加推算惯量。薄杆、容器开口等仍需针对具体控制任务核验。

共享质量、去噪、支撑与绑定计算位于 `preprocess/{quality,smoothing,processing,support,binding}.py`，处理契约与其他数据集相同（`h2r-processing-v1`）。默认关闭平滑；位姿与速度可靠性默认只报警，显式设置 `quality.admission.require_reliable_pose=true` 后位姿可靠性阻止准入。碰撞检查和无人手静置检查默认关闭，其状态写入报告，不能解释为已通过。可用 `collision_check.enabled=true`、`support.rest_checks_enabled=true` 及对应配置显式生成不同检查配方的包。

`ready=false` 仍导出完整包供查看，`prepare-task` 拒绝它；参考包和失败包不能伪装为可评估任务，也不能据此从原 25 条集合分母静默删除。`ready=true` 表示通过所启用的共同参考／资产检查，不代表重定向成功或所有碰撞、支撑关系已经验证。

通过准入的包沿用[共同任务与评估](../evaluation.md)和现有指标，无 HOT3D 专用 scorer。默认 30 Hz 参考与计分配合 300 Hz 评估积分，控制频率由方法部署配置选择，未选择时为 30 Hz；无人工 padding，初始化附近的接触可能已存在，不能将结果称为从无接触开始的完整抓取。生成共同包不意味着外部方法已经支持 HOT3D；方法准备、训练和反馈控制需在各方法 codebase 独立适配验证。
