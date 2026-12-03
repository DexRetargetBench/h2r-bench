# 共同示范与场景预处理

`preprocess-human-demo` 将 ARCTIC、OakInk2、HOT3D、TACO、DexterHand 示范规范化，并物化已经固定的物体、支撑与物理属性。五个数据集走同一条流水线，只在读取源数据的适配器上不同；输出是同一种 demo 包，文件、键和数组名由[共同数据格式](../formats.md#demo)规定。首次接入 sequence 时由 Agent 根据证据补全 YAML；重复运行直接复用已生成包，不在线调用大模型。物理值定义一致的 benchmark 世界，不代表从轨迹辨识出的真实物理量。

OakInk2 的源参考、统一频率与物理候选用法见 [OakInk2 预处理](oakink2.md)。HOT3D 的固定 25 个来源窗口、真实时间戳与物理场景用法见 [HOT3D 预处理](hot3d.md)。

TACO 的完整双手／双物体序列、名义物理配置及统一查看方式见 [TACO 预处理](taco.md)。DexterHand 的左手单刚体片段、60/20 Hz 帧对应、生成的物体几何与名义地面见 [DexterHand 预处理](dexterhand.md)。

ARCTIC 纳入序列与排除原因见[集合清单](../../suites/v0.0/preprocess/arctic/sequences.yaml)，接入步骤和参数约定见 [ARCTIC 数据与配置](arctic.md)。共同场景预处理与机器人、任务装配及外部方法接入分别验证；生成示范包不代表已支持完整控制评估。

已确认的源数据限制见[ARCTIC 的源数据限制](arctic.md#源数据限制)。结论须注明片段、机器人能力、支撑条件和依据，rollout 失败本身不能证明物理不可行。

## 安装与运行

先按[数据下载说明](../dataset/arctic.md)准备 ARCTIC、MANO，并设置 `H2R_ARCTIC_ROOT`、`H2R_MANO_ROOT`；默认不需要 RGB。ARCTIC 物理场景默认使用 [ArtiGrasp 物理资产](arctic.md#数据与序列配置)；显式采用 `benchmark_nominal` 的配置自行提供完整惯性及铰链参数，无需 ArtiGrasp。其他数据集的路径变量见各自页面。

先按 [README](../../README.md#full-datasets) 安装 bench 环境与数据集 extra，以下命令使用同一解释器。

```bash
export H2R_ARTIGRASP_ROOT=/path/to/artigrasp/rsc/arctic

# 单条 sequence：dataset=<name> profile=<name> [覆盖项]
uv run --no-sync h2r-bench preprocess-human-demo suite_version=v0.0 dataset=arctic profile=s01-box_use_01
uv run --no-sync h2r-bench preprocess-human-demo suite_version=v0.0 dataset=arctic profile=s01-box_use_01 start=45 end=240
# 该数据集 sequences.yaml 中 included 的全部 sequence
uv run --no-sync h2r-bench preprocess-human-demo suite_version=v0.0 dataset=arctic batch=true
# 查看命令打印的包目录
uv run --no-sync h2r-bench view-human-demo bundle=/path/to/demo viewer.port=11111
```

`dataset` 取 `arctic`、`oakink2`、`hot3d`、`taco` 或 `dexterhand`；`profile` 是 `suites/<version>/preprocess/<dataset>/sequences/` 下的配置文件名（不含 `.yaml`），与 `batch=true` 二选一。其余参数是普通 Hydra 覆盖项，批处理时应用到每条 sequence；每条 sequence 独立组合配置。命令逐条打印生成的包目录。

完整记录默认 `start=0 end=null`。显式窗口使用零基源帧半开区间 `[start,end)`，至少两帧，且重采样后至少两帧；裁剪不重新估计桌面或惯性。公共 `sampling.frequency_hz` 默认 30 Hz，可覆盖为 60 等值。源时钟保持不变，输出使用 `k/f` 均匀网格并显式记录不足一个周期的尾段；见 [时钟规则](oakink2.md#统一频率与坐标)。在命令后加 `--cfg job --resolve` 只打印组合后的配置，不运行也不读取源数据；实际运行的有效配置随包保存为 `resolved_config.yaml`。`output_root` 可改变生成根目录，相对路径以启动工作目录解释。

首次 CoACD 分解可能耗时数分钟，生成的凸块随后缓存在 `collision_cache`（默认 `runs/cache/collision/`，相对路径以启动工作目录解释）。缓存按网格几何、CoACD 版本与全部分解参数寻址，读取时核对文件 hash，因此不同 `output_root` 与并行进程共享同一份；同一网格同时被多个进程需要时只分解一次。缓存位置不进入包身份，也不写入 `resolved_config.yaml`。碰撞几何采用固定种子和最多 24 个凸块的配方，是原网格的近似。惯性来自 ArtiGrasp 属性或显式名义物理配置，缺少任一项时预处理拒绝；不能从可能重叠的碰撞凸块相加推算。

物理步长只有一个值：`suites/<version>/physics/mujoco.yaml` 的 `timestep_s`（300 Hz）。各 sequence 配置不覆盖它。

## 任务坐标：公共桌面高度与地面

各数据集在自己的坐标系中记录场景，sequence 配置的 `scene.table.height_m` 是数据集坐标中的桌面顶面高度。设置 `scene.table.top_height_m` 后（suite v0.1 为 0.75 m），预处理在读入源数据后把整个场景沿 z 平移：源物体位姿与 MANO 平移、桌面、支撑和固定物体一起移动，使桌面顶面落在该高度；DexterHand 的名义地面同样处理。平移只沿重力方向，物理不变。配置来源记录（`parameter_sources`）仍记作者写的值，平移量记入场景 recipe 的 `scene_offset_m`。`scene.floor: true` 另加 z=0 的无限地面平面（环境实体 `floor`）。v0.0 没有这两项，场景保持数据集坐标、没有地面。

## 参与任务的手

共同配置 `task.hand_sides` 默认 `[left, right]`，数据集或 sequence 可覆盖为 `[right]` 或 `[left]`；当前 OakInk2 夹苹果片序列（`scene_01__A005…st06`）声明为 `[right]`，DexterHand 只有左手，数据集默认 `[left]`。参与手必须是源数据记录的手（`reference.json.mano.sides`），否则预处理拒绝。该字段定义任务允许的机器人手，不改变物体目标、窗口或时钟。声明单手不等于证明整段示范能由单手物理复现。

`reference.npz` 只含参与手的数组；非参与手不进入规范参考，它的 MANO 参数与全部源帧一起保留在 `source_reference.npz`（只记录单手的源没有另一只手的数组）。声明写入 `reference.json.task` 和场景 recipe，参与缓存及包身份；裁剪和重采样保留它。装配机器人时，`semantics.hands` 必须包含声明的手。按 task 选手的机器人（v0.0 的虚拟腕）使用只含这些手的包；整机打包的机器人（v0.1 起）带着另一只手，它由方法控制、不计分。评估 `task.json.hand_sides` 保存相同声明。方法侧据此选择特征与匹配的机器人配置。

## 物体尺寸缩放

sequence 配置的顶层 `object_scales` 按**源物体 ID**指定等比例缩放，默认 `{}`，未指定的物体均为 `1.0`。OakInk2 使用 `O02@...`，HOT3D 使用字符串 UID，ARCTIC 使用 `bottom`／`top` 部件名。例如酒精灯序列：

```yaml
object_scales:
  O02@0206@00001: 1.15  # 灯帽
  O02@0206@00002: 0.95  # 灯体
```

值必须为正的有限标量；不支持逐轴缩放，未知源 ID 报错。Hydra 命令行可用整个映射覆盖，例如 `'object_scales={O02@0206@00001:1.15,O02@0206@00002:0.95}'`。序列特有值写入 sequence YAML；需要跨序列复用时也可放在其加载的 object YAML。

缩放在单位转换后绕各物体**局部原点**应用，写入可视和碰撞网格；支撑检测、外观核验与几何检查消费同一尺寸。物体世界位姿、人手轨迹、时钟和关节锚点不随尺寸变化；铰接部件单独缩放不会自动重建关节关系。质量保持不变，源质心乘 `s`、关于质心的惯量乘 `s²`；物理配置（或 ArtiGrasp URDF）中的这些输入仍按原始尺寸给出。

`reference.json.object_geometry.object_scales` 按部件名记录交互部件的有效值，`scene.json.recipe.object_scales` 按源物体 ID 记录全部源物体的有效值；输出 mesh 已包含缩放，消费者无需再次缩放。配置及来源、源文件 hash 和新资产一同封存；改变 scale 会生成新的包身份。已有包和任务需重新预处理及准备后才会使用新尺寸。

## 文件结构与接口

规范 `reference.npz` 对 `part_quat_wxyz` 和参与手的 `<side>_mano_quat` 保证单位模长与时间轴上的符号连续：相邻点积为负时整帧取反，每个部件／关节独立处理。首帧及恰为 180° 的平局按最大绝对分量为正确定符号；不逐帧强制 `w >= 0`。处理仅改变等价表示，不改变物理姿态、时间或质量标签，也不修复欠采样的真实运动。

`reference.json.quaternion_convention="wxyz-unit-continuous-v1"` 声明该约定；预处理导出和 task 读取校验它，读取 demo 包时校验单位模长。非法源四元数不能通过归一化伪装成有效数据。`source_reference.npz` 不做符号连续化，独立 hand-motion corpus 不在此契约内。

配置位于 `suites/<version>/preprocess/`，具体模块、输入输出和脚本职责见[代码架构](../dev/architecture.md)。

`scene_defaults.yaml` 定义公共场景物理（重力、接触参数、碰撞分解配方，并合入 `physics/mujoco.yaml` 的求解器与步长），各数据集与各序列都使用这一份，只按序列给出桌面位置、尺寸和支撑。`processing_defaults.yaml` 定义各数据集共用的质量、平滑、支撑和碰撞检查默认值，数据集与序列层只覆盖差异。`physical` 的 body、joint 和验证参数拒绝未知字段，避免可选参数拼错后静默回退。序列的 `object_profile` 必须与其 `defaults` 中的对象列表及顺序一致，以保证来源记录准确。

各数据集 `sequences.yaml` 的全部类别共同记录保留的序列配置；`batch=true` 只运行 `included`。单条命令拒绝未列入清单或不在 `included` 中的 profile，OakInk2 的通用 `source` 参考入口除外。

生成包位于 `<output_root>/demos/<dataset>/<profile>/<配方 key 前 12 位>/`，`output_root` 默认 `runs/preprocess`，例如：

```text
runs/preprocess/demos/arctic/s01-box_use_01/d7a150d01773/
```

该目录本身就是 demo 包，没有时间戳目录、`full/` 或按窗口命名的子目录；窗口由配置的 `start`／`end` 决定并参与配方。文件、JSON 键和数组名见[共同数据格式](../formats.md#demo)，各数据集相同：

```text
demo.json                # 包内全部文件的 hash、input_key 与 demo_id
resolved_config.yaml     # 本次有效配置快照，不含输出目录和数据根目录
reference.json/.npz      # 参与手、交互部件与物体关节的参考及时间
sampling.npz             # 输出帧到源帧的映射、窗口内的源帧 ID
scene.json               # 环境、交互物体、解析物理值、编译回读、参数来源、配方与输入
scene.xml                # 自包含的物体＋环境 MJCF
meshes/                  # 实际使用的视觉和凸碰撞网格
diagnostics.json         # 源、处理后与输出参考的 FK／场景诊断
quality.json/.npz、support.json、collisions.json/.npz、readiness.json   # 质量、支撑、碰撞与准入报告
source_reference.json/.npz   # 所选窗口的全部源帧、源物体与双手 MANO 参数
```

报告文件的内容见[质量与准入](quality.md)。仅源参考的运行（`reference_only=true`，或 OakInk2 的 `profile=source`）没有 `scene.json`、`scene.xml`、`diagnostics.json` 和碰撞网格，以 `source.json`（`h2r-source-reference-v1`）代替 `demo.json` 封存；`h2r_io` 不加载这种包。

配方 key（`demo.json.input_key`）是源输入内容、所选窗口、参与手、有效物理与处理配置及各字段的来源层的内容 hash，不含本机路径、输出目录和显示选项，也不含构建来源：预处理源码 hash、依赖版本和配置文件 hash。构建来源只进入缓存键（配方 key 加构建来源的 hash），目录名取缓存键前 12 位；同目录旁的 `<目录名>.build.json`（`h2r-preprocess-build-v1`，在封存包之外）记录缓存键、配方 key 与构建来源。缓存按路径查找：目录已存在时核验完整包，并核对 `input_key` 与 build 记录中的缓存键，一致则直接返回，不一致或缺少记录则报错；查找在质量处理、重采样与网格加载之前完成。改变窗口、频率、物理或处理配置得到新的配方 key；改动预处理代码、依赖或配置文件（如注释）得到新目录并重新生成，输出不变时 `demo_id` 不变。已有包不会被覆盖。`demo_id` 由清单内容计算，覆盖包内全部文件；因此新增数据集或不改变输出的重构不改变已有 demo 与 task 的身份。封存文件不含本机绝对路径，输入记为 `<根目录名>:<相对路径>`（如 `arctic:raw_seqs/s01/box_use_01.object.npy`），同一输入在不同 `output_root` 下得到相同的 `demo_id`。运行相同预处理命令仍需原始输入以验证身份；纯加载或查看已生成包不需要原始数据、LLM、GPU 或 MuJoCo。

方法通过 [`h2r_io`](../formats.md#加载器-h2r_io) 读取 demo 包。bench 内部使用同一实现之上的 `load_bundle`，它也接受仅源参考的包（此时 `scene` 为空）：

```python
from pathlib import Path
from h2r_bench.preprocess.bundle import load_bundle

bundle = load_bundle(Path("/path/to/demo"))
arrays = bundle.arrays                     # reference.npz
reference = bundle.reference               # reference.json
physics = bundle.scene["compiled"]         # scene.json
scene_path = bundle.path / "scene.xml"
demo_id = bundle.manifest["demo_id"]
input_key = bundle.manifest["input_key"]
```

加载先核验完整文件闭包和包身份，再返回内容；不依据当前 YAML 重解释已封存的包。后续消费者应绑定 `demo_id` 并使用保存的几何和数值；评估默认继承封存场景的步长（300 Hz），源包保持不变。同组方法接收相同场景，方法私有训练模型不能覆盖共同评估物理。`prepare-task` 通过 `h2r_io` 读取 demo 包并装配任务，后续职责见[机器人装配](../robots.md)和[共同评估](../evaluation.md)。

## 检查范围

源参考包没有可执行 `scene.xml`，不能成为物理评估任务；物理包须通过 `readiness.json` 的任务准入。各数据集共用的质量、支撑和可选检查见[质量与准入](quality.md)，ARCTIC 的物理来源见[ARCTIC](arctic.md#物理语义与检查范围)。共同场景准备、机器人装配和方法完整控制分别验证。

五个数据集当前 `included` 的 50 条 sequence 均已由这条流水线生成并通过 readiness，组成默认 suite（`suites/<version>/suite/default.yaml`）。

## 示范回放

`view-human-demo` 只读取封存包并更新显示姿态，不推进物理或产生任务成绩。查看已生成包不需要原始数据、MANO、训练环境或 GPU；安装 `viser` 和 `preprocess` extras 即可。实际机器人轨迹的回放见[共同评估](../evaluation.md#viser-轨迹回放)。

```bash
uv run --no-sync h2r-bench view-human-demo \
  bundle=/path/to/demo viewer.host=127.0.0.1 viewer.port=11111
```

多序列使用 `collection=/path/to/bundles.yaml`，与 `bundle` 二选一。YAML 是标签到包路径的映射，相对路径以清单所在目录解释：

```yaml
Keyboard: /path/to/demos/hot3d/P0001_9b6feab7_seg017/<key>
Spatula: /path/to/demos/hot3d/P0003_ebdc6ff7_seg001/<key>
```

顶部 `Sequence` 切换包并暂停在首帧，重置相机；多个浏览器共享序列、播放和显示状态。默认监听 `127.0.0.1:11111`，远程用 `ssh -N -L 11111:127.0.0.1:11111 '<user>@<host>'` 转发。新会话日志位于 `runs/visualization/human-demo-<timestamp>/`。

`Play` 控制播放，`Loop` 默认开启，末帧显示一个参考帧间隔后循环；关闭后末帧暂停。`viewer.loop=false` 可改变启动默认值。拖动／逐帧操作暂停播放；倍率只改变观看速度，不改变参考频率和物理时间，渲染延迟不会拉长参考轨迹。

`Visual meshes` 默认开启，`Collision geometry` 默认关闭，二者独立。可切换双手、支撑、部件轴和 COM，显隐不改变接触规则。`Physics panel` 只读显示编译值、单位及参数来源，`Parameter provenance` 显示覆盖历史；修改物理配置后需生成新包身份。

质量面板显示异常与准入原因，可跳转异常帧、查看原始物体叠加、首尾支撑及物体碰撞，各项含义见[质量说明](quality.md)。关闭的检查显示 `disabled`，不显示为通过。所有面板使用英文，旧中文依据仅在显示层翻译，封存文件和 hash 保持不变。

## 静态环境与交互物体

`scene.json` 的键见[共同数据格式](../formats.md#scenejson)。`environment` 统一保存桌面（`table`）、额外的盒状支撑（`support_<name>`）和固定的静态 mesh：每项具有固定世界位姿、box 尺寸或 visual／collision 资源、具名碰撞几何和接触参数。`contact_role=table` 标识桌面接触规则的适用集合；一般静态 mesh 使用 `environment`，不能据此扩大方法的碰桌失败规则。

`interaction_objects` 按完整物体组织 root、parts 和 joints。root 显式绑定 body／joint；hinge 保留 child-local axis／pivot、rest transform、物理参数、MJCF 名称和 `reference_key`。部件与关节 ID 全局唯一。`scoring_parts` 单独指定共同计分目标。MJCF 命名对所有数据集相同：部件 body 为 `object_<part>`，自由根关节为 `object_<root>_free`，物体关节为 `object_<joint>`，参考数组为 `joint_<joint>_rad`。

`parts`／`resources` 和 `reference.json.object_geometry.part_order`、`part_pos_m`／`part_quat_wxyz` 仅包含交互部件；环境不占跟踪列或可动自由度。原始配置仍保留在 `recipe`，源审计、支撑、碰撞及静置诊断保留其完整检查域，编译回读（`compiled`）也保留所有实际几何。固定源物体还须通过整个窗口的静止检查。

配置入口仍使用物体、支撑和桌面字段（`physical`、`scene.table`、`scene.supports`、`support`），由预处理出口统一分类。

## 预训练用手部运动

[独立手部 corpus](hand-motion.md) 从四数据集全部本地可用源录制导出手部参数与关键点，不受 manipulation included 清单限制。机器人参考和训练由外部方法负责。
