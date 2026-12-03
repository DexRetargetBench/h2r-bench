# TACO 预处理

TACO V1 使用共同 `preprocess-human-demo` 入口和流水线，输出与其他数据集相同的 demo 包（[格式](../formats.md#demo)）。当前配置在 [序列清单](../../suites/v0.0/preprocess/taco/sequences.yaml)，每个 profile 固定完整源序列、双手和 tool/target 两个物体。原始数据准备见 [下载说明](../dataset/taco.md)。配置纳入不替代生成包的质量、碰撞及准入诊断。

## 环境与运行

先按 [README](../../README.md#full-datasets) 安装 bench 环境与数据集 extra，以下命令使用同一解释器。

```bash
export H2R_TACO_ROOT=/path/to/taco
export H2R_MANO_ROOT=/path/to/mano

uv run --no-sync h2r-bench preprocess-human-demo suite_version=v0.0 dataset=taco profile=seq_20231002_063

# 读取 taco/sequences.yaml 的 included，逐条生成。
uv run --no-sync h2r-bench preprocess-human-demo suite_version=v0.0 dataset=taco batch=true
```

profile 使用 `seq_` 前缀，避免 Hydra 将仅含数字及下划线的源序列名解释成整数。输出在 `runs/preprocess/demos/taco/<profile>/<配方 key 前 12 位>/`；具体路径由命令打印。重复运行相同输入与实现复用已封存的包。

## 单位、时钟与 MANO

- 源物体 OBJ 为厘米，输出网格乘 `0.01`；物体位姿和 MANO 平移本身为米。源世界和 benchmark 均采用 Z 向上，不附加平移或旋转。
- 工具和目标是两个独立实例。源 ID 为 `tool_<mesh-id>`／`target_<mesh-id>`，物理 body 为 `tool`／`target`；即使共用一个网格 ID 也不合并实例。
- 物体数组为零基帧，手参数键从 `00001` 开始，对应关系显式保存。缺帧、手物长度不一致、非有限值或非法刚体变换会报错，不补帧或压缩时间。
- 源频率采用官方 `visualization.py` 的 30 Hz 约定，时长为 `(N-1)/30`。默认完整窗口、30 Hz 输出、无平滑、无变速。裁剪与重采样沿用公共源帧映射。
- TACO 固定版本的 `manopth` 默认 **`flat_hand_mean=True`**，官方 loader 使用 **`center_idx=0`**：先减去腕中心，再添加源平移。因此源参数（48 维轴角的绝对旋转、腕位置平移，世界系与基准系相同）本身就符合四个数据集共同的 [MANO 约定](../formats.md#mano-约定)，读取后只转成四元数，由共同 decoder 解码；不能使用其他 MANO 工程的默认值推断约定。
- 统一输出关节为 MANO 16 加五个指尖，指尖顶点为共同的 `744,320,443,554,671`，两只手相同；不使用官方的 `745,317,444,556,673`（左手中指 `445`），两种定义的指尖位置相差约 6 mm。顶点不重新排序。

约定来源为 [TACO-Instructions 固定提交](https://github.com/leolyliu/TACO-Instructions/tree/fd3b5a6b39565ca6935a91d35d5e91dde03c5142) 的 `dataset_utils/visualization.py`、`hand_pose_loader.py` 和随附 `manopth/manopth/manolayer.py`。源标注为 pickle，只读取可信的官方下载。

## 物理参数与适用范围

Agent 根据物体类别及完整网格尺度填写 `objects/` 中的名义质量；质心和完整惯量张量由全部源三角面的均匀薄壳积分计算，再按名义质量缩放。每个配置保存网格 SHA-256、`benchmark_nominal` 和具体依据。它们不是 TACO 测量值，也不是从跟踪误差拟合的参数；碰撞凸块不用于计算质量或惯量。

每条序列使用固定桌面：取两个完整网格首尾帧的最低底部高度再减 0.5 mm，XY 覆盖全序列几何范围并各向外扩 15 cm。该桌面是基于几何的名义支撑，源世界高度不必为零。桌面不会随输出帧、裁剪或方法改变。两个交互物体保留自由根，不因轨迹接近静止而固定。

接触摩擦、碰撞分解配方和物理步长（300 Hz）都沿用[共同场景默认值](../../suites/v0.0/preprocess/scene_defaults.yaml)，数据集与各序列均不覆盖。默认开启逐输出帧物体及桌面碰撞诊断，保留异常和准入原因；未配置的自由静置检查显示 disabled，不将其视为通过。所有值及覆盖来源可在统一 Viser 物理面板查看。

本任务变体是**双手、双刚体运动复现**。源动作名称保留，但没有额外生成液体、胶体、可切材料、螺钉螺纹或工具内部活动机构；不能将姿态回放或模型编译成功解释为完成这些原动作，也不等于机器人控制评估已通过。

## 同端口查看

将生成路径写入一个标签到路径的 YAML（相对路径相对于清单文件），再使用已有统一查看器：

```yaml
Screw - 20231102_066: /path/to/first/demo
Hit - 20231002_063: /path/to/second/demo
```

```bash
uv run --no-sync h2r-bench view-human-demo \
  collection=/path/to/collection.yaml viewer.host=127.0.0.1 viewer.port=11111
```

顶部 `Sequence` 切换示范。该服务只回放参考和显示封存物理，不推进控制评估。
