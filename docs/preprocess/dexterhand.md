# DexterHand 预处理

DexterHand 使用共同 `preprocess-human-demo` 入口和流水线，输出与其他数据集相同的 demo 包（[格式](../formats.md#demo)）。当前配置在[序列清单](../../suites/v0.0/preprocess/dexterhand/sequences.yaml)：10 条 20 s 片段，每条固定一个 session 的 60 Hz 源帧窗口、左手和一个刚体。原始数据准备见[下载说明](../dataset/dexterhand.md)，片段的选取依据见 `agents/journals/2026-11-14/02-plan-dexterhand-clips.md`。配置纳入不替代生成包的质量、碰撞及准入诊断。

## 环境与运行

先按 [README](../../README.md#full-datasets) 安装 bench 环境与数据集 extra，以下命令使用同一解释器。

```bash
export H2R_DEXTERHAND_ROOT=/path/to/dexterhand   # 直接包含 <session>-fps_{20,60}.npz
export H2R_MANO_ROOT=/path/to/mano

uv run --no-sync h2r-bench preprocess-human-demo suite_version=v0.0 dataset=dexterhand profile=Cuboid_00_16200

# 读取 dexterhand/sequences.yaml 的 included，逐条生成。
uv run --no-sync h2r-bench preprocess-human-demo suite_version=v0.0 dataset=dexterhand batch=true
```

profile 名为 `<session>_<60 Hz 起始帧>`。输出在 `runs/preprocess/demos/dexterhand/<profile>/<配方 key 前 12 位>/`；具体路径由命令打印。每个 session 需同时具备 60 Hz 与 20 Hz 文件。

## 时钟与窗口

- 读取 60 Hz 版本，零基源帧，`source_time_s = frame/60`。官方生成脚本对 20 Hz 重建平滑后插值得到 60 Hz，不是原生 60 Hz 观测。
- 读取时核对 60 Hz 帧数为 20 Hz 的 3 倍、`index_init_frame` 也为 3 倍，据此记录 60 Hz 帧 `3k` 对应 20 Hz 帧 `k`；`reference.json.source.frame_convention` 保存窗口对应的 20 Hz 帧范围，两份源文件的 hash 都进入包身份。
- 窗口不能跨官方 `index_init_frame` 分段起点，窗口内每帧物体都须可见（平移不等于 `invalid_point_value`），手形参数须保持常量；否则报错，不丢帧、不补帧。
- 默认输出共同 30 Hz 网格：20 s 窗口（1200 个源帧）得到 600 帧，末尾不足一个周期的尾段按[时钟规则](oakink2.md#统一频率与坐标)记录。默认无平滑、无变速。

## 坐标、MANO 与物体几何

约定以官方 [`Dataset/visualize.py`（提交 `2408390`）](https://github.com/PKU-MoCCA/dextercap/blob/2408390de29298f391400ebd545ff8ded9fa9714/Dataset/visualize.py) 为准。

- 源坐标为右手系、−Z 朝上、单位为米。源到基准系为绕 X 轴旋转 180°：`(x,y,z) → (x,-y,-z)`，手与物体使用同一变换，记录在 `reference.json.coordinates.source_to_benchmark`。
- 只有左手，`task.hand_sides` 为 `[left]`；参考与源参考中都没有右手数组，任务声明右手时预处理拒绝。左手 MANO 按 `use_pca=False`、`flat_hand_mean=True` 解释，左手 shapedirs 不做 x 方向镜像修正（与官方查看器相同）。
- 官方姿态先以零全局旋转和零平移求顶点，再绕**源原点**旋转：`world = R·v + t`。因此读取时取全局旋转 `R` 为绝对腕旋转，腕位置为 `R·j0 + t`（`j0` 为对应手形的零姿态腕关节），转为[共同 MANO 约定](../formats.md#mano-约定)后由共同 decoder 解码。对全部 10 条片段，共同解码的手顶点与官方公式结果之差不超过 1e-7 m。
- 发布不含物体网格；按 metadata 的 `object_class`、`object_size` 生成闭合网格，中心在物体原点，旋转或拉伸轴为局部 Y，圆周点为 `(r cos θ, y, r sin θ)`：Cuboid 为全尺寸长方体；Cylinder、Plate 为 `[直径, 高]` 的 64 边棱柱；Ring 为 `[外径, 内径, 高]` 的 64 边环；Prism 为 `[底边, 高]` 的正三棱柱，顶点角度 `2πi/3 + π/6 + π`。物体 YAML 的 `primitive` 显式写出类别与尺寸，读取时与 metadata 逐项核对。网格无源外观，封存为 untextured。

## 物理参数与场景

`objects/` 中每个 session 一份名义物理：质量由 Agent 按物体类别与尺寸填写（平均密度约 400–640 kg/m³），质心在原点，惯量为生成网格的均匀实体惯量按名义质量缩放；配置保存源 NPZ 的 SHA-256、`benchmark_nominal` 与依据。它们不是 DexterHand 测量值，该数据集与论文均未给出物体材料或质量。Cuboid、Cylinder、Plate、Prism 的 CoACD 结果为单个凸块；Ring 为 24 个凸块，中孔保持空。

DexterHand 没有桌面，物体全程由手托住。共同格式与评估要求 `environment.table`，因此每条序列使用名义地面：顶面位于窗口内手与物体最低顶点下方 0.30 m，XY 覆盖两者全窗口范围并各向外扩 0.30 m。示范不接触它；物体脱手时落在其上。下落距离约 0.3–0.4 m，小于评估物体偏离终止的阈值（`termination.object_deviation_m`，默认 1.0 m），因此掉落不会提前结束该 seed，rollout 继续到共同终点，失败由共同指标记录。没有静置阶段，未配置自由静置检查（显示 disabled）。接触摩擦、碰撞分解配方和物理步长都沿用[共同场景默认值](../../suites/v0.0/preprocess/scene_defaults.yaml)。默认开启逐输出帧物体与桌面碰撞诊断。

## 任务范围与已知限制

本任务变体是**左手、单刚体手内运动复现**：片段从物体已在手中开始，到仍在手中结束，没有抓取建立和放下阶段（[初始化规则](../evaluation-protocol.md#初始化与初始帧碰撞检查)）。片段长 20 s，手内累计转动远大于其他数据集的片段，汇总时可能需要单独分组。源重建存在约 3–6 mm 的起始指尖嵌入，部分 session 最深约 19 mm；嵌入只影响人手参考，不进入物体目标。圆柱、圆盘、圆环、棱柱有几何对称性，源姿态可能沿对称轴跳变，所选窗口已避开检测到的单帧跳变；共同计分不处理对称等价姿态。

10 条 included 均已由流水线生成并通过 readiness；其中 3 条带 `unreliable_required_velocity` 告警（各 1–2 个快速转动区间），不阻断准入。左手 Sharpa 机器人包与这些 demo 的任务装配已检查；机器人控制评估尚未运行。

## 查看

```bash
uv run --no-sync h2r-bench view-human-demo \
  bundle=/path/to/demo viewer.host=127.0.0.1 viewer.port=11111
```

多条示范使用 `collection=` 清单，见[示范回放](README.md#示范回放)。该服务只回放参考和显示封存物理，不推进控制评估。
