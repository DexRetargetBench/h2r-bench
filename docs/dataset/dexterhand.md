# DexterHand 数据下载

> 一键下载首选 [`h2r-bench download-data`](hf.md)；本页保留逐步下载与核对细节。
DexterHand 是 [DexterCap](https://pku-mocca.github.io/Dextercap-Page/) 采集系统发布的人手与物体交互数据，下载入口为 [Hugging Face 官方数据仓库](https://huggingface.co/datasets/pku-mocca/DexterHand)。数据卡标注许可为 `Apache-2.0`；MANO 模型遵循其单独许可。

本页固定数据版本 `b396b1356f2c786054e41391291172cf5d1e960d`，选择以下 **7 个刚体采集 session**，各保留 20 Hz 和 60 Hz 两个版本。该发布版本另有二阶魔方 `RubiksCube_00`，不在本页下载范围内。

| Session | 物体 |
| --- | --- |
| `Cuboid_00` | 长方体 |
| `Cuboid_01` | 薄长方体 |
| `Cuboid_02` | 立方体 |
| `Cylinder_00` | 圆柱 |
| `Plate_00` | 圆盘 |
| `Prism_00` | 三棱柱 |
| `Ring_00` | 圆环 |

文件名为 `<session>-fps_<20或60>.npz`，共 **14 个 NPZ**，另保存官方 `README.md`。20 Hz 文件约 **45.60 MB**，60 Hz 文件约 **136.75 MB**，合计约 **182.35 MB（173.90 MiB）**。同一 session 的两个频率版本不是两段独立示范；一个 session 是长录制，可能包含多个动作片段。

根据官方 [生成脚本](https://github.com/PKU-MoCCA/dextercap/blob/main/Dataset/generate_dataset.py)，60 Hz 版本经过对 20 Hz 重建结果的平滑与插值，不代表原生 60 Hz 观测。保留两个版本用于核对处理差异；用于共同任务时应明确选定一个版本并保留其处理来源。

## 下载

下面的变量仅用于本页命令，按实际数据目录设置。在已安装 `uv` 的机器上执行：

```bash
export DEXTERHAND_ROOT=/path/to/dexterhand
export DEXTERHAND_REV=b396b1356f2c786054e41391291172cf5d1e960d

uvx --from huggingface_hub hf download pku-mocca/DexterHand \
  Cuboid_{00,01,02}-fps_{20,60}.npz \
  {Cylinder,Plate,Prism,Ring}_00-fps_{20,60}.npz \
  README.md \
  --repo-type dataset --revision "$DEXTERHAND_REV" \
  --local-dir "$DEXTERHAND_ROOT"
```

命令使用 Bash 的花括号展开，明确列出所选文件。该版本为公开数据，无需申请访问权限。下载工具使用独立环境，无需安装官方重建或可视化环境。

NPZ 文件可以直接读取，无需解压。下载后应得到上述 7 个 session 的两套频率文件及 `README.md`；NPZ 的 SHA-256 可与该版本官方文件元数据中的 LFS SHA-256 对照。

## 必需数据与模型

每个 NPZ 同时提供人手参数、物体轨迹和元数据：

| 字段 | 内容 |
| --- | --- |
| `hand_translations`、`hand_orientations_axis_angle` | 人手全局平移与轴角旋转 |
| `hand_poses`、`hand_shapes` | 45 维手指轴角参数与 10 维 MANO 形状参数 |
| `object_translations`、`object_orientations_quat_xyzw` | 物体位置与 `xyzw` 四元数 |
| `metadata` | 采集名称、帧率、分段起点、无效位置标记、物体类别与尺寸 |

人手按官方 [查看器](https://github.com/PKU-MoCCA/dextercap/blob/main/Dataset/visualize.py) 的左手 MANO 约定解码：`is_rhand=False`、`use_pca=False`、`flat_hand_mean=True`。需要 `MANO_LEFT.pkl`，可复用已有模型；获取方式见 [MANO 下载说明](arctic.md#解码人手时mano-模型)。

刚体几何由 `metadata.object_class`、`metadata.object_size` 和官方查看器中的构造约定确定，无需另下载扫描网格包。尺寸单位为米；各形状的尺寸含义及局部轴向须按官方定义处理。物理评估所需的质量、惯量、摩擦与支撑条件需另外定义并记录来源。

官方发布的是最终重建参数，不包含重跑采集流程所需的原始多视角视频或中间 3D marker 轨迹。数据字段说明见 [官方数据卡](https://huggingface.co/datasets/pku-mocca/DexterHand/blob/b396b1356f2c786054e41391291172cf5d1e960d/README.md)。

## 片段与有效性

`metadata.index_init_frame` 标记新序列的起始帧；物体缺失时，`object_translations` 使用 `metadata.invalid_point_value` 标记，所选版本为 `[-1000, -1000, -1000]`。筛选动作时应保留源帧与时钟，避免跨序列边界或无效区间插值。

下载完成仅准备了源示范。所选片段、参考转换、生成的物体几何与名义物理见 [DexterHand 预处理](../preprocess/dexterhand.md)；任务只含左手，使用单左手机器人包（`prepare-suite` 按 demo 的参与手自动准备；单独准备时用 `prepare-robot 'hands=[left]'`）。
