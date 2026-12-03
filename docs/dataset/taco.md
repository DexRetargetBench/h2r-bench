# TACO 数据下载

> 一键下载首选 [`h2r-bench download-data`](hf.md)；本页保留逐步下载与核对细节。

TACO 官方发布以 CC BY 4.0 许可共享（署名：Liu et al., CVPR 2024）。

下载 [TACO 官方发布库](https://huggingface.co/datasets/leolyliu/TACO/tree/main)的完整 **V1**：2317 条序列、151 种动作组合、206 个物体模型。官网 OneDrive 入口是 244 条序列的预发布版，此处不使用。文件说明见[官方仓库](https://github.com/leolyliu/TACO-Instructions)。

默认只下载双手／物体轨迹、物体模型及相机参数，不下载 RGB、深度、去标记点视频或 2D segmentation。

| 文件 | 内容 | 压缩大小约 |
| --- | --- | --- |
| `Hand_Poses.zip` | 双手 MANO 姿态、平移与手形 | 14.19 GiB |
| `Object_Poses.zip` | 工具和被操作物体的位姿 | 32.75 MiB |
| `Object_Models.zip` | 206 个物体网格 | 404.56 MiB |
| `Allocentric_Camera_Parameters.zip` | 第三人称相机参数 | 7.59 MiB |
| `Egocentric_Camera_Parameters.zip` | 第一人称相机参数 | 17.82 MiB |

五个 ZIP 共约 **14.64 GiB**，解压后约 **25.18 GiB**；保留压缩包时建议预留 **50 GiB**，预处理产物另算。

## 下载与解压

下面的变量仅用于本页命令，按实际数据目录设置。在已安装 `uv` 的机器上执行：

```bash
export TACO_ROOT=/path/to/taco
export TACO_REV=fa8ed8b4cf5d46949b90ef852128811a2854066a

uvx --from huggingface_hub hf download leolyliu/TACO \
  Hand_Poses.zip Object_Poses.zip Object_Models.zip \
  Allocentric_Camera_Parameters.zip Egocentric_Camera_Parameters.zip \
  --repo-type dataset --revision "$TACO_REV" \
  --local-dir "$TACO_ROOT/archives"

for name in Hand_Poses Object_Poses Object_Models \
            Allocentric_Camera_Parameters Egocentric_Camera_Parameters
do
  unzip -n "$TACO_ROOT/archives/$name.zip" -d "$TACO_ROOT"
done
```

下载本身无需安装 PyTorch、CUDA 或官方可视化环境；完整性校验可对照官方文件元数据中的 LFS SHA-256。

另保存官方 [`data_lists/`](https://github.com/leolyliu/TACO-Instructions/tree/fd3b5a6b39565ca6935a91d35d5e91dde03c5142/data_lists) 中的四份 TXT：完整序列、train/test 划分、第一人称视频可用序列、去标记点视频可用序列。源数据划分不直接定义 bench 的实验划分。

主要目录为：

```text
$TACO_ROOT/
  archives/
  Hand_Poses/<triplet>/<sequence>/
    left_hand.pkl
    left_hand_shape.pkl
    right_hand.pkl
    right_hand_shape.pkl
  Object_Poses/<triplet>/<sequence>/
    tool_<id>.npy
    target_<id>.npy
  object_models_released/<id>_cm.obj
  Allocentric_Camera_Parameters/
  Egocentric_Camera_Parameters/
```

模型包实际解压目录是 `object_models_released/`。解码人手时复用已有的 `MANO_LEFT.pkl`、`MANO_RIGHT.pkl`，获取方式见 [MANO 下载说明](arctic.md#解码人手时mano-模型)。数据下载完成不表示已具备共同物理场景或评估支持。
