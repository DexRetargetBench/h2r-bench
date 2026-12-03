# ARCTIC 数据下载

默认只准备轨迹和配套元数据，不下载 RGB。本文统一维护 ARCTIC 与所需 MANO 模型的下载、解压和路径设置；预处理与查看命令分别见[预处理说明](../preprocess/README.md)和 [RGB 查看](../preprocess/arctic-rgb.md)。

## 默认：轨迹与元数据

先在 [ARCTIC 官网注册](https://arctic.is.tue.mpg.de/register.php)并接受数据许可，再打开以下官方下载链接，按页面提示登录并保存 ZIP：

| 文件 | 大小约 | 内容 |
| --- | --- | --- |
| [raw_seqs.zip](https://download.is.tue.mpg.de/download.php?domain=arctic&resume=1&sfile=arctic_release/c7216c3b205186106a1f8326ed7b948f838e4907e69b21c8b3c87bb69d87206e/v1_0/data/raw_seqs.zip) | 215 MiB | 双手 MANO、全身 SMPL-X、物体与相机的参数轨迹 |
| [meta.zip](https://download.is.tue.mpg.de/download.php?domain=arctic&resume=1&sfile=arctic_release/c7216c3b205186106a1f8326ed7b948f838e4907e69b21c8b3c87bb69d87206e/v1_0/data/meta.zip) | 91 MiB | 物体网格、相机参数、RGB 同步偏移等元数据 |

默认不需要 `images`、`cropped_images`、训练 splits、图像特征、预训练权重或原始 MoCap 文件。上述链接来自[官方文件清单](https://github.com/zc-alexfan/arctic/blob/49f3eb4b7f01663172576357bb3d95695d7a7689/bash/assets/urls/misc.txt)。

将两个 ZIP 放到目标机器，修改下面的路径后解压到同一目录：

```bash
export H2R_ARCTIC_ROOT=/path/to/arctic/unpack/arctic_data/data
mkdir -p "$H2R_ARCTIC_ROOT"
unzip /path/to/downloads/raw_seqs.zip -d "$H2R_ARCTIC_ROOT"
unzip /path/to/downloads/meta.zip -d "$H2R_ARCTIC_ROOT"
```

解压后应有：

```text
$H2R_ARCTIC_ROOT/
  raw_seqs/<subject>/<sequence>.mano.npy
  raw_seqs/<subject>/<sequence>.object.npy
  raw_seqs/<subject>/<sequence>.smplx.npy
  raw_seqs/<subject>/<sequence>.egocam.dist.npy
  meta/misc.json
  meta/object_vtemplates/<object>/
    bottom.obj
    top.obj
    object_params.json
```

`<object>` 是 sequence 名称的第一个下划线前部分，例如 `notebook_use_02` 对应 `notebook`。`H2R_ARCTIC_ROOT` 推荐直接指向含 `raw_seqs/` 和 `meta/` 的目录；预处理与 RGB 工具也兼容其上层含 `unpack/arctic_data/data/` 的下载根目录。

## 解码人手时：MANO 模型

只读取参数轨迹无需额外模型。运行 `preprocess-human-demo` 解码人手关节和网格时，还需在 [MANO 官网](https://mano.is.tue.mpg.de/)注册、接受许可并下载 `mano_v1_2.zip`。当前 bench 不需要下载 SMPL-X 人体模型。

```bash
unzip /path/to/downloads/mano_v1_2.zip -d /path/to/body_models
export H2R_MANO_ROOT=/path/to/body_models/mano_v1_2/models
```

确认该目录直接包含 `MANO_LEFT.pkl` 和 `MANO_RIGHT.pkl`。完整物理场景还需要独立的 ArtiGrasp 物理资产，它不在 ARCTIC 发布包中，见 [ARCTIC 接入与固定场景](../preprocess/arctic.md#数据与序列配置)。

## 可选：按序列下载 RGB

需要对照真人手物交互时，再下载对应序列。官方发布的是 JPG 帧序列：视角 `0` 为第一人称，`1–8` 为外部相机。Bench 使用[官方原始分辨率图像包](https://github.com/zc-alexfan/arctic/blob/49f3eb4b7f01663172576357bb3d95695d7a7689/bash/assets/urls/images.txt)，不是 `cropped_images`。

先完成上面的轨迹与元数据准备。在已配置基础 `uv` 环境的仓库根目录执行：

```bash
uv run --no-sync h2r-bench download-arctic-rgb \
  --arctic-root "$H2R_ARCTIC_ROOT" \
  --subject s07 --sequence notebook_use_02 \
  --archive-dir /path/to/arctic/downloads/data/images_zips
```

交互终端会提示输入 ARCTIC 邮箱和密码，密码不显示、不保存到文件。也可由调用进程提供 `ARCTIC_USERNAME`、`ARCTIC_PASSWORD` 环境变量；不要把密码写进命令参数、`.bashrc` 或仓库。

命令只下载指定序列，归档保存为 `<archive-dir>/<subject>/<sequence>.zip`，原图解压到：

```text
$H2R_ARCTIC_ROOT/images/<subject>/<sequence>/<view>/<image_id>.jpg
```

完整本地图像或已有 ZIP 会复用；下载与解压检查通过后才发布图像目录，并在归档旁记录来源和 SHA-256。若已有不完整图像目录，先将它移开，再重跑解压。

数据根目录以只读方式挂载时，在宿主的可写数据目录下载。下载完成后，按 [RGB 查看说明](../preprocess/arctic-rgb.md)生成视频并查看；此下载步骤不需要 FFmpeg、MANO 或仿真器。
