# HOT3D 数据下载

默认下载完整 HOT3D 录制的公开手物 GT、配套元数据和物体资产，不下载图像或 MPS 数据。使用 [HOT3D 官方 Toolkit](https://github.com/facebookresearch/hot3d) 的下载器；HOT3D-Clips 是固定 5 秒且包含图像的另一套发布格式，此处不使用。

| 数据组 | 内容 | v4 压缩大小约 |
| --- | --- | --- |
| Aria：`ground_truth` + `hand_data` | 136 条录制的物体位姿、双手 MANO／UmeTrack、相机参数、质量 masks 等 | 1.49 GiB |
| Quest3：`ground_truth` + `hand_data` | 158 条录制的同类标注 | 0.84 GiB |
| Assets：`assets` | 33 个刚体物体的 GLB 网格、材质与 `instance.json` | 0.15 GiB |

合计约 **2.48 GiB**，解压后约 **8.31 GiB**，建议预留 **12 GiB**。官方 test 参与者没有公开手物 GT，下载时排除；这里的 train／test 是源数据发布分区，不定义 bench 的实验划分。

## 获取下载链接清单

在 [HOT3D 官网](https://www.projectaria.com/datasets/hot3D/)阅读并接受数据许可，通过邮箱登记，点击 Aria、Quest 和 Assets 的下载按钮，分别保存：

- `Hot3DAria_download_urls.json`
- `Hot3DQuest_download_urls.json`
- `Hot3DAssets_download_urls.json`

这些 JSON 是下载链接清单，不是数据本身。官方说明链接有效期为 14 天；失效后重新登记获取，不将带签名的清单提交到仓库。

## 下载与解压

下面两个变量仅用于本页命令，按实际数据目录和 toolkit checkout 设置：

```bash
export HOT3D_ROOT=/path/to/hot3d
export HOT3D_TOOLKIT=/path/to/hot3d-toolkit
mkdir -p "$HOT3D_ROOT/download_links"
# 将上面的三个 JSON 放入 "$HOT3D_ROOT/download_links/"

git clone https://github.com/facebookresearch/hot3d.git "$HOT3D_TOOLKIT"
cd "$HOT3D_TOOLKIT/hot3d/data_downloader"

uv run --no-project --python 3.12 --with requests==2.32.5 --with tqdm==4.67.1 python - <<'PY'
import json
import os
from pathlib import Path
from dataset_downloader_base import DatasetDownloaderBase

root = Path(os.environ["HOT3D_ROOT"])
test = {"P0004", "P0005", "P0006", "P0008", "P0016", "P0020"}
for device, filename in [
    ("assets", "Hot3DAssets_download_urls.json"),
    ("aria", "Hot3DAria_download_urls.json"),
    ("quest3", "Hot3DQuest_download_urls.json"),
]:
    cdn = root / "download_links" / filename
    data = json.loads(cdn.read_text())
    sequences = [s for s in data["sequences"] if s.split("_")[0] not in test]
    groups = ["assets"] if device == "assets" else ["ground_truth", "hand_data"]
    output = root if device == "assets" else root / device
    DatasetDownloaderBase(
        cdn_file=str(cdn), data_types=groups, sequences=sequences, overwrite=False,
    ).download_data(str(output))
    for sequence in sequences:
        folder = output / sequence
        status = json.loads((folder / ".download_status.json").read_text())
        if not all(status.get(g) is True for g in groups):
            raise RuntimeError(f"Incomplete download: {folder}")
        if device != "assets":
            metadata = json.loads((folder / "metadata.json").read_text())
            if metadata.get("have_hand_object_pose_gt") is not True:
                raise RuntimeError(f"Missing hand/object GT (v4): {folder}")
PY
```

下载器校验清单中的 SHA-1 并自动解压，无需安装 viewer、PyTorch 或 VRS。重跑会跳过已标记完成的数据组；中断的压缩包需重新下载，不支持字节级断点续传。上面的 GT 标志检查对应 v4。

主要目录为：

```text
$HOT3D_ROOT/
  download_links/
  assets/instance.json
  assets/<object_uid>.glb
  aria/<sequence>/
    metadata.json
    dynamic_objects.csv
    mano_hand_pose_trajectory.jsonl
    umetrack_hand_pose_trajectory.jsonl
    umetrack_hand_user_profile.json
    masks/
  quest3/<sequence>/  # 与 Aria 同类的手物标注和元数据
```

解码人手时复用已有的 `MANO_LEFT.pkl`、`MANO_RIGHT.pkl`，获取方式见 [MANO 下载说明](arctic.md#解码人手时mano-模型)。文件字段、坐标与时间约定见[官方数据教程](https://github.com/facebookresearch/hot3d/blob/main/hot3d/HOT3D_Tutorial.ipynb)。

下载完成后，固定 25 个来源片段的导入与共同场景生成见 [HOT3D 预处理](../preprocess/hot3d.md)。
