# OakInk2 数据下载

> 一键下载首选 [`h2r-bench download-data`](hf.md)；本页保留逐步下载与核对细节。
默认下载双手与物体轨迹、任务信息和物体资产，不下载图像。数据来自 [OakInk2 官方发布库](https://huggingface.co/datasets/kelvin34501/OakInk-v2)。数据卡标注许可为 `CC BY-SA 4.0`。

| 文件 | 内容 | 大小约 |
| --- | --- | --- |
| `anno_preview/*.pkl` | 627 条序列的双手 MANO、人体 SMPL-X、物体／部件位姿与源帧编号 | 34.13 GiB |
| `object_repair.tar` | 修复版物体网格与物体描述 | 133.2 MiB |
| `object_affordance.tar` | 物体功能标签、部件层级与部件网格 | 162.1 MiB |
| `program.tar` | 任务目标、动作片段、文字描述与依赖关系 | 3.4 MiB |

上述文件共约 **34.43 GiB**，建议预留 **40 GiB**。不需要 `data/` 图像、`object_raw.tar`、`object_preview.tar` 或 `program_extension.tar`；后者仅在使用对应扩展功能时另行获取。

## 下载

下面的 `OAKINK2_ROOT` 为示例下载目录，按实际机器设置，仅用于本页命令。

在已安装 `uv` 的机器上运行以下命令。先读取完整文件清单，再逐文件下载并校验 SHA-256。中断后可重新运行，复用已完成的文件并继续下载。

```bash
export OAKINK2_ROOT=/path/to/oakink2

uv run --no-project --python 3.12 --with huggingface_hub==2.4.0 python - <<'PY'
import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from huggingface_hub import HfApi, hf_hub_download

repo = "kelvin34501/OakInk-v2"
revision = "21705616140d726607027e70d58b7837f442ffd8"
assets = {"object_repair.tar", "object_affordance.tar", "program.tar"}
info = HfApi().dataset_info(repo, revision=revision, files_metadata=True, token=False)
files = [f for f in info.siblings
         if f.rfilename.startswith("anno_preview/") or f.rfilename in assets]

def download(file):
    path = hf_hub_download(
        repo, file.rfilename, repo_type="dataset", revision=revision,
        local_dir=os.environ["OAKINK2_ROOT"], token=False,
    )
    with open(path, "rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != file.lfs.sha256:
        raise RuntimeError(f"SHA-256 mismatch: {file.rfilename}")
    print(f"Verified: {file.rfilename}", flush=True)

with ThreadPoolExecutor(max_workers=8) as pool:
    list(pool.map(download, files))
print(f"Verified {len(files)} files.")
PY
```

该版本应得到 **630 个文件**：627 个 `.pkl` 和 3 个 `.tar`。不要直接运行上游的无筛选下载脚本，否则会同时下载图像。

## 解压与使用

轨迹 `.pkl` 无需解压，只解压三个资产包：

```bash
for archive in object_repair object_affordance program; do
  tar -xf "$OAKINK2_ROOT/$archive.tar" -C "$OAKINK2_ROOT"
done
```

解压后主要目录为：

```text
$OAKINK2_ROOT/
  anno_preview/<sequence>.pkl
  object_repair/obj_desc.json
  object_repair/align_ds/
  object_affordance/
  program/task_target.json
  program/program_info/
```

解码手部关节和网格时，可复用 ARCTIC 已下载的 `MANO_LEFT.pkl`、`MANO_RIGHT.pkl`，获取方式见 [MANO 下载说明](arctic.md)。只处理双手与物体轨迹不需要 SMPL-X 人体模型；文件字段和读取接口见 [官方 Toolkit](https://github.com/oakink/OakInk2)。

源数据准备后，按 [OakInk2 预处理](../preprocess/oakink2.md) 生成统一频率参考或已配置的物理候选。数据文件完整不表示全部序列都具备物理任务支持。
