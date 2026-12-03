# 一键数据下载

`h2r-bench download-data` 一条命令拿到训练与评估所需的数据：TACO、OakInk2、DexterHand 的**官方原始数据**（直接从官方 Hugging Face 仓库按固定 revision 下载，bench 不镜像）和 bench 自己的**预处理产物**（demo 包与手部运动 corpus，托管在 [tatp/h2r-bench-data](https://huggingface.co/datasets/tatp/h2r-bench-data)）。所有文件按 `manifest.json` 的 sha256 校验。

```bash
uv sync --extra data          # 一次性安装 huggingface_hub

# 预处理 demo 包（h2r-demo-v1，直接喂训练；当前覆盖示例 sequence，完整集合随数据主机生成后更新）
uv run h2r-bench download-data

# 机器人无关的手部运动 corpus（export-hand-motions 的成品，供方法预训练）
uv run h2r-bench download-data --kind hand-corpus

# 原始数据（体积大：taco ~14.6 GiB、oakink2 ~34.4 GiB；自动解压并删除压缩包，可直接跑 preprocess / prepare-suite）
uv run h2r-bench download-data --kind raw --dataset taco dexterhand
```

下载根目录默认 `./h2r-data`（可用 `--dest` 改）：

```text
h2r-data/
├── raw/<dataset>/...                     # 官方原始数据（压缩包已自动解压并删除）
├── demos/<dataset>/<profile>/<recipe>/   # 封存的预处理 demo 包
└── hand-corpus/                          # clips/*.npz + corpus.json 等
```

下载完成后按提示设置环境变量（原始数据 → `H2R_<DATASET>_ROOT`；MANO 模型单独从[官网](https://mano.is.tue.mpg.de/)注册获取，设 `H2R_MANO_ROOT`）。demo 包用 `h2r_io.load_demo` 读取；评估用的 task 由 `prepare-suite` 从原始数据生成（身份由内容 hash 决定，与发布产物一致）。数据仓库的 `manifest.json` 记录当前实际覆盖的 sequence。

| 数据集 | 一键下载 | 许可 | 原始数据来源 |
| --- | --- | --- | --- |
| TACO | 原始 + 预处理 | CC BY 4.0（署名） | [leolyliu/TACO](https://huggingface.co/datasets/leolyliu/TACO) |
| OakInk2 | 原始 + 预处理 | CC BY-SA 4.0（署名 + 相同方式共享） | [kelvin34501/OakInk-v2](https://huggingface.co/datasets/kelvin34501/OakInk-v2) |
| DexterHand | 原始 + 预处理 | Apache-2.0 | [pku-mocca/DexterHand](https://huggingface.co/datasets/pku-mocca/DexterHand) |

ARCTIC 与 HOT3D 按各自官网的注册流程获取，见 [arctic.md](arctic.md) 与 [hot3d.md](hot3d.md)。MANO 模型本体不在任何下载内容中。

## 发布与更新（维护者）

在有完整数据的机器上重新生成并发布预处理产物：

```bash
# 1. 生成/更新预处理产物（demo 包在 <output_root>/demos/，默认 runs/preprocess/）
uv run h2r-bench prepare-suite suite_version=<version> suite=default   # v0.0 在 tag suite/v0.0 上运行

# 2. 打包内容 + manifest
uv run python release/hf_data.py --output ../h2r-bench-data --demos-root runs/preprocess \
    --hand-corpus /path/to/hand-corpus

# 3. 上传
uvx --from huggingface_hub hf upload tatp/h2r-bench-data ../h2r-bench-data --repo-type dataset
```

固定 revision 与文件选择记录在 `src/h2r_bench/data/download.py` 的 `RAW_SOURCES`，与各数据集下载页（[taco.md](taco.md)、[oakink2.md](oakink2.md)、[dexterhand.md](dexterhand.md)）保持一致；官方仓库变更时两边同步更新。
