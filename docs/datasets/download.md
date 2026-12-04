# One-command data download

`h2r-bench download-data` fetches the official raw data of TACO, OakInk2 and DexterHand directly from their Hugging Face repositories at pinned revisions; the bench does not mirror any data.

```bash
# Large: taco ~14.6 GiB, oakink2 ~34.4 GiB; archives are extracted and deleted
uv run --extra data h2r-bench download-data --dataset taco dexterhand
```

`--dataset` defaults to all three. Everything goes under `./h2r-data` (change with `--dest`):

```text
h2r-data/
└── raw/<dataset>/   # official raw data
```

After the download, set `H2R_<DATASET>_ROOT=h2r-data/raw/<dataset>` and `H2R_MANO_ROOT` (the command prints them), then run [preprocessing](../preprocess.md) or `prepare-suite` directly. A completed download is not fetched again. Where `huggingface.co` is unreachable, set `HF_ENDPOINT` to a Hugging Face mirror.

| Dataset | License | Raw data source |
| --- | --- | --- |
| TACO | CC BY 4.0 (stated in the [TACO-Instructions README](https://github.com/leolyliu/TACO-Instructions#license)) | [leolyliu/TACO](https://huggingface.co/datasets/leolyliu/TACO) |
| OakInk2 | CC BY-SA 4.0 | [kelvin34501/OakInk-v2](https://huggingface.co/datasets/kelvin34501/OakInk-v2) |
| DexterHand | Apache-2.0 | [pku-mocca/DexterHand](https://huggingface.co/datasets/pku-mocca/DexterHand) |

ARCTIC and HOT3D require registration on their own websites, see [arctic.md](arctic.md) and [hot3d.md](hot3d.md). The MANO model is not part of any download. The pinned revisions are in `RAW_SOURCES` of `src/h2r_bench/data/download.py` and on the dataset pages; update both together.
