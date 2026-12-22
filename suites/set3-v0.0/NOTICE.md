# Licenses of the set3-v0.0 data

The segment lists (`preprocess/<dataset>/segments/`), the object files (`preprocess/<dataset>/objects/`) and
`preprocess/dexify/source.json` are derived from [Dexify](https://huggingface.co/datasets/sanbens/Dexify) at revision
`ed0f452`: its clip ids, the clip windows found in the source data, its support disks and its object masses. They are
not under the repository's Apache license. Each dataset's files keep the license of its Dexify subset, which is the
license of the source dataset:

| Files | License | Source dataset |
| --- | --- | --- |
| `preprocess/taco/` | CC BY 4.0 | [TACO](https://github.com/leolyliu/TACO-Instructions) |
| `preprocess/oakink2/` | CC BY-SA 4.0 | [OakInk2](https://github.com/oakink/OakInk2) |
| `preprocess/hot3d/` | CC BY-NC-SA 4.0 | [HOT3D](https://www.projectaria.com/datasets/hot3D/) |
| `preprocess/hrdexdb/` | CC BY-NC 4.0 | [HRDexDB](https://huggingface.co/datasets/HRDexDB/HRDexDB) |
| `preprocess/dexcanvas/` | ODbL 1.0 | [DexCanvas](https://huggingface.co/datasets/Dex-GEM/DexCanvas) |

`preprocess/dexify/source.json` lists clip ids of every Dexify subset; each id keeps its subset's license. When you
use these files, attribute Dexify and the source dataset.
