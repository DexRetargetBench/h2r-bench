# 本机 codebase 位置

本文件记录当前开发机器的仓库导航，便于 Agent 找到正确的 checkout；路径存在不代表方法、依赖或任务已可运行。这里的绝对路径不是公共配置默认值，实际运行通过不提交的本地配置或环境变量指定。

## Benchmark 与 baseline fork

Benchmark 仓库：[h2r_bench](/home/openpai/mingrui/research/physics_retarget/h2r_bench)。

Baseline fork 的本地根目录：

```text
/home/openpai/mingrui/research/physics_retarget/h2r_bench_baselines/
```

| 方法 | 本地 fork checkout | GitHub origin |
| --- | --- | --- |
| SPIDER | [spider](/home/openpai/mingrui/research/physics_retarget/h2r_bench_baselines/spider) | [dex-synth/spider](https://github.com/dex-synth/spider) |
| REGRIND | [regrind](/home/openpai/mingrui/research/physics_retarget/h2r_bench_baselines/regrind) | [dex-synth/regrind](https://github.com/dex-synth/regrind) |
| DexMachina | [dexmachina](/home/openpai/mingrui/research/physics_retarget/h2r_bench_baselines/dexmachina) | [dex-synth/dexmachina](https://github.com/dex-synth/dexmachina) |
| ManipTrans | [ManipTrans](/home/openpai/mingrui/research/physics_retarget/h2r_bench_baselines/ManipTrans) | [dex-synth/ManipTrans](https://github.com/dex-synth/ManipTrans) |
| ConTrack | [ConTrack](/home/openpai/mingrui/research/physics_retarget/h2r_bench_baselines/ConTrack) | [dex-synth/ConTrack](https://github.com/dex-synth/ConTrack) |
| FlashDexRetarget | [FlashDexRetarget](/home/openpai/mingrui/research/physics_retarget/h2r_bench_baselines/FlashDexRetarget) | [dex-synth/FlashDexRetarget](https://github.com/dex-synth/FlashDexRetarget)（上游 Holiday-Robot，remote `upstream`；H2R 适配已合入 `main`） |
| CHORD | [video_to_data](/home/openpai/mingrui/research/physics_retarget/h2r_bench_baselines/video_to_data) | [dex-synth/video_to_data](https://github.com/dex-synth/video_to_data) |

CHORD 位于 `video_to_data` 仓库，主要方法目录为 `robotic_grounding/`，不要按方法名猜测一个 `chord/` checkout。目录名大小写按表中实际路径使用。

## Benchmark 参考 codebase

| 项目 | 本地 checkout | 官方源码 |
| --- | --- | --- |
| [Video to Data (V2D) Challenge](https://nvidia-isaac.github.io/video_to_data/v2d_challenge/) | [chord](/home/openpai/mingrui/research/physics_retarget/baselines/chord) | [nvidia-isaac/video_to_data](https://github.com/nvidia-isaac/video_to_data) |

`baselines/chord/` 复用比赛页面所链接的官方 Starter Toolkit checkout，作为 benchmark 参考 codebase，不属于 baseline；CHORD baseline 接入仍使用上表的 `h2r_bench_baselines/video_to_data/` fork。

## 与其他 checkout 的区别

- `/home/openpai/mingrui/research/physics_retarget/baselines/` 存放原始上游 clone，用于需要时的参考对照；其中 `chord/` 的当前用途见上方 benchmark 参考表。Baseline 接入优先定位上表的 `h2r_bench_baselines/` fork，不在两套 checkout 间静默切换。
- 自有方法 codebase：[LeanRetarget](/home/openpai/mingrui/research/physics_retarget/lean-retarget)，Python 包为 `leanretarget`。旧 `physics-retarget-bench` 路径保留历史运行入口，不是当前源码 checkout。它与其他方法一样作为外部方法接入，不提供 bench 的隐式私有模块依赖。
- 上表仅提供位置，不授权修改这些仓库。外部修改遵循 [integrations.md](../rules/integrations.md) 及会话中已有的明确授权。

## 使用时核对

进入目标目录后按需核对 Git 根目录、`origin`、源码版本与工作树，避免将上游 clone、fork 或另一个 worktree 混淆；本文件不固定易变分支和 commit。

```bash
git rev-parse --show-toplevel
git remote get-url origin
git status --short
git rev-parse HEAD
```

方法与数据优先级见[实施计划](../journals/2026-10/2026-10-11/02-plan-arctic-baseline-benchmark.md)。ARCTIC 数据、MANO 资产、checkpoint、设备和 Python 环境的位置须在实际使用时核对并配置，不从仓库路径推断它们已经齐备。
