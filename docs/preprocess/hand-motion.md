# 独立手部运动 corpus

`export-hand-motions` 导出与机器人无关的手部运动，供外部方法预训练。它扫描 ARCTIC、OakInk2、HOT3D、TACO 的全部本地可用源录制，不读取 manipulation 的 `included` 清单，也不依赖物体模型。镜像、合成、机器人标定、IK、奖励与训练留在方法 codebase。

实现集中在 `src/h2r_bench/preprocess/hand_motion/`：`sources.py` 负责源盘点与读取，`export.py` 负责质量分段、解码与导出。各数据集的原生参数先由 `preprocess/mano.py` 换算到共同的 [MANO 约定](../formats.md#mano-约定)，再由 `h2r_io/mano.py` 中唯一的 decoder 解码，与 `preprocess-human-demo` 使用同一实现。`__main__.py` 提供 `python -m h2r_bench.preprocess.hand_motion` 入口，与下述 CLI 使用相同参数和实现。

```bash
uv run h2r-bench export-hand-motions \
  --arctic-root /path/to/arctic --oakink2-root /path/to/oakink2 \
  --hot3d-root /path/to/hot3d --taco-root /path/to/taco \
  --mano-root /path/to/mano/models --output /path/to/hand-corpus
```

使用 bench 已声明的 MANO/数据预处理环境。输出目录必须不存在。`--datasets` 可显式选择数据集；完整四数据集方法配方还会检查实际采样池。`--expected-recordings inventory.jsonl` 可提供逐行 `{dataset, recording}` 的外部盘点清单，其中 recording 是相对各数据根的源路径；缺失录制会记录。

| 文件 | 内容 |
| --- | --- |
| `corpus.json` | schema、来源、完整性范围、片段保留规则、统计、文件 SHA 与 corpus 身份 |
| `inventory.jsonl` | 所有发现／预期录制及状态，失败不会从盘点中消失 |
| `quality.jsonl` | 无效帧、时间缺口、shape 变化与几何跳变记录 |
| `clips.jsonl` | 有效单手片段、源录制／侧别、源区间、MANO hash 和 decoder 约定（含 `tip_vertex_ids`） |
| `clips/*.npz` | 源帧 ID、相对秒时钟、16 个 MANO 绝对旋转、形状、腕位姿和 21 个关键点 |

源时间、单位和手侧保持可追溯；纳秒时间先作整数差再转秒。单侧缺失不丢掉有效另一侧。解码前分隔缺帧、无效 quaternion 和 shape 变化，解码后按固定几何规则隔离跳变，保留全部非空有效区间，包括单帧和零时长片段。最短训练时长与帧数由外部方法自行选择，bench 不按训练需求过滤。调用共同 decoder，分块计算后只保存紧凑手部表示，不保存整段 MANO mesh。21 个关键点的指尖对四个数据集使用相同的顶点 `744,320,443,554,671`（包括 TACO，不使用其官方指尖顶点）；`corpus.json` 的 `decoder_sha256` 记录 decoder 实现。

新导出的 `corpus.json` 通过 `clip_selection=all_valid_segments` 声明上述保留规则。旧导出曾过滤不足 .5 秒或 4 帧的区间；已封存产物保持原样，恢复这些短片段需要重新导出到新目录。ManipTrans 在自己的 `pretrain prepare` 中执行该最短片段过滤，并在 `clip_selection.json` 记录阈值和排除片段。

`inventory_complete` 只针对声明的本地来源范围及外部清单，不等于整个公开数据集已经下载。`--limit-recordings N --allow-incomplete` 是显式样例检查，产物保留 partial 状态；不允许把它写成全集导出。外部方法继续校验 corpus 文件 hash、MANO 资产和所需数据池。

四个数据集真实样例的解码结果核对、缺失手／时间边界等检查可独立进行；导出成功不代表预训练收敛、manipulation 支持或共同评估通过。

单侧源文件损坏、缺少 shape 或几何解码失败只影响该侧；另一侧仍独立导出。`inventory.jsonl` 的 `side_errors` 按 left／right 记录原因，corpus 仍标记不完整。
