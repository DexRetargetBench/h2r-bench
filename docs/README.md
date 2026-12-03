# 文档索引

入门先读仓库根目录的 [README](../README.md)：安装、Quickstart、规则与指标。本目录按读者分为两部分。

## 使用者：接入方法、运行评估、读结果

| 想做什么 | 文档 |
| --- | --- |
| 把自己的方法接入 bench：读取 task、写控制器、在线协议 | [integrate-a-method.md](integrate-a-method.md)（英文） |
| suite 版本：已发布版本、版本目录的内容、如何选用与发布 | [suites.md](suites.md) |
| 了解 demo／robot／task／suite 包的文件、键与数组 | [formats.md](formats.md) |
| 运行评估：批次、声明、suite、计时、计分、看板、结果发布 | [evaluation.md](evaluation.md) |
| 评估规则：物理步长与控制周期、初始化、seed 外扰、DR、观测、输出记录 | [evaluation-protocol.md](evaluation-protocol.md) |
| 指标定义、汇总方式与报告字段 | [evaluation-metrics.md](evaluation-metrics.md) |
| 导出评估视频与参考叠加 | [evaluation-video.md](evaluation-video.md) |
| 机器人包：手型、手的选择、物理参数与控制语义 | [robots.md](robots.md) |
| 一键下载原始数据与预处理产物（推荐入口） | [dataset/hf.md](dataset/hf.md) |
| 下载原始数据集 | [dataset/](dataset/) |
| 从原始数据生成 demo 包、各数据集的处理说明与质量检查 | [preprocess/](preprocess/README.md) |
| 复现 baseline：fork、环境、训练／规划与评估命令 | [methods/](methods/README.md) |

## 开发者：代码结构与设计

| 想了解什么 | 文档 |
| --- | --- |
| 架构设计：职责边界、不变量、运行时模型与取舍 | [dev/design.md](dev/design.md) |
| 模块地图、数据产物与命令调用链 | [dev/architecture.md](dev/architecture.md) |
| 实验性 sim2sim backend（MotrixSim）的接口与已知缺口 | [dev/sim2sim.md](dev/sim2sim.md) |
| 各 baseline fork 内 H2R 入口的模块分工 | [methods/](methods/README.md) 各页末尾的“适配实现” |

安装开发依赖与运行测试见 [README](../README.md#development)。
