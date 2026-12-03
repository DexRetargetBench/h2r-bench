# h2r_bench Agent 指南

## 定位

本仓库只承担统一任务与测评。所有 baseline 和自有新方法的算法、训练和方法专用控制逻辑由各自的 codebase 负责。项目定位与比较原则见 [README.md](README.md)。

```text
共同示范与任务 → 外部方法的构建／训练和控制器 → bench 独立物理评估 → 共同指标
```

当前用户请求定义目标、范围与授权；不要从其他仓库、历史讨论、模板或已有基础设施推导额外要求。

## 关键不变量

- 同一比较组固定任务目标、完整机器人能力、初始化规则和评估物理条件。
- 任务片段、速度、目标轨迹和计分时钟归 benchmark，方法输出不能重新定义。
- 方法身份、规划／训练 backend 与评估 backend 分离，不假设使用同一 simulator。
- 主要指标来自实际控制产生的 physical rollout；反馈控制消费真实评估观测。
- 方法不能通过提交场景、物体状态、辅助驱动力、reset 或提前结束逻辑覆盖评估协议。
- 自有方法与 baseline 遵循相同规则；支持声明只覆盖实际验证过的组合。

## 文档职责与权威来源

| 内容 | 位置与用途 |
| --- | --- |
| 当前任务与授权 | 用户请求；文档中的后续阶段不自动成为当前执行任务 |
| 项目定位与实际用法 | [README.md](README.md) |
| 当前架构、输入输出与脚本职责 | [architecture.md](docs/dev/architecture.md)，随职责和调用链变更维护 |
| Agent 入口与全局不变量 | 本文件 |
| 稳定架构与执行约束 | `agents/rules/`，按下方路由读取 |
| 可复用的接入步骤 | `agents/playbooks/`，仅在执行对应任务时使用 |
| 本机仓库位置与环境导航 | `agents/context/`，不作为公共运行配置或支持声明 |
| 设计理由与阶段验收 | `agents/journals/` 中已明确撰写的设计、计划文档；不是默认全量加载的历史 |
| 参考模板 | `temps/project_template/`，仅参考格式，其工作流不自动适用于本项目 |

目录与接口示意不表示已经实现。运行状态保留在对应运行记录中，不写进稳定规则；不自动归档聊天回复。

## 上下文路由

开始实现时先读[架构约束](agents/rules/architecture.md)，再按任务补读相关规则。文档与只读调查仅加载直接相关内容；跨域任务按需读取多份规则，不递归加载所有链接。

| 任务 | 优先读取 |
| --- | --- |
| 职责划分、数据边界、backend 或公共接口 | [architecture.md](agents/rules/architecture.md) |
| 定位当前数据流、模块或脚本职责 | [architecture.md](docs/dev/architecture.md)；维护受影响的职责与调用关系 |
| 任务、ARCTIC 数据、机器人／物体资产、初始化、时钟、指标或实验 | [evaluation.md](agents/rules/evaluation.md) |
| suite 版本：新建、修改、发布版本目录或共用 mesh | [evaluation.md](agents/rules/evaluation.md#suite-版本) 与 [suites.md](docs/suites.md) |
| 外部方法启动、观测／动作转换、方法侧修改 | [integrations.md](agents/rules/integrations.md) |
| 查找本机 baseline fork、自有方法或原始 clone | [local-codebases.md](agents/context/local-codebases.md) |
| 本机运行环境、挂载与各方法环境位置 | `local/container.md`（不入库；不存在时按公开文档自行配置） |
| 接入／维护 baseline 或检查完整部署链 | [baseline-adaptation.md](agents/rules/baseline-adaptation.md)、[integrations.md](agents/rules/integrations.md) 与 [baseline-integration.md](agents/playbooks/baseline-integration.md) |
| 代码、配置、依赖、测试、文档维护或 review | [development.md](agents/rules/development.md)，并按受影响领域补读规则 |
| 理解架构方案及设计理由 | 当前设计总结 [design.md](docs/dev/design.md)；最初方案见[架构设计](agents/journals/2026-10/2026-10-11/01-design-benchmark-architecture.md) |
| 实施顺序、首批方法／数据及阶段验收 | [分阶段计划](agents/journals/2026-10/2026-10-11/02-plan-arctic-baseline-benchmark.md) |

## 工作方式

- 做当前目标所需的最小改动，先局部验证，再按真实复用需要整理公共能力。
- Python 实现引入后使用本仓库声明的 `uv` 环境和锁定依赖；外部方法保留独立环境。
- 选择直接确认改动的最小充分检查，准确区分已验证、失败和未验证部分。
- 正式结果的固定与复现要求只作用于对应正式实验，不扩散到日常探索或文档修改。

## 必须先询问

仅在会话中的用户请求尚未授权相应操作时询问；已有明确授权不重复确认：

- 修改已发布的任务定义、主要指标或正式结果格式。
- 新建 suite 版本或决定版本号。
- 修改已发布（有 `release.json`）的 suite 版本目录。
- 改变仓库只负责任务与测评的职责边界。
- 增加强制重量级依赖或将公共核心绑定到单一 simulator。
- 修改外部方法、共享基础库或上游仓库。
- 引入明显超出当前任务范围的公共架构或治理机制。

## 写作

- 面向 Agent 的说明使用中文；代码标识符、路径、命令及必要专有名词保持原样。
- 稳定规则写入对应 `rules/` 文件，本文件维护路由；设计与阶段计划通过链接引用，避免多处维护同一长篇内容。
- 不在项目文档中保存聊天记录、临时任务清单或易变 TODO；尚未实现或验证的设计不能写成已具备的能力。
