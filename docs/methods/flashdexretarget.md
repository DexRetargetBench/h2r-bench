# FlashDexRetarget

源码位于 [dex-synth/FlashDexRetarget](https://github.com/dex-synth/FlashDexRetarget) fork 的 `main` 分支（上游 [Holiday-Robot/FlashDexRetarget](https://github.com/Holiday-Robot/FlashDexRetarget)），H2R 适配在 `src/flashdex_h2r/`。

| 位置 | 路径 |
| --- | --- |
| 方法源码 | [dex-synth/FlashDexRetarget](https://github.com/dex-synth/FlashDexRetarget) 的 `main` 分支，`src/flashdex_h2r/` |
| 独立环境 | fork 内 `requirements/h2r.lock`，安装见[输入与环境](#1-输入与环境) |
| 方法侧测试 | fork 内 `tests/h2r/` |
| 相对 upstream 的差异 | fork 内 `docs/upstream-differences.md` |

流程：每个 task 目录 → 原生 MuJoCo 物理 IK（6 次尝试）→ `prepared/` → 按数据集打包为一个训练组 → 一组一个 FlashSAC 策略（MJWarp）→ 两种部署：闭环最终 checkpoint（`flashdexretarget`）与开环回放原生成功归档（`flashdexretarget-replay`）→ 共同指标。

## 与原生配方的关系

保留原生的 IK 配方与质量判据、`motion.pt` 结构、FlashSAC 学习器与超参数、奖励与终止、物体辅助课程、每 20M 环境步的原生评估、成功归档与“全部通过即停”。改动只在下列位置，报告中按适配配方解读：

- **训练 backend**：原生使用 Isaac Sim／PhysX；这里用 MuJoCo／MJWarp 4.0.1 和 Warp 1.16.0 在各 task 的共同 `scene.xml` 上训练（每个 task 一个模型，每条 clip 分得的环境数相差至多 1），物理 240 Hz、4 子步、控制 60 Hz，与原生相同。接触观测按原生 Isaac 定义复现：每个 link 对其全部接触的净力、带 margin 的 SDF 门控、SDF 投影接触点。
- **一个数据集一个策略**：每个数据集的 10 个 task 联合训练；策略使用双手输入。单手 task 中，缺失的一侧在方法内部保持固定姿态，训练物理和评估控制只使用 task 的实际手。DexterHand 的左手操作示范中的唯一物体，右手占位。
- **复合物体（适配变体 `composite-object`）**：ARCTIC 的 10 个铰接任务与 OakInk2 的 2 个任务（夹子及其带动的物体、带铰接部件的物体）中，一只手的物体是一组 body：点云观测、点云匹配奖励、SDF、辅助力、掉落终止与成功判据按 body 计算（点按 bench 的计分采样方式在各 body 上均分，奖励半径按 body 归一化），位姿类观测保留一个主部件。其余 38 个 task 与原生的单刚体表达一致。
- **机器人与资产**：使用 bench 的 Sharpa Wave 双手机器人包和共同物体网格；原生站点按名称映射到同一 body。

## 1. 输入与环境

`SUITE` 为 suite 目录。`BENCH`、`OUT` 与 `bench` 沿用[共同输入准备](README.md#从-sequence-准备共同输入)的约定；`FLASHDEX_ROOT` 是 fork 的 checkout（含 git 子模块 `third_party/rsl_rl_flashsac`），`FLASHDEX_ENV` 是方法的独立环境，不安装 bench。

```bash
FLASHDEX_ROOT=/path/to/FlashDexRetarget
FLASHDEX_ENV=/path/to/flashdexretarget-env
```

独立环境用 Python 3.11 创建，按 `requirements/h2r.lock` 安装依赖，再以可编辑方式安装 fork 与其 FlashSAC 子模块。锁文件中的 `-e` 行就是这两个包，由第三条命令按本机 checkout 安装，第二条命令跳过它们；锁定的 `torch==2.9.0+cu128` 来自 PyTorch 的 CUDA 12.8 索引：

```bash
uv venv --python 3.11 "$FLASHDEX_ENV"
uv pip install --python "$FLASHDEX_ENV/bin/python" -r <(grep -v '^-e ' "$FLASHDEX_ROOT/requirements/h2r.lock") \
  --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match
uv pip install --python "$FLASHDEX_ENV/bin/python" --no-deps -e "$FLASHDEX_ROOT" -e "$FLASHDEX_ROOT/third_party/rsl_rl_flashsac"
```

以下命令与上面的变量使用同一 Bash 会话：

```bash
set -euo pipefail
SUITE=/path/to/prepared-suite   # bench prepare-suite 输出的 suite 目录
ROBOT="$SUITE/robots/sharpa_wave-left-right"
M="$OUT/methods/flashdexretarget-<suite>-seed42-<date>"
PY="$FLASHDEX_ENV/bin/python"
export MUJOCO_GL=disabled PYTHONPATH="$FLASHDEX_ROOT/src"
bench() { "$BENCH/.venv/bin/h2r-bench" "$@"; }
name() { echo "$1" | sed 's#/#-#g; s#+#_#g'; }   # case_id -> 与 declare-evaluation --suite 相同的名称
mkdir -p "$M"/{prepared,build,groups,runs,logs}
```

## 2. 逐 task 准备

每个 task 单独运行原生 IK 配方（6 次尝试取最优，无须 GPU），计入该 case 的构建记录：

```bash
bench list-suite "$SUITE" | while IFS=$'\t' read -r CASE TASK; do
  N=$(name "$CASE")
  CUDA_VISIBLE_DEVICES= bench time-stage --record "$M/build/$N.jsonl" --stage prepare \
    --artifact "$M/prepared/$N/prepared.json" -- \
    "$PY" -m flashdex_h2r.prepare --task "$TASK" --output "$M/prepared/$N" --workers 6 \
    > "$M/logs/prepare-$N.log" 2>&1
done
```

`prepared/<name>/`（`flashdex-h2r-prepared-v1`）含 60 Hz 的 IK 关节轨迹、各手的物体集合与参考状态、物体网格和 IK 质量记录；`prepared.json` 绑定 `task_id` 与源文件 hash。

## 3. 打包与训练（每个数据集一次）

打包和训练服务该数据集的全部 case，计入该组的共享构建记录（`--cases`）。打包是准备阶段的组级部分；训练以最终 checkpoint 为产物：

```bash
for D in hot3d taco oakink2 arctic dexterhand; do
  mapfile -t CASES < <(bench list-suite "$SUITE" | awk -F'\t' -v d="$D" 'index($1, d "/") == 1 {print $1}')
  PREPARED=(); for C in "${CASES[@]}"; do PREPARED+=("$M/prepared/$(name "$C")"); done
  mkdir -p "$M/runs/$D"
  bench time-stage --record "$M/runs/$D/build.jsonl" --stage prepare --artifact "$M/groups/$D/motion.pt" \
    --cases "${CASES[@]}" -- "$PY" -m flashdex_h2r.pack --prepared "${PREPARED[@]}" --robot "$ROBOT" \
    --output "$M/groups/$D" > "$M/logs/pack-$D.log" 2>&1
done

D=arctic GPU=0   # 每组一张 GPU，长训练使用持久会话
mapfile -t CASES < <(bench list-suite "$SUITE" | awk -F'\t' -v d="$D" 'index($1, d "/") == 1 {print $1}')
CUDA_VISIBLE_DEVICES="$GPU" bench time-stage --record "$M/runs/$D/build.jsonl" --stage train \
  --artifact "$M/runs/$D/run/train/final/flashsac.pt" --cases "${CASES[@]}" -- \
  "$PY" -m flashdex_h2r.train --group "$M/groups/$D" --output "$M/runs/$D/run" > "$M/logs/train-$D.log" 2>&1
```

默认配置为原生 `flashdexretarget.yaml` 加 `config/h2r/default.yaml`：2048 个环境、训练 seed 42、上限 400M 环境步、每 20M 步原生评估，全部 clip 进入成功归档即停。50M 行的回放缓冲（约 88 GB）放在锁页主机内存，每个训练约占 130 GB 主机内存；同机并行多组时须留足内存。每 20M 步的 checkpoint 全部保留在 `run/train/step<N>/`（每个约 1.3 GB，不含回放缓冲；原生只留最新一个），可评估最终以外的 checkpoint。`run/h2r_training.json` 记录组与 motion 的 hash、实际配置、停止原因与完成的环境步数、最终 checkpoint 及其 hash；`run/train/success/` 是原生成功归档（每个 clip 首次通过原生评估的 rollout，另存每步的关节位置目标与 reset 关节状态）。只为检查链路的短训练须显式覆盖预算，例如 `num_envs=256 num_env_steps=3000000 eval.interval=1000000`，其 checkpoint 不是正式结果。

## 4. 统一评估、计分与回放

接触观测使用 `robot-all-v1` 覆盖（原生 link 净力包含手内与双手之间的接触）：启动 `evaluate-server` 时须加 `contact_sensing.include_robot_robot=true`，闭环客户端遇到缩减覆盖时拒绝 start。它是只读观测设置，声明命令不需要这一项。两种部署分别声明，方法身份不同，报告中并列：

| 方式 | `--method` | 客户端 | 绑定上报 |
| --- | --- | --- | --- |
| 闭环最终 checkpoint | `flashdexretarget` | `flashdex_h2r.evaluate --run RUN` | checkpoint 路径与 sha256（与训练记录核对）、完成的交互步数 |
| 开环回放成功归档 | `flashdexretarget-replay` | `flashdex_h2r.replay --run RUN` | 归档 rollout 路径与 `archive_sha256`、归档时的交互步数 |

两种方式都以 `task_id` 在训练组中查找 case，初态取 IK 首帧（回放取归档 rollout 的 reset 关节状态），并裁剪到关节范围；控制周期 1/60 s。闭环客户端不创建物理，以评估帧中的关节、物体 body 与接触记录重建训练时的观测，按原生规则推进参考（第 k 帧看参考第 k+1 帧）并输出解码、滤波后的关节目标。回放客户端不读观测，按控制步提交归档的目标；没有归档的 task 拒绝 start，按失败计入分母，不回退到闭环方式。回放的归档不是训练记录的 checkpoint 产物，构建耗时的核对显示为 `unverified`。

逐 case 声明，以关联该 case 的准备记录、所在组的共享记录和变体标记。变体须单独成组（`--group-prefix composite-object`），否则同一数据集中变体与非变体 case 落入同一比较组，汇总报错：

```bash
BATCH=$(bench create-evaluation-batch --root "$OUT/evaluation" --label flashdexretarget)
bench list-suite "$SUITE" | while IFS=$'\t' read -r CASE TASK; do
  N=$(name "$CASE") D=${CASE%%/*}
  bench prepare-metrics task="$TASK" batch="$BATCH" name="$N"
  VARIANT=(); "$BENCH/.venv/bin/python" -c 'import json, sys; c = next(c for c in json.load(open(sys.argv[1]))["cases"]
if c["case_id"] == sys.argv[2]); sys.exit(max(len(s["mjcf"]) for s in c["bodies"].values()) == 1)' \
    "$M/groups/$D/group.json" "$CASE" && VARIANT=(--variant composite-object --group-prefix composite-object)
  for METHOD in flashdexretarget flashdexretarget-replay; do
    bench declare-evaluation --batch "$BATCH" --method "$METHOD" --case "$CASE" --task "$TASK" \
      --spec "inputs/metric-specs/$N" --run-prefix "$METHOD-$N" --backend mujoco \
      --training-seed 42 --training-backend mjwarp "${VARIANT[@]}" \
      --build-record "$M/build/$N.jsonl" --shared-build-record "$M/runs/$D/build.jsonl"
  done
done
```

每个 case 与部署方式启动一次 `sim` 评估服务并连接对应客户端（`RUN=$M/runs/<dataset>/run`）：

```bash
MODE=sim
SOCKET="/tmp/h2r-fdr-$$.sock"
CUDA_VISIBLE_DEVICES="$GPU" bench evaluate-server task="$TASK" spec="$BATCH/inputs/metric-specs/$N" \
  mode="$MODE" backend=mujoco training_seed=42 contact_sensing.include_robot_robot=true \
  socket="$SOCKET" batch="$BATCH" name="$METHOD-$N-$MODE" timeout_s=900 video.enabled=false \
  > "$BATCH/logs/server-$METHOD-$N-$MODE.log" 2>&1 &
until [ -S "$SOCKET" ]; do sleep 1; done
CUDA_VISIBLE_DEVICES="$GPU" "$PY" -m flashdex_h2r.evaluate --socket "$SOCKET" --run "$RUN" \
  --output "$BATCH/controllers/$METHOD-$N-$MODE"     # 回放：flashdex_h2r.replay --socket "$SOCKET" --run "$RUN" ...
wait
```

客户端输出目录保存 hello、上报的 binding 与逐步记录，仅供方法诊断。产物路径及失败分母见[共同约定](README.md#运行与结果约定)。

### 方法内 rollout（method-sim，自报）

两种部署各有一条方法内 rollout，由同一个入口导出：在训练所用的仿真中（MJWarp，240 Hz 物理、60 Hz 控制，只装载该 task 的模型）进入原生评估模式（参考从第 0 帧开始，没有物体辅助、终止、课程和噪声），再把原生 reset 的状态整体换成评估初态：客户端提出的机器人姿态、物体取参考首帧、全部速度为零。10 个 world 从这一个状态开始，写出每个物理步的状态。`policy` 用最终 checkpoint 的确定性动作，`replay` 开环提交归档的关节目标。

```bash
METHOD_ROLLOUT="$M/method-rollouts/$METHOD-$N"   # policy 对应 flashdexretarget，replay 对应 flashdexretarget-replay
CUDA_VISIBLE_DEVICES="$GPU" MUJOCO_GL=disabled "$PY" -m flashdex_h2r.method_rollout \
  --deployment policy --run "$RUN" --task "$TASK" --output "$METHOD_ROLLOUT"
bench import-method-rollout --package "$METHOD_ROLLOUT" --task "$TASK" \
  --spec "$BATCH/inputs/metric-specs/$N" --batch "$BATCH" --name "$METHOD-$N-method-sim"
# 完成全部 case 和部署方式的导入后汇总。
bench summarize-evaluations --batch "$BATCH"
```

导入规则见[方法内 rollout](../evaluation.md#方法内-rolloutmethod-sim自报)。方法判定是原生评估的通过规则（`TrackingPerformance` 的物体判据：宽限期之后各控制步的平均误差不超过 3 cm、30°）。成功归档产生于带参考速度的原生评估，这里从静止开始，归档回放可能不再通过自己的判定，这是如实的结果。原生评估没有终止，每个 world 都运行到任务结束。240 Hz 的记录与 30 Hz 网格对齐，不需要插值。回放 10 个 world 约 1–1.5 分钟，闭环约 2–3 分钟。

没有成功归档的 task 无法导出回放的 rollout（入口报错，与客户端拒绝 start 一致）；已声明而没有导入的 `method-sim` 条目按缺失 run 处理，全部轨迹记为失败并留在分母中。world 的物理状态变为非有限值时，该 world 在最后一个有限状态处结束并判为失败（从静止开始的归档回放出现过这种发散）。

已验证（HOT3D 与 TACO 两组的最终 checkpoint 与成功归档，各 10 个 world）：

| 部署 | 任务 | 方法判定 | method-sim SR／AUC10 | 已有 `sim` SR／AUC10 |
| --- | --- | --- | --- | --- |
| 闭环 | HOT3D `P0001_9b6feab7_seg017` | 10／10 | 100／96.16 | 100／96.30 |
| 回放 | HOT3D `P0001_9b6feab7_seg017` | 10／10 | 100／77.88 | 100／78.17 |
| 闭环 | TACO `seq_20231031_116` | 10／10 | 100／94.85 | 100／94.69 |
| 回放 | TACO `seq_20231031_116` | 10／10 | 80／85.73 | 100／85.74 |

包里的 controller 记录与已有 `sim` rollout 的逐项相同，checkpoint 与归档无须重新生成。TACO 回放的 80% 是阈值边缘：两个 world 的朝向误差峰值超过 30° 约 0.1°，同一任务的 `sim` 各 seed 峰值在 26°–30° 之间。按名称映射状态在四个组的全部 40 个 task 上用 CPU 核对过；ARCTIC 与 OakInk2（训练尚未结束）没有运行 GPU rollout，复合物体与占位手在仿真中的导出未验证。

## 范围与限制

- **DexterHand** 的 10 条左手示范已用默认 IK 打包成同一组，并以 10 个环境、160 个环境步完成一次 FlashSAC 调试训练。用该 checkpoint 在 `Cuboid_00_16200` 上核对了 24 个连续控制步，闭环客户端的左手关节目标与训练环境一致。正式预算下的策略表现尚未验证。
- **训练初态与评估初态**：原生训练在随机参考帧 reset，物体带参考速度；原生评估与成功归档从第 0 帧开始，同样带参考速度。bench 评估从第 0 帧、零速度开始，没有 warm-up；这一差异不作修正。
- **开环回放的解读**：归档 rollout 产生于方法的训练仿真（MJWarp、240 Hz），评估在 bench 的物理中进行，开环轨迹对差异没有反馈修正；原生通过标准只看被指派物体的时间平均误差（位置 3 cm、朝向 30°），与共同指标不同。`sim-dr` 下开环回放预期明显变差，这是有效结果。
- **停止规则**：保留原生“全部通过即停”，最终 checkpoint 对较早通过的参考可能已经退化，这由回放一路补充；两种方式不逐任务取较好者。
- **原生 IK 对照**：在 TACO `seq_20231002_063` 上，原生导入加原生 Sharpa IK 的指尖误差为 130.8 mm（被标记），本适配在共同机器人与场景上为 20 mm 左右；两者的机器人模型和世界坐标不同，只说明 IK 链路可用，不作为方法成绩。
- **方法侧验证**（fork `tests/h2r/`）：MJWarp 的 body／站点运动学与 CPU MuJoCo 一致；逐 link 接触净力与 CPU `mj_contactForce` 在两个引擎找到相同接触对的状态上一致（最大差 0.014 N／183 N）；reset 写入全部物体关节的参考状态；占位手保持停放；把训练环境的状态作为评估帧送入闭环客户端时，24 个控制步内输出的关节目标与训练环境一致（三个调试任务最大差 3.4e-5 rad）；成功归档记录的目标与重放所得一致。
- **正式运行**：suite `h2r-v1-15c73556` 的 40 个 task 已全部准备，四组以默认配置训练。训练启动时 H2R 代码尚未提交，`h2r_training.json` 的 `method_commit` 记为基底 `6f95e13`；训练路径的代码与随后的 fork 提交 `be23a8d` 一致。
- **链路检查**：TACO、ARCTIC box、OakInk2 夹子三个任务的 3M 步调试策略经 MuJoCo `sim`（seed 0、1）走通闭环与回放两种方式；回放命令连续、落在控制网格上，初态与归档 reset 状态一致。调试 checkpoint 不代表方法成绩。

## 适配实现

面向开发者：fork 内 H2R 入口的模块分工与实现要点。

FlashDexRetarget fork 的 `flashdex_h2r` 包把原生配方接到共同 task 上。`prepare` 逐 task 运行原生 MuJoCo 物理 IK（6 次尝试、原生质量判据），按原生规则为每只手指派物体，并把铰接部件与被手中物体带动的物体扩展为该手的 body 集合（运动集合与接触集合）；`pack` 把一个数据集的 prepared 打包为原生 `motion.pt` 并附加逐 body 参考、点云网格与 SDF，单手 task 缺失的一侧作为停放的占位手。`mjwarp/` 是 Isaac 适配层的 MJWarp 对应：`sim` 每个 task 一个 MJWarp 模型并以 CUDA graph 推进，`views` 提供原生 terms 读取的机器人、物体 body 集合与逐 link 接触净力，`terms` 把点云观测、奖励、SDF、辅助力、掉落终止与成功判据扩展到 body 集合，`create` 组装训练与原生评估环境；`train` 用原生 FlashSAC runner 训练一组（保留原生评估、成功归档与全部通过即停）。`controller` 与 `frames` 用同一组 views 和 managers，以评估帧（关节、物体 body、接触记录）代替物理重建观测；`evaluate`（闭环最终 checkpoint）和 `replay`（开环回放成功归档中的关节目标）是两个独立客户端，方法身份不同。bench 只消费其 start／step，初始化、物理与计分仍由 bench 执行。
