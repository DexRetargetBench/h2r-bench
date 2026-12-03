# ConTrack

| 位置 | 路径 |
| --- | --- |
| fork | [dex-synth/ConTrack](https://github.com/dex-synth/ConTrack)，分支 `main` |
| 方法侧说明 | fork 内 `docs/h2r.md` |

流程：一个 task 目录 → 固定 V2D MANO／Sharpa IK 与 ConTrack 接触参考 → MJLab／MJWarp PPO 训练 → checkpoint → 真实观测驱动的控制 → 共同指标。

方法只读取 task 目录（[共同数据格式](../formats.md)），经依赖包 `h2r-io` 的 `h2r_io` 读取（固定 tag `h2r-io-v1`），在线协议为 `h2r-evaluation-v2`。训练使用 **MJLab 1.6.0 `ManagerBasedRlEnv` 与官方 `RslRlVecEnvWrapper`**，物理为 MJWarp，保留公开 Sharpa `f5efe18` 的 PPO／CMDP，配方标记为 `contrack-public-sharpa-h2r-v2`。无需 Isaac Sim、Isaac Lab 或 Newton。

## 1. 输入与环境

输入是一个封存的 task 目录：suite 中的 task（`h2r-bench list-suite <suite>` 逐行给出），或按[共同输入准备](README.md#从-sequence-准备共同输入)用 `prepare-task` 生成的独立 task。`BENCH`、`OUT` 与 `bench` 的约定见同一节。

先设置 ConTrack fork 的 checkout 与方法环境的位置。已有独立环境时复用；首次安装在 fork 根目录运行下面两个脚本，它们拒绝覆盖已存在的路径：

```bash
CONTRACK_ROOT=/path/to/ConTrack
CONTRACK_ENV=/path/to/contrack-env
CONTRACK_IK_ENV=/path/to/contrack-ik-env
cd "$CONTRACK_ROOT"
bash scripts/h2r_environment.sh "$CONTRACK_ENV"
bash scripts/h2r_ik_environments.sh "$CONTRACK_IK_ENV"
```

主环境（`$CONTRACK_ENV`）使用 Python 3.12，与 bench 相同的 MuJoCo／MJWarp 4.0.1 和 PyTorch 2.9.0，MJLab 以 commit 固定其 `main`（尚无支持 MuJoCo 4 的正式版）；MANO／Pink 在独立准备环境（`$CONTRACK_IK_ENV/mano`、`$CONTRACK_IK_ENV/ik`）运行；固定的 V2D 源码已包含在 ConTrack 中；三个环境的锁文件都固定同一版本的 `h2r-io`，都经它读取 task。训练需要 CUDA，准备和推理可用 CPU。

```bash
set -euo pipefail
cd "$BENCH"
TASK=/absolute/path/to/task
NAME=demo
RUN="$OUT/methods/contrack-demo-seed0"
GPU=0
CT_PY="$CONTRACK_ENV/bin/python"
PREPARED="$RUN/prepared"
test ! -e "$RUN"
mkdir -p "$RUN/logs"
bench() { "$BENCH/.venv/bin/h2r-bench" "$@"; }
contrack() { (cd "$CONTRACK_ROOT"; "$CT_PY" -m "$@"); }
timed() { bench time-stage --record "$RUN/build.jsonl" "$@"; }
git rev-parse HEAD > "$RUN/bench_commit.txt"
git -C "$CONTRACK_ROOT" rev-parse HEAD > "$RUN/contrack_commit.txt"
```

## 2. 方法准备

```bash
CUDA_VISIBLE_DEVICES= timed --stage prepare --artifact "$PREPARED/binding.json" -- \
  env -C "$CONTRACK_ROOT" "$CT_PY" -m contrack_h2r.prepare \
  --task "$TASK" --output "$PREPARED" \
  --mano-root "$H2R_MANO_ROOT" \
  --loader-python "$CONTRACK_IK_ENV/mano/bin/python" \
  --ik-python "$CONTRACK_IK_ENV/ik/bin/python" \
  > "$RUN/logs/prepare.log" 2>&1
```

`prepared/`（`contrack-h2r-v3`）保存 task 的独立副本（`task/`，`task_id` 不变）、具名参考、接触映射、IK 配方／环境与初态诊断，并绑定 `task_id`、`demo_id`、`robot_id`。参考先按原生规则采样到 60 Hz，再差分生成 reset 速度，记录共同铰链约束下的部件速度差异。完整任务时长必须能被 60 Hz 控制周期整除，否则方法拒绝，不取整。

机器人按 `robot.name`、`robot.hands` 和 semantics 判断，IK 与接触槽映射目前只有 `sharpa_wave`；手的集合取自 task，双手与单手使用同一段代码。物体按 demo 的物体表遍历，多物体、铰接物体和额外固定支撑没有分支；四个数据集没有按名称区分的配方。

方法 IK 保留原始目标、权重、初始化和求解参数，不替换共同物体目标。IK 目标来自 FlashCHORD 的原始 MANO／AxisLayerFK 解码：关节朝向不在 task 包中，指尖取该配方自己的顶点（745、317、444／左手 445、556、673），对所有数据集相同，与 task 的指尖顶点相差约 5 mm；解码出的网格和 16 个 MANO 关节须与 task 的几何相差不超过 0.1 mm。IK 没有碰撞避免，初态穿透由 bench 独立检查，准备阶段只按方法自己的 20 mm 常量写诊断。

## 3. 训练与 checkpoint 选择

```bash
CHECKPOINT="$RUN/train/model_4999.pt"   # 5000 次更新的最终 checkpoint
CUDA_VISIBLE_DEVICES="$GPU" timed --stage train --artifact "$CHECKPOINT" -- \
  env -C "$CONTRACK_ROOT" "$CT_PY" -m contrack_h2r.train \
  --prepared "$PREPARED" --output "$RUN/train" \
  --num-envs 6000 --iterations 5000 --seed 0 \
  > "$RUN/logs/train.log" 2>&1
test -f "${CHECKPOINT%.pt}.json"
```

`time-stage` 记录准备与训练的墙钟和产物 hash（见[记录构建与在线计算耗时](../evaluation.md#记录构建与在线计算耗时)）；声明评估时以 `--build-record` 关联，汇总要求训练记录的产物 hash 与评估的 checkpoint 相同。评估其他 checkpoint 时不传 `--build-record`，效率指标显示为 unrecorded。`time-stage` 以独立进程运行 `--` 之后的命令，所以这里直接调用方法解释器，不用 `contrack` 函数。

默认 `num_envs=6000`、5000 updates、保存间隔 200，16 steps/env 对应每次更新 96,000 transitions，完整默认预算为 4.8 亿 control transitions。更新数采用[论文附录 F](https://arxiv.org/html/2606.03177v3#Pt0.A6)的固定预算；6000 环境沿用公开 Sharpa README，不表示复现论文按 clip 调整的全部交互预算。公开代码原默认 100,000 updates 与论文主实验预算不同。其他更新数和并行规模须显式指定，`run_config.json` 记录实际参数、预算来源及 override，`timing.json` 记录初始化、训练开销和控制／物理步数。runner 在第 `N` 次更新（从 0 计）后保存 `model_N.pt`，即 `model_N` 含 `N+1` 次更新；从零训练 5000 次的最终 checkpoint 为 `model_4999.pt`。客户端把 checkpoint 路径、sha256 和完成更新数写入 start binding，汇总报告据此显示训练进度。

时钟分三层，互不继承：task 的名义步长为 300 Hz；训练由入口显式设置 **120 Hz 物理／60 Hz 策略**；评估步长由评估设置决定，客户端只从 `hello.dt_s` 得知。奖励的控制区间、episode 时长、参考差分和未来参考间隔都按 60 Hz 策略周期计算。

训练每个控制步由 MJLab 保留一次完整 `forward`，用于 reset 后的状态刷新；方法计算奖励前仅运行 `kinematics`、`com_pos`、`com_vel`，保持积分后当前的姿态／速度。接触记录仍来自最后一个物理子步的求解，先保存物体局部接触点再刷新坐标系；默认相对当前状态差一个 120 Hz 子步（8.33 ms），不会增加一个控制步的延迟。该刷新不重新求解接触或改写 warmstart。

交付时保留**完整 `prepared/`、`model_N.pt` 与同名 `model_N.json`**。JSON 绑定 checkpoint、`prepared_id`、`task_id`、布局、normalizer 配方和训练配置；normalizer 数值随模型保存。切换 task、IK 或 prepared 后必须重新训练，不能改绑 checkpoint。

训练与评估的初态不同，这是保留的原生行为：训练 reset 从 adaptive reset library 抽取起始帧（含第 0 帧）并恢复该帧的参考速度；评估固定从参考第 0 帧、全部速度为零开始，没有 warm-up，客户端只提交首帧机器人位置。训练保留原生末帧参考动作、历史写入和 timeout 分类；bench 的固定终点不增加动作。

默认路径保留原生速度缓存只在 reset 更新、空回报窗口触发 `ZeroDivisionError` 的限制，不隐式应用算法修正。checkpoint 格式为 `contrack-h2r-deployment-v4`，策略周期以秒保存；每步只刷新运动学的实现由必有字段 `training_physics.state_refresh` 标识。公开 Sharpa 代码的接入不等于论文配方或未公开官方 HDF5 准备链复现。

### 原生闭环诊断（只反映训练效果）

在 ConTrack 自己的训练 setup 中确定性地回放 checkpoint：MJLab／MJWarp、checkpoint 记录的训练物理与 60 Hz 控制、原生观测，所有 world 从参考首帧开始；原生 pose-break 阈值与 reset library 冻结为 checkpoint 中的值，不更新课程。

```bash
CUDA_VISIBLE_DEVICES="$GPU" contrack contrack_h2r.native_rollout \
  --prepared "$PREPARED" --checkpoint "$CHECKPOINT" \
  --output "$RUN/native-rollout/$(basename "${CHECKPOINT%.pt}")-reference-velocity" \
  --num-envs 4 --initial-velocity reference
```

`--initial-velocity reference` 使用训练 reset 的首帧参考速度；`zero` 使用与 bench 相同的零初速，便于区分初始化差异。`summary.json` 记录每个 world 的终止帧、原因（`pose_break`／`reference_end`）、参考覆盖率和物体位置／角度误差，`rollout.npz` 保存逐控制步误差、关节与部件位姿。MJWarp 接触求解在 GPU 上不完全确定，多 world 可在数秒后分叉，因此报告各 world 而非单值。这是训练质量诊断，不进入共同排名；共同成绩仍以第 4 节的 bench 评估为准。

## 4. 统一评估、计分与回放

下例评估 backend 为 MuJoCo，方法客户端在 CPU 推理。改用 MJWarp 时同时修改 `declare-evaluation --backend` 和服务的 `backend`，为服务显式选择空闲 GPU，并保持同组条件一致。

预先声明 `method-sim` 和 `sim`，两种条件使用同一部署产物，各跑 10 条轨迹。以下命令沿用前文变量。客户端以 `control_dt_s = 1/60` 声明自己的控制周期，并请求物体 body 与接触观测；评估须保持接触采集开启（默认）。

`sim-dr` 使用共同扰动配置；多自由物体任务中每个自由物体各自受外力脉冲，无须额外设置，见[评估协议](../evaluation-protocol.md)。

```bash
BATCH=$(bench create-evaluation-batch --root "$OUT/evaluation" --label contrack)
bench prepare-metrics task="$TASK" batch="$BATCH" name="$NAME"
SPEC="$BATCH/inputs/metric-specs/$NAME"
bench declare-evaluation --batch "$BATCH" --method ConTrack-H2R --case "$NAME" \
  --task "$TASK" --spec "inputs/metric-specs/$NAME" --run-prefix "$NAME-contrack" \
  --backend mujoco --training-seed 0 --training-backend mjwarp --build-record "$RUN/build.jsonl"

MODE=sim
SOCKET="/tmp/h2r-contrack-${MODE}-$$.sock"
bench evaluate-server \
  task="$TASK" spec="$SPEC" mode="$MODE" backend=mujoco \
  'seeds=[0,1,2,3,4,5,6,7,8,9]' training_seed=0 training_backend=mjwarp \
  socket="$SOCKET" batch="$BATCH" name="$NAME-contrack-$MODE" timeout_s=900 video.enabled=false \
  > "$BATCH/logs/server-$MODE.log" 2>&1 &
EVAL_PID=$!
trap 'kill "$EVAL_PID" 2>/dev/null || true' EXIT
until [ -S "$SOCKET" ]; do
  kill -0 "$EVAL_PID" || { cat "$BATCH/logs/server-$MODE.log"; exit 1; }
  sleep 1
done
contrack contrack_h2r.evaluate \
  --prepared "$PREPARED" --checkpoint "$CHECKPOINT" \
  --socket "$SOCKET" --device cpu --timeout 900 \
  > "$BATCH/logs/controller-$MODE.log" 2>&1
wait "$EVAL_PID"
trap - EXIT
bench view-evaluation --run "$BATCH/rollouts/$NAME-contrack-sim" --task "$TASK" \
  --seed 0 --host 127.0.0.1 --port 11111
```

回放地址为 `http://127.0.0.1:11111`，远程访问需转发端口。视频在示例中关闭，回放读取实际物理记录。产物路径及失败分母见[共同约定](README.md#运行与结果约定)。

### 方法内 rollout（method-sim，自报）

导出入口复用上面的原生闭环回放：同一个 checkpoint 在训练物理（120 Hz）与 60 Hz 控制下运行，10 个 world 都从评估初态开始（客户端在 start 中提出的机器人姿态、物体取参考首帧、零速度），没有辅助和随机化，写出每个物理步的状态。入口核对首个状态等于评估初态，并拒绝在与训练不同的 `mjlab`／`mujoco_warp` 版本下运行。

```bash
METHOD_ROLLOUT="$RUN/method-rollout/$(basename "${CHECKPOINT%.pt}")"
CUDA_VISIBLE_DEVICES="$GPU" contrack contrack_h2r.method_rollout \
  --prepared "$PREPARED" --checkpoint "$CHECKPOINT" --output "$METHOD_ROLLOUT"
bench import-method-rollout --package "$METHOD_ROLLOUT" --task "$TASK" --spec "$SPEC" \
  --batch "$BATCH" --name "$NAME-contrack-method-sim"
bench summarize-evaluations --batch "$BATCH"
```

导入规则见[方法内 rollout](../evaluation.md#方法内-rolloutmethod-sim自报)。方法判定是原生规则：world 到达参考末尾且没有 pose-break（阈值冻结为 checkpoint 中的值）。原生 pose-break 保留为方法自己的失败终止，world 在那里结束并记为 `method_terminated`；它的阈值（调试 checkpoint 为 10 cm）远小于 bench 的物体偏离终止（1 m），所以失败轨迹的 method-sim AUC 可能低于 `sim`。120 Hz 的记录与 30 Hz 网格对齐，不需要插值。

只在调试 checkpoint 上验证过（“范围与限制”一节所列六个 task 各自的 `model_99.pt`，100 次更新）：链路走通，导入、计分与汇总正常；调试 checkpoint 的 10 条轨迹都以原生 pose-break 记为 `method_terminated`（0.2–6.4 s）。正式预算的 checkpoint 尚不存在，未验证。

对整个 suite，按 `list-suite` 的顺序对每个 task 重复第 2–4 节：每个 task 各自的 `prepared/` 和 checkpoint，评估用 `declare-evaluation --suite` 一次声明，见[评估整个 suite](../evaluation.md#评估整个-suite)。ConTrack 逐任务训练，没有跨 task 的入口。

## 范围与限制

客户端只读取真实关节、body 和 contact records，输出完整具名位置目标，不创建物理 solver。`hello.task_id` 与 prepared 绑定的不同、评估关闭接触采集，或 60 Hz 控制周期不是评估步长的整数倍时，客户端或 start 明确拒绝。短 PPO 更新和闭环检查仅证明接入可运行，任务成绩读取共同计分。

原生限制保持原样：IK 不避免碰撞，首帧机器人与桌面或物体的穿透超过评估阈值时，该 episode 以 `initial_collision` 结束；IK 与接触槽映射只有 `sharpa_wave`；物体关节只支持 hinge。原生双臂 checkpoint 不能用于共同虚拟腕。

task 的 MuJoCo 编译版本须与评估 runtime 一致；升级依赖时生成新的 task 和方法产物，不能改写资产审计或改绑 checkpoint。方法侧同样核对：`prepare` 和训练拒绝由其他 MuJoCo 版本编译的 task 或 prepared（旧版本的 task 在新版本中仍能载入，但带着旧的编译参数）。

当前格式与 MuJoCo 4.0.1 下的实际检查（suite `h2r-v1-mj4`）：ARCTIC 双手铰接盒（29.6 s）、OakInk2 双手双刚体、HOT3D 双手单刚体、TACO 双手工具／目标、OakInk2 仅右手和 DexterHand 仅左手六个 task，各自走通 `time-stage` 计时的 `prepare` → 1024 环境／100 次更新的显式调试预算训练 → MuJoCo `sim` 两个 seed 与 `method-sim` 十条 → 汇总，构建记录的产物 hash 与评估的 checkpoint 一致；客户端在 300 Hz 评估步长上以每周期 5 个物理步执行 60 Hz 控制。`sim` 中 ARCTIC 两个 seed 以 `object_deviation` 结束，其余五个 task 都到达 `target_end`；六个 task 都没有超过阈值的初始穿透。同一批 task 在 MuJoCo 3.11 与 4.0.1 下准备的参考只差舍入：IK 关节 ≤ 1.7e-6，接触标志完全相同；接触点约 99.7% 的槽相差 ≤ 0.1 mm，少数槽因手部顶点落在方法 5 mm 接触阈值两侧而相差至 2.4 mm。6000 环境在 ARCTIC 盒上约 3.5 s／次更新、峰值显存 62 GB（A800 80 GB）。这只说明链路在当前输入和协议下可运行：调试预算下 SR 均为 0，完整默认预算的训练、`sim-dr` 与 MJWarp 评估尚未在当前格式下运行。

## 适配实现

面向开发者：fork 内 H2R 入口的模块分工与实现要点。

ConTrack fork 的 `contrack_h2r.prepare` 读取一个 task 目录，通过独立 MANO／Pink 进程调用仓库内固定的 FlashCHORD／V2D IK 源码，生成具名运动学参考、ConTrack 接触参考并绑定共同 MJCF。`mano_features`、`ik_worker` 负责输入、模型及腕坐标转换；原始 IK 目标和求解配方保留，源码及环境版本随产物记录。`contrack_h2r.train` 通过 MJLab `ManagerBasedRlEnv` 和官方 `RslRlVecEnvWrapper` 驱动原 PyTorch PPO／CMDP，MJWarp 负责物理；训练默认 120 Hz 物理、60 Hz 策略，独立于评估物理频率。ConTrack 提供任务 terms，MJLab 管理仿真循环、CUDA graph 与批量 reset；`contrack_h2r.evaluate` 不创建 solver，通过同一协议消费实际 body／contact 反馈并输出具名位置目标。`rsl_rl_contrack/mimic.py` 和 `sharpa_recipe.py` 由原生入口与 H2R 共用，固定公开 Sharpa 配方的参考处理、reset 抽样及 PPO 参数；默认 6000 个环境、5000 updates、保存间隔 200；更新数采用论文附录 F，6000 环境仍来自公开 Sharpa README。训练每步由方法先保存最后求解时接触，再执行轻量 `kinematics/com_pos/com_vel` 提供当前 body 状态；MJLab 尾部保留一次完整 forward 处理 reset，避免重复碰撞／约束求解。`reset_reference` 在准备阶段先采样到 60 Hz，再按原生差分生成共同广义状态并记录铰接部件速度差异。训练保留动作帧上的终止／历史更新、末帧动作、reset-only 速度缓存和原生空回报窗口失败；评估仍按共同终点停止。prepared 为 `contrack-h2r-v3`，checkpoint 为 `contrack-h2r-deployment-v4`。方法的时间采样、特征、normalizer 和残差解码在训练与客户端间共用，bench 继续独立执行初始化、物理推进与计分。
