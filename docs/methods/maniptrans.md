# ManipTrans

| 位置 | 路径 |
| --- | --- |
| fork | [dex-synth/ManipTrans](https://github.com/dex-synth/ManipTrans)，分支 `main` |
| 方法侧说明 | fork 内 `docs/h2r.md` |

流程分两阶段：共同手部 corpus → 每侧通用 imitator（base）；一个 task 目录 → IK／RSI → 冻结 base、训练 residual → 完整 deployment → bench 物理评估。

方法只读取 task 目录（[共同数据格式](../formats.md)），经 fork 内复制的加载器 `maniptrans_h2r/h2r_io/` 读取，在线协议为 `h2r-evaluation-v2`。当前方法为 `maniptrans-mjlab / virtual-wrist-position-v3`，使用 mjlab 1.6.0 公共 `Simulation`、MJWarp 和原生 PPO。

时钟分属两方：**训练**保留原生的 60 Hz 控制／120 Hz 物理，训练模型的步长由方法显式设定，不继承 task 的名义步长；**评估**使用与其他方法相同的公共物理步长（默认 300 Hz），客户端声明 `control_dt_s = 1/60`，每个控制周期的物理步数由 `hello["dt_s"]` 换算（300 Hz 时为 5）。训练配置与 checkpoint 不随评估步长改变。

## 1. 输入与环境

输入是一个封存的 task 目录：suite 中的 task（`h2r-bench list-suite <suite>` 逐行给出），或按[共同输入准备](README.md#从-sequence-准备共同输入)用 `prepare-task` 生成的独立 task。同一 task 供所有方法使用，不需要为 ManipTrans 另行准备。`BENCH`、`OUT` 与 `bench` 的约定见同一节。

先设置 ManipTrans fork 的 checkout 与方法环境的位置。已有方法环境时复用；首次安装在 fork 根目录运行下面的脚本，第二个参数是创建环境所用的 Python：

```bash
MANIPTRANS_ROOT=/path/to/ManipTrans
MANIPTRANS_ENV=/path/to/maniptrans-env
cd "$MANIPTRANS_ROOT"
bash scripts/h2r_environment.sh "$MANIPTRANS_ENV" python3.11
```

全部步骤使用这一个环境（Python 3.11、mjlab 1.6.0、MJWarp 3.11、SMPL-X）；评估客户端只需 CPU。下文的方法入口都从 fork 根目录以 `python -m` 运行。

```bash
set -euo pipefail
cd "$BENCH"
TASK=/absolute/path/to/task
NAME=demo
RUN="$OUT/methods/maniptrans-demo-seed42"
GPU=0
MT_PY="$MANIPTRANS_ENV/bin/python"
MANO_ROOT="$H2R_MANO_ROOT"
CORPUS="$OUT/preprocess/hand-corpus"
PRETRAIN_ROOT="$OUT/methods/maniptrans-pretrain-sharpa"
BASE_ROOT="$OUT/methods/maniptrans-base-sharpa"
PREPARED="$RUN/prepared"
DEPLOYMENT="$RUN/deployment"
test ! -e "$RUN"
mkdir -p "$RUN/logs"
bench() { "$BENCH/.venv/bin/h2r-bench" "$@"; }
mt() { (cd "$MANIPTRANS_ROOT"; CUDA_VISIBLE_DEVICES="$GPU" "$MT_PY" -m "$@"); }
git rev-parse HEAD > "$RUN/bench_commit.txt"
git -C "$MANIPTRANS_ROOT" rev-parse HEAD > "$RUN/maniptrans_commit.txt"
bench check-loader "$MANIPTRANS_ROOT/maniptrans_h2r/h2r_io"
```

`CORPUS`、`PRETRAIN_ROOT` 和 `BASE_ROOT` 可跨 task 复用；下文首次构建时输出目录须不存在。

## 2. 通用单手预训练（可复用）

已有完整 corpus 与兼容的 base 时跳至第 3 步。首次按[手部 corpus 说明](../preprocess/hand-motion.md)导出四数据集的本地可用手部运动，再准备两侧参考；`--task` 提供机器人，两侧单手模型从它的装配场景中抽取，并改用方法的 120 Hz 训练步长：

```bash
bench export-hand-motions \
  --arctic-root "$H2R_ARCTIC_ROOT" --oakink2-root "$H2R_OAKINK2_ROOT" \
  --hot3d-root "$H2R_HOT3D_ROOT" --taco-root "$H2R_TACO_ROOT" \
  --mano-root "$MANO_ROOT" --output "$CORPUS"

mt maniptrans_h2r.pretrain prepare \
  --corpus "$CORPUS" --task "$TASK" --mano-root "$MANO_ROOT" \
  --side both --workers 8 --output "$PRETRAIN_ROOT" \
  > "$RUN/logs/pretrain-prepare.log" 2>&1
for SIDE in right left; do
  mt maniptrans_h2r.pretrain train \
    --prepared "$PRETRAIN_ROOT/$SIDE" --output "$BASE_ROOT/$SIDE" --device cuda:0 \
    > "$RUN/logs/pretrain-$SIDE.log" 2>&1
done
```

阶段 1 默认 **8192 worlds**，沿用上游近乎无限的 epoch 上限及原生停止条件；需固定运行预算时显式添加 `--epochs N`。实际配置见方法 `config/imitator.yaml`。采样保持四数据集均衡、源左右侧均衡、90% 真实／10% MANO 合成；参考窗口和 RSI 由方法处理。corpus 格式为 `h2r-hand-motion-corpus-v2`，指尖对四个数据集取相同的 MANO 顶点；更早格式的 corpus 会被拒绝，须重新导出。

base 与 task 按**手部物理签名**配对，不按机器人名称：签名包含手的具名动力学、碰撞与执行器参数、求解器选项和方法的训练步长。task 把与物体接触的机器人几何体改用场景统一的接触参数，所以接触参数不同的场景各需一组 base。四个数据集使用同一组场景接触参数（滑动摩擦 2.0），suite `h2r-v1-15c73556` 的 40 个 task 只有一组：右手 40 个、左手 39 个 task 的签名相同（唯一的单手 task 只有右手），用任一双手 task 运行上面的 `pretrain prepare` 和 `train` 即可。右手单手任务可直接使用由双手 task 准备的同组右手 base；`--side right|left` 配合对应的 task 只准备一侧，输出直接写到指定目录。

部分 corpus 要显式 `--allow-incomplete`；小网络／部分数据产物为 smoke，默认 residual 训练不接受（`--allow-smoke-imitator` 显式放行）。预训练诊断与训练语料重叠，不作为泛化或 manipulation SR。

## 3. 每个 task 的准备与 residual 训练

```bash
mt maniptrans_h2r.prepare --task "$TASK" --output "$PREPARED" \
  --iterations 4000 --device cuda:0 > "$RUN/logs/prepare.log" 2>&1
mt maniptrans_h2r.train \
  --prepared "$PREPARED" --imitator-right "$BASE_ROOT/right" \
  --imitator-left "$BASE_ROOT/left" --output "$DEPLOYMENT" --device cuda:0 \
  --seed 42 > "$RUN/logs/train.log" 2>&1
test -f "$DEPLOYMENT/deployment.json"
```

只为 task 的参与手提供 base：右手任务只传 `--imitator-right`，左手任务只传 `--imitator-left`。阶段 2 默认 4096 worlds、10000 epochs，加载并冻结通用 base，只训练 residual。完整序列 IK 上限为 4000 次，沿用方法的提前停止规则；全部 scoring parts 参与 reward 与 failure。多物体、铰接物体、额外的固定支撑和单手任务走同一段代码，物体与关节取自 task。

`prepared/`（`maniptrans-h2r-prepared-v3`）保存 task 的独立副本（`task/`，`task_id` 不变）、控制网格上的参考、RSI 状态与首帧机器人姿态，并绑定 `task_id`、`demo_id`、`robot_id`。保留**完整 deployment 及其引用的 prepared、base、模型与 normalizer**，不要只复制 `model.pth`。`deployment.json`（`maniptrans-h2r-deployment-v3`）记录 `task_id`、控制周期（秒）、相对资源路径和实际完成的训练进度。续训使用 `resume.pth` 与新的输出目录，兼容规则及容量／故障处理选项见方法侧说明。

整个 suite 用方法侧的驱动按分发顺序逐个准备并训练，各手的 base 按签名在给出的 base 中自动选择；产物目录名与 `declare-evaluation --suite` 的 `<name>` 相同：

```bash
SUITE=/path/to/suite                 # prepare-suite 的输出目录
mt maniptrans_h2r.suite --suite "$SUITE" --output "$RUN/suite" --device cuda:0 \
  --imitator "$BASE_ROOT/right" "$BASE_ROOT/left"
# 产物：$RUN/suite/<name>/{prepared,deployment,result.json}；--case CASE_ID 只处理所列 case
```

## 4. 统一评估、计分与回放

ManipTrans 的特征使用逐指尖的完整净接触力，包含手内与双手之间的接触，需要 `robot-all-v1` 覆盖。公共评估默认 `contact_sensing.include_robot_robot=false`；客户端核对 hello 中声明的覆盖，遇到缩减覆盖时拒绝 start，不补零，也不修改 checkpoint。因此启动 `evaluate-server` 时须显式加 `contact_sensing.include_robot_robot=true`。它是只读的观测采集设置，不改变物理 rollout，其他方法使用默认覆盖时仍属同一比较条件；声明命令不需要这一项。

以下运行独立评估 `sim` 的 10 个 seeds。以下命令沿用前文变量。

```bash
BATCH=$(bench create-evaluation-batch --root "$OUT/evaluation" --label maniptrans)
bench prepare-metrics task="$TASK" batch="$BATCH" name="$NAME"
SPEC="$BATCH/inputs/metric-specs/$NAME"
bench declare-evaluation --batch "$BATCH" --method maniptrans-mjlab --case "$NAME" \
  --task "$TASK" --spec "inputs/metric-specs/$NAME" --run-prefix "$NAME-maniptrans" \
  --backend mujoco --modes sim --training-seed 42 --training-backend mjwarp

MODE=sim
SOCKET="/tmp/h2r-maniptrans-${MODE}-$$.sock"
CUDA_VISIBLE_DEVICES="$GPU" bench evaluate-server \
  task="$TASK" spec="$SPEC" mode="$MODE" backend=mujoco \
  training_seed=42 training_backend=mjwarp contact_sensing.include_robot_robot=true \
  socket="$SOCKET" batch="$BATCH" name="$NAME-maniptrans-$MODE" timeout_s=900 video.enabled=false \
  > "$BATCH/logs/server-$MODE.log" 2>&1 &
EVAL_PID=$!
trap 'kill "$EVAL_PID" 2>/dev/null || true' EXIT
until grep -q 'Evaluation ready:' "$BATCH/logs/server-$MODE.log"; do
  kill -0 "$EVAL_PID" || { cat "$BATCH/logs/server-$MODE.log"; exit 1; }
  sleep 1
done
mt maniptrans_h2r.evaluate \
  --deployment "$DEPLOYMENT" --socket "$SOCKET" --device cpu --timeout-s 900 \
  > "$BATCH/logs/controller-$MODE.log" 2>&1
wait "$EVAL_PID"
trap - EXIT
bench summarize-evaluations --batch "$BATCH"
bench view-evaluation --run "$BATCH/rollouts/$NAME-maniptrans-sim" --seed 0 --host 127.0.0.1 --port 11111
```

客户端以 `task_id` 核对评估方运行的就是 deployment 所准备的任务，并在 binding 中上报 deployment 身份、checkpoint 路径与 sha256、训练 seed 及实际完成的 epoch／transition 数。回放地址为 `http://127.0.0.1:11111`，远程访问需转发端口。视频在示例中关闭，回放读取实际物理记录。产物路径及失败分母见[共同约定](README.md#运行与结果约定)。

## 范围与兼容

关键点对应表按机器人名称给出，当前只有 `sharpa_wave`；手的集合、腕部关节和执行器取自 robot 包，双手、仅右手和仅左手使用同一段代码。客户端保留 base 随机采样、residual 均值与每 episode RNG，消费真实接触和状态，不创建 simulator。v3 腕目标从当前实测位置解码，手指目标按限位解码；不与原生 wrench checkpoint 兼容。

训练与评估有两处已接受的差异，都来自保留原生训练配方：

- **初态。** 训练使用原生 RSI，每次 reset 在合法参考帧中按原生分布抽取起点并带参考速度，第 0 帧被抽中的概率约为 1/N；训练中还有重力／物体摩擦课程，只作用于方法私有世界。评估总是从参考第 0 帧、零速度开始，没有 warm-up，客户端提交 IK 优化后的第 0 帧机器人姿态。
- **物理步长。** 训练物理为 120 Hz，评估物理为公共的 300 Hz；控制周期两边都是 1/60 s，策略在评估中每 5 个物理步更新一次目标。

当前 `training_revision=8`，产物格式为 `maniptrans-h2r-pretrain-v2`、`imitator-v2`、`prepared-v3`、`deployment-v3`。

已验证的范围：当前格式下，五个 task（ARCTIC 铰接盒、OakInk2 双物体、HOT3D 悬空起始的单物体、TACO 工具与目标、OakInk2 仅右手并带铰链）以显式缩短的预算走通了 corpus 导出、两组 base（当时的 suite `h2r-v1-00df5729` 中 TACO 摩擦为 0.8）、prepare、residual 训练、MuJoCo `sim` 评估（seed 0、1）与汇总。短训练只说明链路可执行，不证明收敛、任务成功或全集表现；`sim-dr`、MJWarp 评估、仅左手任务和完整预算的训练未在当前格式下运行。

## 适配实现

面向开发者：fork 内 H2R 入口的模块分工与实现要点。

ManipTrans fork 的 `maniptrans_h2r.pretrain` 消费独立 hand-motion corpus，抽取单手物理、构造 MANO 插值／镜像参考，训练通用 imitator。 `pretrain_worker` 按片段使用有界 CPU 进程池，复用源插值器与腕参考，按源顺序合并临时分片；`prepare --side both` 共用人手解码后分别生成两侧 prepared，单侧入口仍可用。阶段 1 的 `hand_reference.pretraining_reference` 保留整段世界姿态和速度，按腕角可行性划分训练窗口；packed 数据保留每窗的合法腕角和源起点，分支仅在 episode reset 时重选。`prepare` 为完整封存 task 生成 weighted-keypoint IK、RSI、BPS 与具名映射；`train` 默认加载并冻结通用 base，只训练 residual。`mjlab_env` 组合公共 mjlab `Simulation` 驱动 MJWarp，`imitator_env`／`residual_env` 管理阶段专属状态和原生 reward；60 Hz 控制、120 Hz 物理。`curriculum` 在方法私有 residual 世界中管理原生 reset 频率、全局重力、逐 world 物体滑动摩擦与恢复状态；不修改共同评估模型。`rsi` 对完整序列聚合 IK loss 和提前停止。`training` 复用原生 PPO 和 minibatch base 重采样，保存兼容签名、normalizer、恢复状态与物理审计；显式容量 override 同时传入训练与诊断环境，续训仅在旧 recipe hash 和其余输入／配方一致时允许增大接触／约束缓冲；`buffers` 解码 MJWarp overflow 位及受影响 world，训练失败记录保留具体容量与计数；阶段 1 显式 `--recover-epa` 由方法侧 `recovery` 对局部 EPA 故障保存子步前状态、限额截断并重置 episode，PPO 屏蔽无效 transition 及其归一化统计、截断 GAE；恢复策略与计数绑定 recipe／checkpoint，固定诊断保留故障窗口分母；H2R 入口通过 `lib/rl/numerics` 检查网络原始输出、梯度和模型状态。`diagnostic` 在独立环境执行单手跟踪和 residual 从任务首帧开始的严格跟踪诊断，报告有效前缀覆盖，不作为共同指标。`observations`、`policy`、`control` 共用于训练和部署。`evaluate` 核验新配方所需的 `robot-all-v1` 接触覆盖，不导入物理 runtime，只消费真实反馈并输出位置目标。初始化准入、评估 DR、完整时钟和共同指标仍由 bench 掌握。
