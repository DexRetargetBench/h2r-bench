# FlashCHORD

源码位于 [video_to_data fork](https://github.com/dex-synth/video_to_data) 的 `robotic_grounding/flash_chord`。

| 位置 | 路径 |
| --- | --- |
| 方法源码 | [dex-synth/video_to_data](https://github.com/dex-synth/video_to_data) 的 `main` 分支，`robotic_grounding/flash_chord` |
| 方法侧说明 | `robotic_grounding/flash_chord/docs/h2r_inputs.md` |
| 训练环境 | `robotic_grounding/flash_chord/README.md` 的 Setup（`pyproject.toml`、`uv.lock`）；准备阶段另需的环境见[输入与环境](#1-输入与环境) |

流程：一个 task 目录 → MANO 关节坐标系、接触与 Sharpa IK → `prepared/` → FlashSAC 训练 → checkpoint 与筛选后的首帧手型 → bench 真实观测驱动的控制 → 共同指标。

方法只读取 task 目录（经依赖包 `h2r-io` 的 `h2r_io`，固定 tag `h2r-io-v1`）。物体结构、参与手和静态环境都取自 task，各数据集走同一段代码。IK 的人手缩放按数据集逐一列出：ARCTIC、OakInk2、HOT3D、TACO 取自上游对应的 Sharpa 重定向入口；DexterHand 没有上游入口，取这些入口的通用默认值（`mano_to_robot_scale = 1.2`）。

IK 沿用上游的 frame task、权重、求解器和迭代预算，但直接在 task 机器人的六个腕关节上求解，并对全部关节加一项朝向上一帧解的阻尼（`ik_joint_damping = 0.03`）；上游求解的是自由漂浮的掌，没有帧间项。这是本适配对 IK 的改动，细节与对照见方法侧说明的 IK 一节。

## 1. 输入与环境

`TASK` 是一个 task 目录：suite 内的 `tasks/<dataset>/<profile>/<robot>/`，或[共同输入准备](README.md#从-sequence-准备共同输入)中 `prepare-task` 的输出。`BENCH`、`OUT` 与 `bench` 沿用[共同输入准备](README.md#从-sequence-准备共同输入)的约定，`H2R_MANO_ROOT` 是含 `MANO_LEFT.pkl`、`MANO_RIGHT.pkl` 的 MANO 目录。

训练环境固定 Newton `3b2b201`、MuJoCo／MJWarp `4.0.1` 和 Warp `1.17.0`。方法使用 fork 的 checkout（`FC_ROOT` 指向其中的 `robotic_grounding/flash_chord`）和三个独立 Python 环境，均不安装 bench：

| 变量 | 用途 | 安装 |
| --- | --- | --- |
| `FLASHCHORD_ENV` | 准备入口、训练、评估客户端与方法内 rollout | 按 `robotic_grounding/flash_chord/README.md` 的 Setup，以 `pyproject.toml`／`uv.lock` 安装 `.[train,dev]`；官方训练依赖为 CUDA 13，需 NVIDIA 驱动 580 或更新 |
| `V2D_LOADER_ENV` | 准备阶段的 MANO 特征子阶段（`--loader-python`） | 依赖见 fork 内 `reconstruction/modules` 下 `v2d_task_library_loader` 模块的 `lib/pyproject.toml`，其中注明另装的 manotorch、chumpy 与 pytorch3d |
| `V2D_IK_ENV` | 准备阶段的 Sharpa IK 子阶段（`--ik-python`） | V2D `robotic_grounding` 的 IK 依赖，见 fork 的 `robotic_grounding/README.md` |

准备入口以子进程调用后两个环境，子进程继承下文准备命令设置的 `PYTHONPATH`。训练、评估客户端和方法内 rollout 经 `FLASH` 启动：它在 `FC_ROOT` 下运行方法环境的 Python（`scripts/train_flash_sac.py` 相对该目录），只对该进程设置源码路径，并关闭 JAX 的显存预分配、让 MuJoCo 与 PyOpenGL 使用 EGL。

```bash
set -euo pipefail
BENCH=/path/to/h2r_bench
OUT=/path/to/output-root
FC_ROOT=/path/to/video_to_data/robotic_grounding/flash_chord
FLASHCHORD_ENV=/path/to/flashchord-env
V2D_LOADER_ENV=/path/to/mano-loader-env
V2D_IK_ENV=/path/to/sharpa-ik-env
cd "$BENCH"
TASK=/absolute/path/to/task
RUN="$OUT/methods/flashchord-demo-seed42"
GPU=0
PREPARED="$RUN/prepared"
test ! -e "$RUN"
mkdir -p "$RUN/logs"
bench() { "$BENCH/.venv/bin/h2r-bench" "$@"; }
FLASH=(env -u VIRTUAL_ENV -u PYTHONHOME -C "$FC_ROOT" PYTHONPATH="$FC_ROOT/src"
  XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
  "$FLASHCHORD_ENV/bin/python" -u)
flash() { CUDA_VISIBLE_DEVICES="$GPU" "${FLASH[@]}" "$@"; }
# 准备与训练经 time-stage 计时，被计时的命令保持本 shell 的环境。
# 训练时把 CUDA_VISIBLE_DEVICES 放在 timed 之前：记录可见 GPU，命令继承同一设置。
timed() { bench time-stage --record "$RUN/build.jsonl" "$@"; }
git rev-parse HEAD > "$RUN/bench_commit.txt"
git -C "$FC_ROOT" rev-parse HEAD > "$RUN/flashchord_commit.txt"
```

## 2. 准备方法输入

```bash
timed --stage prepare --artifact "$PREPARED/h2r_binding.json" -- \
  env PYTHONPATH="$FC_ROOT/src:$FC_ROOT/../source/robotic_grounding" \
  "$FLASHCHORD_ENV/bin/python" -u -m flash_chord.h2r.prepare prepare \
  --task "$TASK" \
  --output "$PREPARED" --mano-root "$H2R_MANO_ROOT" \
  --loader-python "$V2D_LOADER_ENV/bin/python" \
  --ik-python "$V2D_IK_ENV/bin/python" --device cpu \
  > "$RUN/logs/prepare.log" 2>&1
```

准备阶段直接调用 Python，因为它还需导入相邻 V2D 源码。`timed` 以准备命令的退出码退出，并在 `build.jsonl` 追加该阶段的墙钟、状态与 binding hash，失败的尝试同样记录，见[记录构建与在线计算耗时](../evaluation.md#记录构建与在线计算耗时)。方法另在 `prepared/preparation_timing.jsonl` 记录各子阶段（`assets`、`features`、`ik`、`seal`）的耗时，用于解释耗时构成；它不进入 binding 的 `files`，报告只使用 `build.jsonl`。`prepared/task/` 是 task 的独立副本（`task_id` 不变）；`h2r_binding.json`（格式 `flashchord-h2r-v4`）记录 `task_id`、`demo_id`、`robot_id`、IK 配方和方法产物的 hash。`flashchord-h2r-v3` 的准备目录（参考来自此前的 free-flyer IK）及其 checkpoint 仍可加载。只有全部阶段成功后生成的 `h2r_binding.json` 才能用于训练；失败检查 `prepare.log`，子阶段恢复见方法侧说明。

处理整个 suite 时，对 `bench list-suite "$SUITE"` 打印的每个 task 目录执行同一命令，每个 task 一个 `RUN`（含 `prepared/` 与 `build.jsonl`）。准备只用 CPU，特征阶段固定单个 torch 线程，各 task 可并行准备；同时运行的数量以 CPU 核数为上限。

## 3. 训练与部署产物

```bash
TRAIN_ARGS=(
  scripts/train_flash_sac.py experiment=h2r_sharpa_flash_sac
  "task.parquet='$PREPARED/h2r_binding.json'"
  reset.seed=42 training.seed=42
  logging.mode=offline logging.entity=null logging.project=h2r-bench-local
  logging.upload_checkpoints=false logging.upload_training_state=false
  "output_dir=$RUN/train" "hydra.run.dir=$RUN/hydra/train"
)
CHECKPOINT="$RUN/train/policy_250003456.safetensors"
flash "${TRAIN_ARGS[@]}" --cfg job --resolve > "$RUN/training_config.yaml"
CUDA_VISIBLE_DEVICES="$GPU" timed --stage train --artifact "$CHECKPOINT" -- "${FLASH[@]}" "${TRAIN_ARGS[@]}" \
  > "$RUN/logs/train.log" 2>&1
```

上例使用默认 250,003,456 environment steps 的最终 checkpoint。训练成功但没有生成 `$CHECKPOINT` 时 `timed` 以 1 退出；记录的 checkpoint hash 在汇总时与客户端上报的 hash 核对。续训同样经 `timed` 运行并追加到同一 `build.jsonl`。方法在 `train/training_timing.jsonl` 记录每次训练的 setup、编译与训练循环耗时及起止 environment step，字段见方法侧说明；报告不读取它。预算或保存规则变化时，显式选择该次训练实际生成的 checkpoint。`task.parquet` 沿用方法原生字段名，值必须为 `h2r_binding.json`。

默认训练是 **20 Hz 控制／100 Hz 物理（5 子步）、4096 个 world**。task 的名义步长（300 Hz）不是训练步长：方法的训练模型显式使用自己的积分步长，其余物理参数取自 task，并在创建 solver 时与 task 装配后的 `scene.xml` 逐项核对。只为检查链路的短训练须显式覆盖预算，并相应设置 `CHECKPOINT`，例如：

```bash
CHECKPOINT="$RUN/train/policy_2048000.safetensors"
CUDA_VISIBLE_DEVICES="$GPU" timed --stage train --artifact "$CHECKPOINT" -- "${FLASH[@]}" "${TRAIN_ARGS[@]}" \
  scene.world_count=512 training.total_environment_steps=2048000 \
  training.replay.capacity=1048576 training.replay.minimum_size=102400 \
  training.checkpoint.save_interval_environment_steps=2048000 > "$RUN/logs/train.log" 2>&1
```

这类 checkpoint（`policy_2048000.safetensors`）只说明链路可运行，不是正式结果。

### 准备部署初态

选定 checkpoint 后，在方法环境里运行一次首帧手型筛选。把筛选记为该任务的第二个 `prepare` 阶段，训练和原始输入准备仍沿用同一份构建记录。

```bash
CUDA_VISIBLE_DEVICES="$GPU" timed --stage prepare --artifact "${CHECKPOINT%.safetensors}.initial_hand.json" -- \
  "${FLASH[@]}" -m flash_chord.h2r.select_initial_hand --checkpoint "$CHECKPOINT" --prepared "$PREPARED"
```

保留完整 `prepared/`、训练配置、权重和同目录的 `<checkpoint_stem>.initial_hand.json`。方法在训练手指缩放范围内从第 0 帧运行无辅助 rollout，并用额外的 rollout 复验候选。保存的具名关节角和筛选结果绑定该 task、准备包与 checkpoint。筛选按任务的首帧穿透限值优先选择可行候选，限值默认为 2 cm，可用 `--max-penetration-m` 对齐所用协议。原生判据全部失败的任务也提交一个确定的姿态，bench 独立检查和计分。

## 4. 统一评估、计分与回放

预先声明 `method-sim` 和 `sim`，两种条件使用同一部署产物，各跑 10 条轨迹。以下命令沿用前文的变量与函数。`TASK` 来自 suite 时直接使用其中的 task 目录。

客户端使用 `h2r-evaluation-v2`：以 `hello.task_id` 核对 evaluator 运行的是准备时的 task，在 `start` 中声明方法身份 `flashchord`、checkpoint 的 **20 Hz 控制周期**（`control_dt_s = 1/20`）、读取的全部 body 和接触观测。每周期的物理步数由 `hello.dt_s` 换算，默认 300 Hz 评估下为 15；bench 侧不为方法配置控制频率。

FlashCHORD 需要接触观测，使用[接触采集](../evaluation.md#接触采集)的默认设置（手—物体与手—环境，排除手内与双手接触），启动 `evaluate-server` 时无须额外覆盖；方法只聚合手与交互物体的配对。以 `contact_sensing.enabled=false` 启动的评估服务会被客户端明确拒绝。

```bash
BATCH=$(bench create-evaluation-batch --root "$OUT/evaluation" --label flashchord)
bench prepare-metrics task="$TASK" batch="$BATCH" name=demo
SPEC="$BATCH/inputs/metric-specs/demo"
bench declare-evaluation --batch "$BATCH" --method flashchord --case demo \
  --task "$TASK" --spec inputs/metric-specs/demo --run-prefix flashchord \
  --group-prefix sharpa --backend mujoco --training-seed 42 --build-record "$RUN/build.jsonl"

MODE=sim
SOCKET="/tmp/h2r-flashchord-${MODE}-$$.sock"
CUDA_VISIBLE_DEVICES="$GPU" bench evaluate-server \
  task="$TASK" spec="$SPEC" mode="$MODE" backend=mujoco \
  num_trajectories=10 'seeds=[0,1,2,3,4,5,6,7,8,9]' training_seed=42 \
  socket="$SOCKET" batch="$BATCH" name="flashchord-$MODE" timeout_s=900 video.enabled=false \
  > "$BATCH/logs/server-$MODE.log" 2>&1 &
EVAL_PID=$!
trap 'kill "$EVAL_PID" 2>/dev/null || true' EXIT
until [ -S "$SOCKET" ]; do
  kill -0 "$EVAL_PID" || { cat "$BATCH/logs/server-$MODE.log"; exit 1; }
  sleep 1
done
flash -m flash_chord.h2r.evaluation \
  --socket "$SOCKET" --checkpoint "$CHECKPOINT" --prepared "$PREPARED" \
  --output "$BATCH/controllers/flashchord-$MODE" --timeout-s 900 \
  > "$BATCH/logs/controller-$MODE.log" 2>&1
wait "$EVAL_PID"
trap - EXIT
bench view-evaluation --run "$BATCH/rollouts/flashchord-sim" --task "$TASK" \
  --seed 0 --host 127.0.0.1 --port 11111
```

回放地址为 `http://127.0.0.1:11111`，远程访问需转发端口。视频在示例中关闭，回放读取实际物理记录。控制器输出目录保存上报的 binding、控制周期、hello、观测与动作，仅供方法诊断。产物路径及失败分母见[共同约定](README.md#运行与结果约定)。

### 方法内 rollout（method-sim，自报）

导出入口按 checkpoint 自带的配置重建训练环境（Newton／MuJoCo-Warp，100 Hz 物理、20 Hz 控制），采用原生的无辅助评估组合（VOC 的缩放与力矩上限为 0，没有自动 reset 和准备期），显式 reset 到第 0 帧，用 actor 的均值动作运行整段参考，10 个 world。两个原生评估入口默认要求 checkpoint 配套的手型文件。复制或恢复旧 checkpoint 时，可显式用 `--initial-hand reference` 复现原始 IK 对照。两种初始化均使用第 0 帧的腕部与物体状态，初速度为零。入口在每次运行时核对机器人姿态、零速度和 VOC 未施加，并要求按物理步记录的状态与原生记录器在控制步上的物体位姿一致。

```bash
METHOD_ROLLOUT="$RUN/method-rollout"
flash -m flash_chord.h2r.method_rollout --checkpoint "$CHECKPOINT" --prepared "$PREPARED" \
  --output "$METHOD_ROLLOUT"
bench import-method-rollout --package "$METHOD_ROLLOUT" --task "$TASK" --spec "$SPEC" \
  --batch "$BATCH" --name flashchord-method-sim
bench summarize-evaluations --batch "$BATCH"
```

导入规则见[方法内 rollout](../evaluation.md#方法内-rolloutmethod-sim自报)。一次导出约 40 秒。

方法判定是 FlashCHORD 自己的参考跟踪成功（`flash_chord.evaluation` 的 `chord_sr`，与 `scripts/evaluate_policy.py` 相同）：world 到达参考末尾、状态有限，且每个控制步的最大跟踪误差都在训练终止阈值内。这个判定包含腕部阈值，所以方法判定可以是 0／10 而共同 SR 是 10／10（下表 ARCTIC box：腕部位置误差在 28 s 附近达到 0.157 m，阈值 0.15 m，物体全程跟上）。跟踪失败不结束 world；训练环境自己的状态有效性或关节限位终止保留，world 在那里结束并记为 `method_terminated`。100 Hz 的记录与 30 Hz 网格不对齐，三分之二的网格时刻由三次样条插值得到。

已验证（suite `h2r-v1-15c73556`，2.5 亿步的 checkpoint，各 10 个 world）：

| 任务 | 方法判定 | method-sim SR／AUC10 | 已有 `sim` SR／AUC10 |
| --- | --- | --- | --- |
| ARCTIC `s01-box_use_01` | 0／10 | 100／90.66 | 100／90.24 |
| OakInk2 `scene_01__A001…__st00` | 10／10 | 100／93.76 | 100／93.69 |
| ARCTIC `s06-laptop_use_01_retake` | 0／10 | 0／31.07 | 0／31.01 |
| OakInk2 `scene_01__A004…__st00` | 2／10 | 0／0.0（`initial_collision`） | 0／0.0（`initial_collision`） |
| HOT3D `P0003_ebdc6ff7_seg001` | 0／10 | 0／5.15 | 0／4.87 |

五个任务的 controller sha256 与已有 `sim` rollout 的相同，checkpoint 无须重训。

## 范围与限制

suite `261123-1025-h2r-v1-mj4` 的 50 个 Sharpa 任务均已用当前的腕关节 IK（`flashchord-h2r-v4`）验证完整链路：准备、完整预算训练、部署手型筛选、MuJoCo `sim` 和方法内 `method-sim`。ARCTIC、OakInk2、HOT3D、TACO、DexterHand 各 10 个任务，两种模式各用 10 个评估 seed。同一 suite 此前也用 `flashchord-h2r-v3` 的准备产物（free-flyer IK）走通过同一链路；本页其余已验证结果（含上方方法内 rollout 的表格）均来自 v3。

v4 与 v3 运动学参考的对照见方法侧说明。

结构全部取自 task：任意数量的交互物体，每个物体一个自由根、任意数量的部件和铰链；桌面、额外盒状支撑和固定 mesh 全部进入训练场景；参与手取 `task.hand_sides`，单手任务只训练和控制该手。

在当前格式下，以下五个 task 各以 2,048,000 步的短训练（512 个 world）走通了“准备 → 训练 → 部署 → MuJoCo `sim` 评估（seed 0、1）”。第一轮用 suite `h2r-v1-00df5729`；第二轮在训练场景改用 MuJoCo 默认凸包上限（`flashchord-h2r-v3`）后，用统一滑动摩擦的 suite `h2r-v1-15c73556` 重跑：

| task | 结构 | 第一轮 | 第二轮（v3） |
| --- | --- | --- | --- |
| ARCTIC `s01-box_use_01` | 铰接盒，双手 | `object_deviation`（tick 6970／8880） | `object_deviation`（tick 6360／8880） |
| OakInk2 `…2023-04-19-09-48-20__st01` | 两个刚体，双手 | `target_end` | `target_end` |
| HOT3D `P0001_a9d6c83d_seg017` | 单刚体，双手，首帧悬空 | `object_deviation`（tick 1420／1520） | `target_end` |
| TACO `seq_20230930_121` | 工具与目标，双手 | `initial_collision`（tick 0） | `initial_collision`（tick 0） |
| OakInk2 `…2023-04-24-18-30-05__st06` | 铰接夹子加刚体及两个固定 mesh，仅右手 | `target_end` | `target_end` |

训练场景与 task 模型的物理一致性（方法仓库 `tests/test_h2r_physics.py`，见方法侧 `docs/h2r_inputs.md`）在 v3 下于 ARCTIC、OakInk2 双物体、TACO、OakInk2 夹子上通过；HOT3D `seg017` 在物体位于参考位姿时，有两个瓶子与桌面的接触只在 task 模型的 MuJoCo-Warp 推进中出现，原因尚未查明。

这两轮短训练的策略均为 SR 0。两轮均使用 MuJoCo `sim`。

这次短训练使用原始 IK 初态，其中 TACO 一例出现 `initial_collision`。第 0 帧 IK 姿态中左手拇指远节与桌面穿透 20.6 mm，超过默认 20 mm 阈值。作为补充诊断，把阈值声明为 30 mm（`--override initialization.max_penetration_m=0.03`，不属于标准条件）后，同一 checkpoint 的两个 seed 都运行到 `target_end`。

方法原生限制，遇到时明确报错：

- 交互物体的根固定在 world 上（原生 reset 与虚拟物体控制作用在自由根上）。
- 机器人不是 `sharpa_wave`（原生 IK、手部碰撞 link 与腕解码只有 Sharpa 实现）。
- 数据集没有已配置的 Sharpa IK 配方。ARCTIC 使用 `mano_to_robot_scale=1.0`，OakInk2、HOT3D 与 TACO 使用各自的上游配方（均为 `1.2`），DexterHand 使用前述通用默认值。

`evaluate_policy.py`／`view_policy.py` 是方法训练环境诊断；共同成绩只读取 bench rollout。

## 适配实现

面向开发者：fork 内 H2R 入口的模块分工与实现要点。

FlashCHORD 的 `flash_chord.h2r.evaluation` 和 ConTrack 的 `contrack_h2r.evaluate` 是独立客户端，复用各自完整控制器。ConTrack 的训练质量诊断 `contrack_h2r.native_rollout` 在其 MJLab 训练 setup 内运行，不调用 bench。方法侧生成 IK、特征、训练模型和 checkpoint；bench 不维护其策略算法。FlashCHORD 在方法侧将共同 30 Hz 参考采样到 checkpoint 的控制时钟（默认 20 Hz，历史 30 Hz 独立保留），默认训练／方法内诊断采用上游的 5 子步／100 Hz 物理；客户端声明 checkpoint 的控制周期并按其消费反馈，评估积分步长及共同终点仍由 bench 固定，与训练步长独立。原生 Sharpa 对照入口及资产保留在其 fork，不进入 bench。
