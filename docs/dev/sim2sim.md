# 实验性 sim2sim backend

本页面向开发者，记录 MotrixSim 路径的接口与已知缺口。标准评估只使用 MuJoCo／MJWarp，见[评估协议](../evaluation-protocol.md)。

`sim2sim`（MotrixSim）不纳入标准评估，也不作为标准验收的必跑项。以下接口与诊断信息保留用于后续完善支持及明确指定的跨引擎实验。

显式选择 `mode=sim2sim` 时使用 `backend=motrixsim`；该模式不增加 DR，`dr.enabled=true` 会在创建世界前报错。执行入口统一经 UniSim 创建、初始化和推进世界。可选依赖为 `unisim-core`（在 `pyproject.toml` 中以 git commit 固定）、`motrixsim-core==1.0.0`。本页的行为与缺口在 UniSim 2.2.4、MotrixSim 0.10.1 上核对，尚未在当前锁定版本重新验证。

```bash
UV_PROJECT_ENVIRONMENT=/path/to/sim2sim-env \
  uv sync --locked --extra evaluation --extra motrix --python 3.11

UV_PROJECT_ENVIRONMENT=/path/to/sim2sim-env \
  uv run --no-sync h2r-bench evaluate-server \
  task=/path/to/task spec=/path/to/metric-spec mode=sim2sim backend=motrixsim \
  contact_sensing.enabled=false \
  num_trajectories=2 'seeds=[11,23]' socket=/path/to/shared/eval.sock \
  output=/path/to/motrix-rollout
```

该 backend 尚未实现接触观测，须显式设置 `contact_sensing.enabled=false`，否则在创建世界时拒绝。demo 启用了预处理碰撞查询的任务只核对过 MuJoCo／MJWarp 几何，其他 backend 同样被拒绝。

Motrix 经 UniSim `create_backend("motrix", num_envs=N)`、公开 `set_physics_state` 初始化和 tensor step 执行。初始化使用完整 `[time, qpos, qvel]` snapshot，覆盖任务的全部浮动物体和机器人关节；不使用仅暴露所选 base 与驱动关节的 tensor reset。MuJoCo 只编译源 MJCF、核验封存物理和执行共同初态几何检查。运行时 MJCF 展开源参数并导出凸包 OBJ；每物理 tick 按实际 q/dq 计算源编译后的 affine servo，依次进行 ctrl、actuator force、joint actuator force 限幅，再通过 unit-gear motor 施加。该显式反馈与 MuJoCo `implicitfast` 的执行器积分不同，记录的 `actuator_force` 是两级力限幅后的实际关节力。

Motrix 启动时从 `conf/evaluation/backends/motrix.yaml` 读取原生 solver 设置，共同质量、惯量、摩擦、重力、步长、执行器和限位来自封存 MJCF。`native_physics.backend_config` 保留文件 hash、解析参数和配置内容 hash；`run.json.backend_config_sha256` 引用同一请求配置身份。

Motrix 使用 float32、PGS；solver 类型核对 MSD 导入设置，原生对象没有独立类型 readback。iterations／tolerance 显式应用并回读。审计还覆盖质量、惯量、CoM、关节、碰撞候选、材料与重力补偿；接触软化、摩擦混合和限位响应仍可不同。初始化核对真实 body 位姿。`compiled.json` 保存源与运行时 MJCF／凸包 hash、执行器参数、实际参数与差异说明。接触观测和非零 joint anchor 当前明确未支持。pose 关节（`vw_free_sharpa_wave` 的 free joint 腕）在这条路径上没有驱动：UniSim 的 Motrix 适配层没有声明浮动根伺服，bench 也没有在显式伺服中实现它，这类 task 以 `unsupported_backend` 结束。

已观察到的 Motrix 与 MuJoCo 接触平滑性差异不因统一调用入口而视为已修复。
