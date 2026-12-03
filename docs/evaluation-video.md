# 评估视频、彩色外观与参考叠加

视频读取任务包和实际 physical rollout，不运行策略、不重新积分物理。自动评估结束后默认生成视频；已有记录可单独重渲染到新目录。

## 环境

使用 bench 环境（见 [README](../README.md#install)）中的 MuJoCo 和系统 `ffmpeg`（含 `libx264`）。原始物体贴图使用 `video` extra 的 Pillow，将 JPEG 转为 PNG。

渲染进程默认设置 `MUJOCO_GL=egl`，也可显式选择可用的其他 headless GL backend。人手使用 task 所含 demo 中已有的网格，不需要运行 MANO；机器人参考读取文件，不需要安装方法 runtime。

## 统一 Hydra 配置

[evaluate.yaml](../conf/evaluation/evaluate.yaml) 与 [render_video.yaml](../conf/evaluation/render_video.yaml) 通过 Hydra defaults 引用同一份 [video/default.yaml](../conf/evaluation/video/default.yaml)。其中包含录制开关、画幅、相机、末帧停留和参考层。

外观单独选择 `video/appearance=diagnostic|presentation`，定义在 [appearance/](../conf/evaluation/video/appearance)。两个外观均默认开启 object reference，关闭两种手参考；切换外观不改变参考开关或相机。

| 外观 | 实际物体 | 背景／机器人 |
| --- | --- | --- |
| `diagnostic` | 源纯色 | 黑色背景、源机器人材质 |
| `presentation`（默认） | 包中经核验的原始贴图；无原始外观时使用显式人工材质或 benchmark 默认色 | 浅灰背景、Sharpa 银灰外壳；弹性指腹沿用共同机器人模型的绿色材质 |

外观不按数据集区分。ARCTIC、OakInk2 等来源在预处理阶段统一为共同资产；评估视频只消费 demo 包中的共同 visual mesh、外观资源和物理记录，数据集名称仅保留作来源追溯。

`video.appearance` 中可覆盖 `texture`、`asset_root`、`background_rgb` 和 `headlight`；`name` 只记录所选外观。命令行通过配置组切换，直接修改 `video.appearance.name` 使其与配置组不一致会报错。未知机器人保留源材质并在元数据中说明。MuJoCo 基础高光不是 PBR／RTX 材质。

默认 1280×720；帧率统一为 rollout 的记录频率（`run.json.record_hz`，默认 30 Hz），每个记录帧渲染一次，不提供 `video.fps` 设置。相机沿用固定方位角 90°、俯角 −30°和共同参考几何自动居中／定距；参考层开关不重新取景。末帧按 `video.terminal_hold_s: 0.75` 重复，停留期间实际状态和所有参考同时冻结。失败前缀保持实际时长，无物理帧的 seed 不生成空 MP4。

`evaluate-server` 与 `render-evaluation-video` 都只接受 Hydra 的 `key=value` 写法；未知字段、非法颜色、手侧和类型均被拒绝。`texture` 在命令行可直接写 `video.appearance.texture=off`，在 YAML 中须写成 `"off"`，否则被解析为布尔值。

## 三个参考层

| 配置节点 | 默认 | 颜色／透明度 | 来源 |
| --- | --- | --- | --- |
| `video.references.object` | 开启 | 绿色 `[0.18, 0.82, 0.42, 0.28]` | task 所含 demo 的共同物体参考 |
| `video.references.human_hand` | 开启 | 蓝色 `[0.25, 0.55, 0.95, 0.22]` | task 所含 demo 的 MANO 人手网格，默认显示参与手 |
| `video.references.robot_hand` | 关闭 | 琥珀色 `[0.95, 0.62, 0.18, 0.24]` | 显式指定的方法 IK／重定向轨迹 |

每层有独立的 `enabled` 和 `rgba`。人手参考的 `sides=null` 随任务选择左右手，也可显式指定子集，或用 `video.references.human_hand.enabled=false` 关闭。机器人 IK 参考的 `sides` 默认是 `[left,right]`，在单手任务上启用时须指定参与手。参考均使用无贴图、低高光透明材质和正常深度遮挡；实际物体保留原始纹理。MuJoCo 原生透明排序在复杂交叉表面处仍有局限。

人手顶点按实际时间插值，固定拓扑 mesh 的顶点和法线逐帧上传，不重新编译每一帧。机器人参考按具名标量关节采样，用独立 data 做 FK，不覆盖实际机器人状态。参考不参与碰撞、控制或计分。

## 独立重渲染

```bash
# 彩色外观、默认物体与人手参考，并显式开启琥珀色机器人 IK 参考。
h2r-bench render-evaluation-video \
  run=/path/to/rollout output=/path/to/new-video 'seeds=[0]' \
  video/appearance=presentation \
  video.references.robot_hand.enabled=true \
  video.references.robot_hand.path=/path/to/robot-reference/manifest.json

# 默认显示物体参考和参与任务的 MANO 人手。
h2r-bench render-evaluation-video \
  run=/path/to/rollout output=/path/to/new-human-video

# 物体参考 + 指定方法的右手 IK 参考。
h2r-bench render-evaluation-video \
  run=/path/to/rollout output=/path/to/new-robot-video \
  video.references.robot_hand.enabled=true \
  video.references.robot_hand.path=/path/to/robot-reference/manifest.json \
  'video.references.robot_hand.sides=[right]'
```

任务记录的路径在本机不可用时，增加 `task=/path/to/task`。默认渲染全部记录 seeds；显式 seeds 必须唯一且存在。关闭物体参考使用 `video.references.object.enabled=false`。`video.enabled` 只控制自动导出，显式重渲染命令始终执行。

输出目录须不存在；省略 output 时使用 run 的视频附件位置。附件已有完整视频时，只要视频配置完全相同、`run.json` 未变，就可以补录其他 seed，新 seed 合并进同一份 `video.json`；配置不同、上次渲染未完成或 seed 已有视频时拒绝，此时改用新的输出目录。旧版 Sharpa 深灰指腹视频须在新目录中整组重渲染，以保持各 seed 的配色一致。已有 MP4 从不覆盖。视频输出不能位于 task 目录内。结果面板只播放 run 视频附件中的视频（见[结果面板](evaluation.md)）。

使用 `--cfg job` 查看 Hydra 组合结果。命令只使用本次配置，不隐式继承 run 中已保存的视频设置，也不修改 run 与 task 中的配置。导出会单独保存实际 `resolved_video.yaml`。

## 自动导出

`evaluate-server` 接受完全相同的 `video.*` 字段与 `video/appearance=...` 配置组，只用 Hydra 的 `key=value` 写法。例如在既有评估命令中增加：

```text
video/appearance=presentation
video.references.robot_hand.enabled=true
video.references.robot_hand.path=/path/to/robot-reference/manifest.json
video.references.human_hand.enabled=true
```

`video.enabled=false` 关闭自动录制，此时不检查未使用的机器人参考文件。启用自动录制且开启机器人参考时，在创建物理世界前核验参考路径、格式、手侧及其 `demo_id`／`robot_id` 绑定。评估器关闭控制连接与 backend 后，将解析的视频配置交给独立子进程；渲染不会重新读取 run 中另一份配置。运行后发生的资源变化、GL 或编码失败只影响视频附件，物理结果保持完整；修复后可用新输出目录补录。

## 机器人参考文件

机器人参考默认关闭。开启该层须设置 `video.references.robot_hand.enabled=true`，并用 `path` 指向参考目录或 `manifest.json`；单手参考还须设置对应 `sides`。缺少路径或来源不匹配时，自动评估在创建世界前报错，独立渲染在创建输出前报错。

参考使用方法无关的 `h2r-robot-reference-v2` 格式，由各方法自行导出，bench 不读取方法的内部产物。

| `manifest.json` 字段 | 内容 |
| --- | --- |
| `format` | `h2r-robot-reference-v2` |
| `task` | `{demo_id, robot_id}`，须与 task 的 demo 和 robot 身份一致 |
| `frame` | `benchmark_world` |
| `trajectory` | `{path, sha256}`：同目录下的 NPZ 及其 hash |
| `timestamps` | NPZ 中的时间数组名：从 0 起严格递增的物理秒，覆盖任务终点 |
| `components` | `left_hand`／`right_hand` 各自的 `q`（数组名，形状为时间 × 关节）、`joint_names`、`joint_units` 与可选 `validity`（布尔数组名） |
| `provenance` | 方法自由填写的来源记录，例如 `method`、`reference_id`、`retargeter`，原样写入视频元数据 |

两侧关节合起来须恰好覆盖 task 的全部关节，单位一致。

读取器核验 manifest 格式、`task` 绑定的 `demo_id` 与 `robot_id`、坐标系、trajectory 文件 hash、关节名与单位及时间覆盖，并记录所读文件的 hash。数值只来自 manifest 指明的 NPZ；不加载方法模型或其他方法产物。只有标量 slide／hinge 关节受到支持。左右手由组件的具名关节及机器人 body 树定位。

同一固定 IK 参考可用于多个评估 seed。所选时间的 validity 无效、缺少手侧、关节不匹配、缺文件或时间覆盖不足会明确报视频错误，不外推或使用实际机器人补足。提交的控制目标（`events.jsonl`）不作为 IK 参考。该显示层是方法专用参考，不定义共同评估目标。

## 贴图、产物与验证范围

ARCTIC 和 OakInk2 预处理为每个 visual OBJ 生成同目录的 `<mesh_stem>.appearance.json`（`h2r-mesh-appearance-v1`），携带 `textured`／`untextured` 状态、mesh hash、来源及可选图片。贴图、材质和源标记纳入输入身份；图片与 sidecar 随 `meshes/` 一起封存在 demo 包中，task 通过所含 demo 使用它们。评估渲染不需要原数据目录或 `asset_root`。

预处理核验单位换算后的逐三角面顶点及逐面 UV，允许 UV 接缝引起的顶点拆分，但不允许表面或 UV 改变。当前支持三角 OBJ、单个使用材质和无选项的 `map_Kd`，保留已知 `material_0.mtl`／`material.mtl` 名称差异处理。评估核验封存 sidecar／mesh／图片后，将图片转换为共享 PNG 并绑定 RGB texture slot；不会修改物理场景。

源 OBJ 无材质库或有 `NO_TEXTURE` 标记时记录缺少贴图的原因。OakInk2 sequence 可为没有贴图、材质和顶点颜色的物体显式配置 `appearance`，封存为 `display_material` 并标记 `benchmark_authored`；见[配置说明](preprocess/oakink2.md#无原始外观物体的显示材质)。没有人工配置时保留 benchmark 的默认显示色。`TRANSPARENT` 仅作为来源标记保存，不据此自动推测透明度或玻璃参数。已声明但缺失、被改动或与 mesh 不匹配的资源会报错，不静默降级。`texture="off"` 关闭图片；`presentation` 下仍应用显式人工材质。

visual mesh 在包内没有 sidecar 时保留 benchmark 显示色，在视频元数据标为 `unavailable`。此时可用 `video.appearance.asset_root` 指向独立的共同外观附件目录：其中 sidecar 文件名与 visual mesh 对应，mesh hash 必须匹配封存资产；目录里有其他 sidecar 却缺少所需的那一份时报错。视频元数据记录附件 hash；包内已封存的外观优先于外部附件。评估只核验并读取这些文件，不替换已有任务或物理记录。

输出包含解析视频配置、根目录 `video.json`／`video.log`、共享 `appearance/`，以及逐 seed 的 MP4、采样时钟／终止信息和 FFmpeg 日志。根元数据保存任务／方法绑定、输入 hash、渲染器、相机、外观和三个参考层的配置及来源。机器人参考另记录 manifest、数值文件 hash、方法 `provenance` 和采样语义；导出结束再次核验其输入。

当前包格式下，核对过 MuJoCo 3.11、Sharpa 双手／HOT3D 示例 rollout 的 presentation 外观、封存贴图与 object／human 参考导出，记录在 `runs/checks/20261115-unified-format/stage3-eval-smoke/video-600hz/`；`h2r-robot-reference-v2` 的读取与绑定核验目前只有单元测试（`tests/evaluation/test_video_references.py`）。
