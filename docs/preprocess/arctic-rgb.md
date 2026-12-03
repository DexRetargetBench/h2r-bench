# ARCTIC 原始 RGB 查看

先按[数据下载说明](../dataset/arctic.md)准备轨迹、元数据与所需序列的 RGB。本页只介绍 `prepare-arctic-rgb` 视频生成和 `view-arctic-rgb` 浏览器查看；它们属于共同示范诊断，不产生物理成绩。

Python 使用 bench 的基础 `uv` 环境，无需 MANO、Viser、Torch 或仿真器。视频生成另需系统 `ffmpeg` 和 `ffprobe`。

## 生成与查看

```bash
uv run --no-sync h2r-bench prepare-arctic-rgb \
  --arctic-root /path/to/arctic/data \
  --subject s07 --sequence notebook_use_02 \
  --output runs/visualization/arctic/s07/notebook_use_02

uv run --no-sync h2r-bench view-arctic-rgb \
  --bundle runs/visualization/arctic/s07/notebook_use_02 \
  --view 8 --time 19.8667 --bookmark 19.8667 20.0333 \
  --reference-hz 120 --port 11118
```

使用支持 H.264 MP4 的浏览器打开 `http://127.0.0.1:11118`。远程使用 SSH 转发：

```bash
ssh -N -L 11118:127.0.0.1:11118 '<user>@<host>'
```

页面支持相机切换并保持源帧、播放速度、逐帧按钮与滑块、按源帧／源时间跳转、时间书签、指定区间慢放、当前帧的多视角图像，以及原始 JPG／MP4 链接。多视角展开时暂停视频以查看同一源帧。界面为英文。

生成视频默认选择全部 9 个视角，H.264、30 fps、最长边 1920 像素；`--views 0 8` 可仅生成需要的视角，`--max-size` 设置输出尺寸上限。原始图像保持完整分辨率，不写入 Git。查看器只提供本包的视频、所选范围的原图和自己的页面资源，不提供数据目录浏览。

输出包含 `rgb.json` 和 `videos/view_<n>.mp4`。清单记录源序列、帧窗口、同步偏移、编码参数、原图内容摘要和视频 SHA-256。同样输入重跑复用已验证视频；可以用同一输出目录追加相同设置的其他视角。源内容、窗口或编码设置改变时须选新输出目录。编码中断后只需重跑，已完成视角继续复用。生成文件是诊断缓存，不是评估协议或正式结果格式。

在另一台机器查看该产物时，使用 `view-arctic-rgb --arctic-root /new/path/to/arctic/data` 重定位原图。清单中的数据身份与帧对齐仍需匹配。`--ffmpeg`、`--ffprobe` 允许指定本机可执行文件。

## 帧号与时间

帧号均从 0 开始，时钟沿用当前 ARCTIC reader 的 30 Hz 播放约定。RGB 同步遵循官方 `src/mesh_loaders/arctic.py`：

```text
RGB 文件编号 = source_frame + meta/misc.json[subject].ioi_offset
source_time_s = source_frame / 30
video_time_s  = (source_frame - start) / 30
```

`ioi_offset` 按 subject 读取，不能固定成 1，也不能按文件排序自行推断。视频覆盖动作数组的 `[start, stop)`；原图包中的额外首尾图像仍保留在数据目录中，但不填充动作缺帧。缺少窗口内任一视角的任一帧会报错，不丢帧、不补帧。

`--reference-hz` 只用于对照显式声明的均匀重采样时钟；默认不显示 reference 帧。源帧 `r0` 对应 reference 的第 0 帧时，使用 `--reference-start-frame r0`：

```text
reference_frame = (source_frame - r0) / 30 * reference_hz
```

这适用于保持源物理时间、没有时间扭曲的均匀重采样。工具不读取方法内部 IK，也不自动推断其速度或起点。任意输入的 reference 帧会定位到最近的真实 RGB 帧，状态栏显示实际选中的源帧及对应 reference 帧，不伪造中间图像。

例如 `s07` 的 offset 为 1：120 Hz、起点源帧 0 的 reference 帧 2384 对应源帧 596、19.8667 s、`00597.jpg`；reference 帧 2404 对应源帧 601、20.0333 s、`00602.jpg`。

## 片段与特写

`prepare-arctic-rgb --start A --stop B` 只裁剪浏览视频，采用源帧半开区间。`--crop X Y WIDTH HEIGHT` 可为单个视角生成固定画面区域的特写，坐标为原始图像像素，必须是偶数且在图像范围内。例如：

```bash
uv run --no-sync h2r-bench prepare-arctic-rgb \
  --arctic-root /path/to/arctic/data --subject s07 --sequence notebook_use_02 \
  --views 8 --start 570 --stop 631 --crop 1120 730 720 540 \
  --output runs/visualization/arctic/s07/notebook_use_02-closeup
```

特写视频仍保留 30 Hz 源时钟；在页面选择 `0.25×` 慢放。观看速度与片段选择不修改数据、benchmark 任务或计分时钟。
