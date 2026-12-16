# Evaluation videos

A video is rendered from the task package and the recorded rollout; it runs no policy and no physics, and a rendering failure never changes the physical results or scores. `evaluate-server` exports videos after each run by default (`video.enabled=false` turns this off), and `render-evaluation-video` re-renders an existing rollout.

Rendering needs the [bench environment](../../README.md) (the `video` extra for original textures) and a system `ffmpeg` with `libx264`.

## Rendering

```bash
# Object reference and the task's human hands, all recorded seeds
h2r-bench render-evaluation-video run=/path/to/rollout output=/path/to/new-video

# Seed 0 with a method's right-hand IK reference
h2r-bench render-evaluation-video run=/path/to/rollout output=/path/to/new-video 'seeds=[0]' \
  video.references.robot_hand.enabled=true \
  video.references.robot_hand.path=/path/to/robot-reference/manifest.json \
  'video.references.robot_hand.sides=[right]'
```

- `output` must not exist. Without `output`, the video is stored as the run's attachment, which the [results dashboard](README.md) plays.
- Add `task=/path/to/task` when the task path recorded in the run is not available on this machine.
- `evaluate-server` accepts the same `video.*` options.

## Main options

The settings are in [video/default.yaml](../../conf/evaluation/video/default.yaml) (size, camera, last-frame hold, reference layers).

| Option | Meaning |
| --- | --- |
| `video/appearance=presentation\|diagnostic` | Textured objects on white, without the floor plane (default), or solid colors on black ([appearance/](../../conf/evaluation/video/appearance)) |
| `video.references.object.enabled` | Object reference from the demo (on) |
| `video.references.human_hand.enabled` | Human hand reference from the demo (on) |
| `video.references.robot_hand.enabled` / `.path` | IK / retargeting reference exported by a method (off) |
| `video.appearance.texture=off` | Turn original textures off |

References are display layers only and take no part in control or scoring.

## Robot reference files

A method exports its IK / retargeting trajectory as an `h2r-robot-reference-v2` directory: a `manifest.json` (task `demo_id` and `robot_id`, `benchmark_world` frame, the NPZ path and sha256, the time array, and per hand the joint array, joint names and units) next to the NPZ. The joints of the hands must cover all robot joints of the task, and the timestamps must cover the whole task; nothing is filled in or extrapolated. The reader is [robot_reference.py](../../src/h2r_bench/evaluation/visualization/robot_reference.py).
