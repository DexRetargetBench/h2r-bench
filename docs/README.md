# Documentation

Start with the [README](../README.md): what the bench is, install and the Quickstart.

## Users

- [integrate-a-method.md](integrate-a-method.md): connect your method (read a task, write a controller, evaluate).
- [evaluation/](evaluation/README.md): run evaluations, batches, reports, the dashboard and releases.
  - [protocol.md](evaluation/protocol.md): the rules of the physical evaluation.
  - [metrics.md](evaluation/metrics.md): the metric table.
  - [video.md](evaluation/video.md): render evaluation videos.
  - [leaderboard.md](evaluation/leaderboard.md): submit results to the project page leaderboard.
- [formats.md](formats.md): demo, robot, task and suite package formats and the `h2r_io` loader.
- [robots.md](robots.md): robots, joint groups and control modes.
- [suites/](suites/README.md): suite versions; [v0.2](suites/v0.2.md), the current version: its tasks and the data to download.
- [preprocess.md](preprocess.md): build demos from raw data, quality labels and admission, the hand motion corpus.
- [datasets/download.md](datasets/download.md): download the data in one command.
- Per dataset (download and preprocessing notes): [ARCTIC](datasets/arctic.md), [OakInk2](datasets/oakink2.md),
  [HOT3D](datasets/hot3d.md), [TACO](datasets/taco.md), [DexterHand](datasets/dexterhand.md).

## Developers

- [dev/design.md](dev/design.md): design, responsibility boundaries and trade-offs.
- [dev/architecture.md](dev/architecture.md): module map, data artifacts and command call chains.
