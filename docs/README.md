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
- [suites/](suites/README.md): task sets and suite versions; per set its tasks, versions and the data to download:
  [set 1](suites/set1.md) (50 diverse and challenging tasks, leaderboard), [set 3](suites/set3.md) (Dexify's large-scale tasks).
- [preprocess.md](preprocess.md): build demos from raw data, quality labels and admission, the hand motion corpus.
- [datasets/download.md](datasets/download.md): download the data in one command.
- Per dataset (download and preprocessing notes): [ARCTIC](datasets/arctic.md), [OakInk2](datasets/oakink2.md),
  [HOT3D](datasets/hot3d.md), [TACO](datasets/taco.md), [DexterHand](datasets/dexterhand.md),
  [HRDexDB](datasets/hrdexdb.md), [DexCanvas](datasets/dexcanvas.md).

## Developers

- [dev/design.md](dev/design.md): design, responsibility boundaries and trade-offs.
- [dev/architecture.md](dev/architecture.md): module map, data artifacts and command call chains.
