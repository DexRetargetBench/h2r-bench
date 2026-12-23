# Preprocessing

Preprocessing turns a source recording into a sealed demo package: the hand and object reference on a fixed clock, object meshes and collision geometry, table and supports, scene physics, and quality reports ([formats.md](formats.md)). All five datasets share one pipeline and differ only in the reader of the source data. The physical values define a consistent benchmark world; they are not quantities measured from the recordings.

## Setup

Install the bench with the `preprocess` extra (see the [README](../README.md)), download the raw data as described on the dataset pages, and set the roots you need:

| Variable | Content |
| --- | --- |
| `H2R_MANO_ROOT` | Directory that directly contains `MANO_LEFT.pkl` and `MANO_RIGHT.pkl` |
| `H2R_ARCTIC_ROOT`, `H2R_ARTIGRASP_ROOT` | [ARCTIC](datasets/arctic.md) and its ArtiGrasp physics assets |
| `H2R_OAKINK2_ROOT` | [OakInk2](datasets/oakink2.md) |
| `H2R_HOT3D_ROOT` | [HOT3D](datasets/hot3d.md) |
| `H2R_TACO_ROOT` | [TACO](datasets/taco.md) |
| `H2R_DEXTERHAND_ROOT` | [DexterHand](datasets/dexterhand.md) |
| `H2R_HRDEXDB_ROOT` | [HRDexDB](datasets/hrdexdb.md) (human sequences) |
| `H2R_DEXCANVAS_ROOT` | [DexCanvas](datasets/dexcanvas.md) |

TACO, OakInk2 and DexterHand can be fetched with [one command](datasets/download.md). For MANO, register on the [MANO website](https://mano.is.tue.mpg.de/), accept the license and download `mano_v1_2.zip`; the SMPL-X body model is not needed:

```bash
unzip /path/to/downloads/mano_v1_2.zip -d /path/to/body_models
export H2R_MANO_ROOT=/path/to/body_models/mano_v1_2/models
```

## Commands

```bash
# The whole suite: preprocess every included sequence, then assemble robots and tasks
h2r-bench prepare-suite suite_version=v0.4

# One sequence (profile = a file name under suites/v0.4/preprocess/<dataset>/sequences/)
h2r-bench preprocess-human-demo suite_version=v0.4 dataset=taco profile=seq_20230930_121
h2r-bench preprocess-human-demo suite_version=v0.4 dataset=arctic profile=s01-box_use_01 start=45 end=240

# Every included sequence of one dataset
h2r-bench preprocess-human-demo suite_version=v0.4 dataset=taco batch=true
```

`dataset` is `arctic`, `oakink2`, `hot3d`, `taco`, `dexterhand`, `hrdexdb` or `dexcanvas`. Give either `profile` or `batch=true`. Further arguments are Hydra overrides; `start`/`end` crop the window (zero-based source indices, end exclusive), and appending `--cfg job --resolve` prints the composed configuration without reading data. The command prints the package directory, `runs/preprocess/demos/<dataset>/<profile>/<key>/` by default. Suites are described in [suites](suites/README.md).

A package is identified by its content: changing the window, frequency, physics or processing settings gives a new package, and an existing package is reused, never overwritten. The first collision decomposition of a mesh can take several minutes; it is cached in `runs/cache/collision/`.

## Configuration

The configuration is in `suites/<version>/preprocess/`:

| File | Content |
| --- | --- |
| `config.yaml` | Base defaults: hands, clock, window, output and cache directories |
| `scene_defaults.yaml` | Shared scene physics, common table height and floor |
| `processing_defaults.yaml` | Quality, smoothing, support and collision check defaults |
| `<dataset>/<dataset>_defaults.yaml` | Dataset defaults |
| `<dataset>/sequences/<profile>.yaml` | One sequence: window, table, supports, object physics, evidence |
| `<dataset>/objects/` | Reusable nominal physics per object (all datasets except ARCTIC) |
| `<dataset>/sequences.yaml` | The `included` sequences |
| `<dataset>/segments/` | A segment list (in development): automatically selected HOT3D segments (rules in `hot3d/segments.yaml`) or the windows of Dexify's clips (settings in `dexify/list.yaml`) |

Each layer writes only its differences from the one above it. Only `included` sequences can be preprocessed (except OakInk2 `profile=source`), and the `included` sequences of the five datasets form the default suite. In a sequence YAML, `task.hand_sides` lists the hands that take part (a non-participating hand is not scored), `scene.table` gives the table top in dataset coordinates (the scene is then shifted to the common table height), and `object_scales` scales objects uniformly. When a sequence is first added, an agent fills in its YAML from the recording and short tests and records the reasoning under `evidence`; the dataset pages say what each dataset needs.

For a fixed robot, `scene.placement.yaw_deg` turns the entire demonstration, table and supports about the vertical. The table center then lands at `scene.placement.table_center_xy_m` and the tabletop at `scene.table.top_height_m`. A rectangular table can have its own orientation in the source frame (`scene.table.yaw_deg`).

## Quality labels and admission

Every package carries quality, support, collision and readiness reports. Each output frame of each object gets two labels, pose reliability and velocity reliability, from residuals against its neighbors. Hands are not labeled. Frames are never deleted or filled in, and the metrics do not skip unreliable frames; a method may use the labels for its own input processing.

Objects that support the interaction objects at the first and last frame are kept as fixed background bodies; with `support.detection: configured`, only the authored table and supports carry them. Optional checks (switches in `processing_defaults.yaml`, overridable per dataset or sequence): object-object penetration on every output frame (`collision_check.enabled`, on for TACO and DexterHand), hands-free rest checks (`support.rest_checks_enabled`), and smoothing (`smoothing.enabled`, on for OakInk2).

A package can become a task only when `readiness.json` has `ready=true`. Admission is blocked by an unresolved endpoint support, a failed FK or scene check, a penetration or rest failure when those checks are on, or smoothing on an object with a hinge. Quality labels are warnings only. `ready=true` covers only the enabled checks; it does not mean a robot can complete the task.

## Viewing a demo

`view-human-demo` replays a demo package in the browser; it needs no raw data, MANO or GPU (`viser` and `preprocess` extras):

```bash
h2r-bench view-human-demo demo=/path/to/demo viewer.port=11111
```

For several packages, pass `collection=/path/to/demos.yaml`, a YAML that maps labels to demo package paths. The viewer listens on `127.0.0.1`; forward the port with `ssh -N -L 11111:127.0.0.1:11111 <host>` for remote use. Its panels show the geometry, the compiled physics and the quality, support and collision reports, with jumps to anomalous frames. Replay of robot rollouts is in [evaluation/README.md](evaluation/README.md).
