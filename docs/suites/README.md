# Task sets and suite versions

A **task set** is a group of human demonstrations chosen by one rule. A **suite version** is a directory
`suites/<version>/` that holds every input that determines the content of one set's tasks: the selected sequences
and their settings, the scene physics, the robot configurations and the robot model files. Each version builds one
official suite. Versions coexist; a new version does not retire an old one.

| Task set | Latest version | Tasks | Datasets |
| --- | --- | --- | --- |
| [Set 1: 50 diverse and challenging tasks](set1.md) | `v0.4` (leaderboard) | 50 | ARCTIC, OakInk2, HOT3D, TACO, DexterHand |
| [Set 3: Dexify's large-scale tasks](set3.md) | `set3-v0.0` | 10,037 | DexCanvas, TACO, HOT3D, OakInk2, HRDexDB |

Each set's page lists its versions, the data to download and how to build it.

Versions are named `set<N>-v<major>.<minor>`: the number of the task set, which is its identity and is never reused, and the version of that set. Task sets are independent; each may have its own scene physics. `v0.1`, `v0.2` and `v0.4` are versions of set 1 from before this naming and keep their names. A suite's `title` describes it and may change at any time; it is not part of the suite identity. Which updates are major or minor is the maintainers' call; as a guide, a change to what the set is (selection rules, robot, task protocol, coverage) raises the major version and a correction within it (single sequences, physics parameters, fixes) the minor one. Whether two results are comparable is decided per task by `task_id`.

## Tianji Scene10 (development)

[`tianji-scene10-v1`](../../suites/tianji-scene10-v1/suite/default.yaml) takes clips 02, 08, 12, 13, 21, 26, 35, 39, 42 and 50 in [Set 1](set1.md) v0.4 order. Each clip fixes the table and [scene placement](../preprocess.md) relative to one Tianji 696 stand facing +X. With the Set 1 data roots configured, build ten tasks per hand model (Sharpa Wave and Wuji Hand 2.2 Glove) with

```bash
uv run h2r-bench prepare-suite suite_version=tianji-scene10-v1
```

## Layout

```text
suites/
├── _meshes/<hand>/        # meshes shared by all versions, with source and license records; append-only
└── <version>/
    ├── release.json       # written at release; its presence means the version is frozen
    ├── suite/             # default.yaml (official suite), examples.yaml (example subset), split.yaml (optional train/test split)
    ├── preprocess/        # preprocessing configuration: scene and processing defaults, <dataset>/ sequences
    ├── physics/mujoco.yaml  # scene compilation options
    └── robot/             # <arm>_<hand>.yaml configurations and <arm>_<hand>/ model files
```

## Where a setting belongs

Ask: if it changes, does a regenerated demo, robot or task package change? If yes, it belongs in the version directory. Tool settings (output paths, workers, ports) and the evaluation protocol (metrics, DR, disturbance, video, per-hand finger, keypoint and MANO correspondence assignments in `conf/evaluation/hands/`) live in `conf/` and do not depend on the version.

Meshes are stored once in `suites/_meshes/<hand>/`, and each robot model's `manifest.yaml` locks the files it uses by sha256. Never edit a mesh in place; add a changed mesh under a new file name.

## Using a version

Every command that builds demos, robots or suites names the version; there is no default.

```bash
h2r-bench prepare-suite suite_version=v0.4                  # official suite
h2r-bench prepare-suite suite_version=v0.4 suite=examples   # example subset
h2r-bench preprocess-human-demo suite_version=v0.4 dataset=taco profile=seq_20230930_121
h2r-bench prepare-robot suite_version=v0.4 robot=vw_free_sharpa_wave
h2r-bench view-robot --suite-version v0.4
```

The suite is written to `runs/suites/<YYMMDD-HHMM>-h2r_suite_<version>/` (UTC time of its first build); methods, evaluation and scoring read only this sealed artifact. Sequences are preprocessed and tasks assembled in parallel, by default in up to 8 processes; `workers=<n>` sets the number. To build the tasks of one robot of a multi-robot version (a [result release](../evaluation/README.md) accepts only a single-robot suite), override `'suite.robots=[<name>]'` and set a different `suite.name`.

`h2r-bench check-suite runs/suites/<...>` compares a suite you built with the release record of its version, case by case; a suite built from part of a version is checked on the cases it holds. Ids are the same on every machine, so a matching suite is the released one, provided it was built with the code and the library versions of the release, which the command checks as well: build from the version's tag in the locked environment.

A package id names what the package was built from ([formats](../formats.md#conventions)), not the version number. A case with the same `task_id` in two versions is the same task, so its results carry over, and unchanged packages are reused from the cache.

## Versions and releases (maintainers)

| State | Marker | Rule |
| --- | --- | --- |
| Under development | No `release.json` | Change freely; build suites for experiments |
| Released | `release.json` present | Never modify the directory; tests check its content hash |

Ask the maintainers before creating a version; they choose the set number and the version.

**Creating.** Copy an existing version directory, delete its `release.json`, set `name` in `suite/default.yaml` to `h2r_suite_<version>`, remove unused sequence and object files, then make the changes.

**Releasing.**

1. Commit the version directory and the code, then build the official suite in a clean working tree: `h2r-bench prepare-suite suite_version=<version>`.
2. `h2r-bench freeze-suite-version <version> runs/suites/<...>-h2r_suite_<version>` writes `release.json` and prints the packages shared with other released versions.
3. Rebuild the example demo in `examples/demos/` from the formal suite and commit it.
4. Commit `release.json`, tag `suite/<version>` and add a row with its tag, `suite_id` and differences to the version table of the set's page (a new set gets its own page and a row in the table at the top of this page). Suites are not hosted: users build them from the raw datasets and check them with `check-suite`.

**Code.** There is one copy of the code. `main` can read and evaluate every released artifact, but a rebuild may not reproduce the same `suite_id`; rebuild from the version's tag. A code change that makes the same settings and inputs produce a different package raises the revision of its builder (`RECIPE_REVISION` for demos, `REVISION` for robots and for the task assembly), which gives the result a new id; a rebuild that changes a package under its old id is refused. Configuration schema changes must stay compatible with released directories; if they cannot, add the version to `REBUILD_ON_TAG_ONLY` in `tests/test_suite_versions.py` and note that it rebuilds only on its tag.

## Not in a version

- Evaluation-side hand semantics (`conf/evaluation/hands/<hand>/`), looked up by hand model name. A version that renames a hand model's bodies must give the hand model a new name.
- Raw data source revisions (`src/h2r_bench/data/download.py`).
- Method-side configuration, which lives in each method's repository.
