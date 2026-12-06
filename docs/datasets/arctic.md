# ARCTIC

## Download

[Register on the ARCTIC website](https://arctic.is.tue.mpg.de/register.php), accept the data license, then download (logged in) the two official archives; RGB is not needed by default:

| File | Size | Content |
| --- | --- | --- |
| [raw_seqs.zip](https://download.is.tue.mpg.de/download.php?domain=arctic&resume=1&sfile=arctic_release/c7216c3b205186106a1f8326ed7b948f838e4907e69b21c8b3c87bb69d87206e/v1_0/data/raw_seqs.zip) | 215 MiB | MANO, SMPL-X, object and camera trajectories |
| [meta.zip](https://download.is.tue.mpg.de/download.php?domain=arctic&resume=1&sfile=arctic_release/c7216c3b205186106a1f8326ed7b948f838e4907e69b21c8b3c87bb69d87206e/v1_0/data/meta.zip) | 91 MiB | Object meshes, camera parameters, RGB synchronization offsets |

The links come from the [official file list](https://github.com/zc-alexfan/arctic/blob/49f3eb4b7f01663172576357bb3d95695d7a7689/bash/assets/urls/misc.txt).

```bash
export H2R_ARCTIC_ROOT=/path/to/arctic/unpack/arctic_data/data
mkdir -p "$H2R_ARCTIC_ROOT"
unzip /path/to/downloads/raw_seqs.zip -d "$H2R_ARCTIC_ROOT"
unzip /path/to/downloads/meta.zip -d "$H2R_ARCTIC_ROOT"
```

```text
$H2R_ARCTIC_ROOT/
  raw_seqs/<subject>/<sequence>.{mano,object,smplx,egocam.dist}.npy
  meta/misc.json
  meta/object_vtemplates/<object>/{bottom.obj,top.obj,object_params.json}
```

`<object>` is the sequence name before the first underscore (`notebook_use_02` -> `notebook`).

The mass, center of mass, inertia and hinge limits of the two parts come from the ArtiGrasp physics assets, which are not in the ARCTIC release. Take the `rsc/arctic` directory of [zdchan/artigrasp](https://github.com/zdchan/artigrasp) at commit `92fb30785da8938dc37328987f430eeaff0e9097` (a sparse checkout, about 90 MB):

```bash
git clone --filter=blob:none --no-checkout https://github.com/zdchan/artigrasp.git
git -C artigrasp sparse-checkout set rsc/arctic
git -C artigrasp checkout 92fb30785da8938dc37328987f430eeaff0e9097
export H2R_ARTIGRASP_ROOT=$PWD/artigrasp/rsc/arctic   # holds <object>/<object>.urdf
```

A sequence can instead set `input.physics_source: benchmark_nominal` and give these values in its YAML. MANO is set up as in [preprocessing](../preprocess.md).

## Preprocess one sequence

```bash
h2r-bench preprocess-human-demo suite_version=v0.2 dataset=arctic profile=s01-box_use_01
```

A profile is `<subject>-<sequence>`; the selection is in `suites/v0.2/preprocess/arctic/sequences.yaml`.

## Conventions

- Source clock 30 Hz; the complete sequence and both hands by default.
- Each sequence is one object with two parts, the free root `bottom` and `top` on an unactuated hinge; both parts are scored.
- The table is a finite static box whose height is set per sequence (required, not estimated). The table and the hinge friction and damping are benchmark assumptions chosen from the trajectory and short simulation tests, not ARCTIC measurements.

## Adding a sequence

Create `suites/<version>/preprocess/arctic/sequences/<subject>-<sequence>.yaml` from an existing one: table (`scene.table`, the lowest part height at a resting frame, an extent that leaves room for both hands), hinge friction and damping chosen with short tests (not copied or tuned from a method's result), and `evidence`. Add the profile to `included` in `sequences.yaml`, preprocess it, and check the replay and `readiness.json`.

## Viewing the original RGB

To compare with the real interaction, download one sequence's original images (the command asks for the ARCTIC login or reads `ARCTIC_USERNAME` / `ARCTIC_PASSWORD`), encode them as videos (needs `ffmpeg`) and open the browser viewer:

```bash
h2r-bench download-arctic-rgb --arctic-root "$H2R_ARCTIC_ROOT" \
  --subject s07 --sequence notebook_use_02 --archive-dir /path/to/images_zips
h2r-bench prepare-arctic-rgb --arctic-root "$H2R_ARCTIC_ROOT" \
  --subject s07 --sequence notebook_use_02 --output runs/visualization/arctic/s07/notebook_use_02
h2r-bench view-arctic-rgb --bundle runs/visualization/arctic/s07/notebook_use_02 --port 11118
```

Images are written under `$H2R_ARCTIC_ROOT/images/`, which must be writable. View `0` is egocentric and `1`-`8` are external; `prepare-arctic-rgb --help` lists the options for views, clips and close-ups.
