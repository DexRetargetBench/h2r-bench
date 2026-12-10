# TACO

## Download

The bench uses the complete TACO V1 from the official release repository [leolyliu/TACO](https://huggingface.co/datasets/leolyliu/TACO) (CC BY 4.0 as stated in the [TACO-Instructions README](https://github.com/leolyliu/TACO-Instructions#license); attribution: Liu et al., CVPR 2024), pinned at revision `fa8ed8b4cf5d46949b90ef852128811a2854066a`, not the pre-release on the TACO website. Only hand and object trajectories and object models are needed, about 14.6 GiB compressed and 25 GiB extracted. The [one-command download](download.md) fetches and extracts them:

```bash
uv run --extra data h2r-bench download-data --dataset taco
export H2R_TACO_ROOT=$PWD/h2r-data/raw/taco
```

For a manual download, take `Hand_Poses.zip`, `Object_Poses.zip` and `Object_Models.zip` at that revision and extract them into the root:

```text
$H2R_TACO_ROOT/
  Hand_Poses/<triplet>/<sequence>/{left,right}_hand{,_shape}.pkl
  Object_Poses/<triplet>/<sequence>/{tool,target}_<id>.npy
  object_models_released/<id>_cm.obj
```

The annotations are pickles; read only trusted official downloads. MANO is set up as in [preprocessing](../preprocess.md). For the file descriptions, see the [official repository](https://github.com/leolyliu/TACO-Instructions).

## Preprocess one sequence

```bash
h2r-bench preprocess-human-demo suite_version=v0.4 dataset=taco profile=seq_20230930_121
```

A profile is the sequence name with a `seq_` prefix, so that Hydra does not read it as an integer.

## Conventions

- Each profile is a complete sequence: both hands, source clock 30 Hz resampled to the common 30 Hz, no smoothing. Units and MANO follow the [pinned TACO-Instructions commit](https://github.com/leolyliu/TACO-Instructions/tree/fd3b5a6b39565ca6935a91d35d5e91dde03c5142).
- Two scored objects with free roots, `tool` and `target`, even when they share a mesh.
- Mass, center of mass and inertia (`objects/`) are nominal, not TACO measurements. The table is fixed just below the lowest point of the two objects at the first and last frame. The object collision check is on.
- The task is two-hand, two-rigid-body motion reproduction. Liquid, gel, cuttable material, threads and tool mechanisms are not modeled, so reproducing the motion does not mean completing the original action.

TACO V1 supplies 2,317 variable-length sequences across 151 tool–action–object combinations. [Set 2](../suites/set2-v0.0.md) considers every sequence at its original boundaries.

## Adding a selected sequence

Add a sequence YAML under `sequences/` (table and `evidence`), an object YAML under `objects/` for each new tool or target mesh, and the profile to `included` in `sequences.yaml`.
