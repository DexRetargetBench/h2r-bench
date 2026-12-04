# DexterHand

## Download

DexterHand is the human hand-object data of the [DexterCap](https://pku-mocca.github.io/Dextercap-Page/) capture system, from the official repository [pku-mocca/DexterHand](https://huggingface.co/datasets/pku-mocca/DexterHand) (license `Apache-2.0` per the dataset card; MANO has its own license), pinned at revision `b396b1356f2c786054e41391291172cf5d1e960d`. The download takes 7 rigid-body sessions (`Cuboid_00`, `Cuboid_01`, `Cuboid_02`, `Cylinder_00`, `Plate_00`, `Prism_00`, `Ring_00`), each as `<session>-fps_20.npz` and `<session>-fps_60.npz`, about 180 MB in total. The [one-command download](download.md) fetches them:

```bash
uv run --extra data h2r-bench download-data --kind raw --dataset dexterhand
export H2R_DEXTERHAND_ROOT=$PWD/h2r-data/raw/dexterhand
```

For a manual download, put the 14 NPZ files of that revision directly in `$H2R_DEXTERHAND_ROOT`; both frequencies of each session are needed. The data is public and needs no extraction. Only the left hand is decoded, but MANO is set up with both model files as in [preprocessing](../preprocess.md). For the fields, see the [official dataset card](https://huggingface.co/datasets/pku-mocca/DexterHand/blob/b396b1356f2c786054e41391291172cf5d1e960d/README.md).

## Preprocess one clip

```bash
h2r-bench preprocess-human-demo suite_version=v0.1 dataset=dexterhand profile=Cuboid_00_16200
```

A profile is `<session>_<60 Hz start frame>`.

## Conventions

- Left hand only (`task.hand_sides: [left]`) and one scored rigid body. The object is in the hand from the first to the last frame, with no grasp or release phase: the task is in-hand motion reproduction, and the accumulated rotation is much larger than in the other datasets.
- The 60 Hz file is read. It is the official smoothed interpolation of the 20 Hz reconstruction, not native 60 Hz observations, and is checked against the 20 Hz file. A window must stay within one recorded segment, with the object visible in every frame.
- The release has no meshes: closed meshes are generated from the object class and size in the metadata, following the official viewer. Mass, center of mass and inertia (`objects/`, one per session) are nominal.
- There is no table; a nominal ground 0.30 m below the lowest point of hand and object serves as the table, so a dropped object lands on it and the rollout continues. The object collision check is on.
- Known source limitations: the human fingertips start inside the object by about 3-6 mm (up to about 19 mm in some sessions), which affects only the human reference. Symmetric shapes can jump about their symmetry axis in the source; the selected windows avoid the detected jumps, and scoring does not treat symmetric poses as equivalent.

## Adding a clip

Add a sequence YAML under `sequences/` named after the session and start frame, with its window, nominal ground (`scene.table`) and `evidence`, and the profile to `included` in `sequences.yaml`.
