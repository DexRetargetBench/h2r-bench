# DexCanvas

## Download

The bench reads the trajectories of [DexCanvas](https://huggingface.co/datasets/Dex-GEM/DexCanvas) (ODbL 1.0; MANO
has its own license) at revision `0dac88e7d1d11cea34077ed6d4991fa2b3aae6ed`. Camera images are not needed. Download
the manifest, the shards that hold your trajectories (the manifest gives each shard's range) and the object meshes:

```text
$H2R_DEXCANVAS_ROOT/
  data/manifest.json
  data/train-<shard>.parquet
  assets/objects/<category>/mesh.stl
```

DexCanvas trajectories are physics simulations that reproduce motion capture, not the capture itself. Only the right
hand is recorded.
