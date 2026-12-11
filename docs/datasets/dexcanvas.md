# DexCanvas

## Download

The bench reads the trajectories of [DexCanvas](https://huggingface.co/datasets/Dex-GEM/DexCanvas) (ODbL 1.0; the
hand model is MANO's, with its own license), pinned at revision `0dac88e7d1d11cea34077ed6d4991fa2b3aae6ed`. Camera
images are not needed. Download `data/manifest.json`, the `data/train-*.parquet` shards that hold the trajectories
you use (the manifest gives each shard's trajectory range) and `assets/objects/` into the root:

```text
$H2R_DEXCANVAS_ROOT/
  data/manifest.json
  data/train-<shard>.parquet
  assets/objects/<category>/mesh.stl
```

DexCanvas trajectories are rollouts of a physics simulation that reproduces motion capture, not the capture itself.
Only the right hand is recorded.
