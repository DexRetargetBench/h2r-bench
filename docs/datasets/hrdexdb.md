# HRDexDB

## Download

The bench reads the human sequences of [HRDexDB](https://huggingface.co/datasets/HRDexDB/HRDexDB) (CC BY-NC 4.0;
MANO has its own license), pinned at revision `cf972925eab6645202b53e79385ea5ce84c787a6`: the per-frame MANO fits,
the v2 object poses and the v2 object meshes. Videos and robot data are not needed. Download these paths of that
revision into the root, for example with `huggingface_hub.snapshot_download(..., allow_patterns=[...])`; the hub limits
the number of files fetched per five minutes, so a full download resumes several times.

```text
$H2R_HRDEXDB_ROOT/
  human/<object>/<sequence>/hand/mano_params/<frame>.json
  object_6d_pose_v2/human/<object>_<sequence>.npz
  assets/mesh_v2/<object>/<object>.obj
```

Only the right hand is recorded. The capture frame is not aligned with gravity, so a sequence configuration gives
`source_to_benchmark`.
