# HRDexDB

## Download

The bench reads the human sequences of [HRDexDB](https://huggingface.co/datasets/HRDexDB/HRDexDB) (CC BY-NC 4.0;
MANO has its own license) at revision `cf972925eab6645202b53e79385ea5ce84c787a6`. Videos and robot data are not
needed. Download these paths of that revision into the root; the hub limits file requests, so a download may need
several passes:

```text
$H2R_HRDEXDB_ROOT/
  human/<object>/<sequence>/hand/mano_params/<frame>.json
  object_6d_pose_v2/human/<object>_<sequence>.npz
  assets/mesh_v2/<object>/<object>.obj
```

Only the right hand is recorded. The capture frame is not level, so a sequence's configuration gives
`source_to_benchmark`.
