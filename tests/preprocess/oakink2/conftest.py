import pickle

import numpy as np
import pytest

@pytest.fixture
def oak_source(tmp_path):
    root = tmp_path / "oakink2"
    (root / "anno_preview").mkdir(parents=True)
    ids = list(range(17, 26))
    q = np.tile(np.array([1.,0,0,0]), (1,16,1))
    raw = {"mocap_frame_id_list": ids, "obj_list": ["target", "context"],
           "raw_mano": {i: {f"{s}__{k}": v.copy() for s in ("lh","rh") for k,v in
                {"pose_coeffs":q,"tsl":np.array([[.1,.2,.3]]),"betas":np.zeros((1,10))}.items()} for i in ids},
           "obj_transf": {}}
    for obj in raw["obj_list"]:
        raw["obj_transf"][obj] = {}
        for i in ids:
            t = np.eye(4)
            t[:3,3] = [.1 if obj == "target" else -.1, .2+i/120, .3]
            raw["obj_transf"][obj][i] = t
    path = root / "anno_preview/scene++seq.pkl"
    path.write_bytes(pickle.dumps(raw))
    return root, path, raw
