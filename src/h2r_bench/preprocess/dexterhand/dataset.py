"""DexterHand 60 Hz sessions: one left hand and one rigid primitive, without dropping frames.

Conventions follow the official viewer (Dataset/visualize.py at VIEWER_REVISION): left MANO with a
flat mean and no PCA, vertices posed with zero global orientation and translation and then rotated
about the source origin, `world = R(hand_orientations_axis_angle) v + hand_translations`; objects use
xyzw quaternions; the source frame is right-handed with -Z up.
"""

from math import ceil
from pathlib import Path
import re

import numpy as np
from scipy.spatial.transform import Rotation

from h2r_io import mano as common

from h2r_io.files import sha256

from ..bundle import frame_window
from ..mano import metadata as mano_metadata, to_common

DATASET_REVISION = "b396b1356f2c786054e41391291172cf5d1e960d"
VIEWER_REVISION = "2408390de29298f391400ebd545ff8ded9fa9714"
SOURCE_HZ = 60
NATIVE_HZ = 20  # The 60 Hz release smooths and interpolates the 20 Hz reconstruction; frame 3k is 20 Hz frame k.
CLASSES = {"Cuboid": 3, "Cylinder": 2, "Plate": 2, "Prism": 2, "Ring": 3}  # object_size entries
# Rotation by 180 degrees about X: the source's -Z up becomes the benchmark's +Z up.
SOURCE_TO_BENCHMARK = np.diag([1., -1., -1., 1.])
ARRAYS = ("hand_translations", "hand_orientations_axis_angle", "hand_poses", "hand_shapes",
          "object_translations", "object_orientations_quat_xyzw")


def session_path(root, session, fps=SOURCE_HZ):
    if not isinstance(session, str) or not re.fullmatch(rf"({'|'.join(CLASSES)})_\d{{2}}", session):
        raise ValueError(f"Invalid DexterHand session: {session}")
    return Path(root) / f"{session}-fps_{fps}.npz"


def read_metadata(path):
    """The official metadata dictionary; it is the one pickled entry of a trusted, hash-pinned NPZ."""
    with np.load(path, allow_pickle=True) as data:
        meta = data["metadata"].item()
        count = len(data["hand_translations"])
    if not isinstance(meta, dict):
        raise ValueError(f"Invalid DexterHand metadata: {path}")
    return meta, count


def primitive_spec(meta, session):
    """Object class and full size in metres, checked against the session name."""
    kind, size = meta.get("object_class"), np.asarray(meta.get("object_size"), dtype=float)
    if (meta.get("mocap_session_name") != session or kind != session.rsplit("_", 1)[0]
            or size.shape != (CLASSES[kind],) or not np.isfinite(size).all() or (size <= 0).any()
            or (kind == "Ring" and size[1] >= size[0])):
        raise ValueError(f"DexterHand metadata does not describe the {session} primitive")
    return kind, size.tolist()


def segments(meta, count):
    starts = [int(s) for s in meta.get("index_init_frame", [0])]
    if not starts or starts[0] != 0 or starts != sorted(set(starts)) or starts[-1] >= count:
        raise ValueError("Invalid DexterHand index_init_frame")
    return starts


def read_sequence(root, config, mano_dir):
    session = config["sequence"]
    path, native = session_path(root, session), session_path(root, session, NATIVE_HZ)
    meta, count = read_metadata(path)
    native_meta, native_count = read_metadata(native)
    if meta.get("fps") != SOURCE_HZ or native_meta.get("fps") != NATIVE_HZ:
        raise ValueError("Expected the 60 Hz DexterHand release and its 20 Hz source")
    kind, size = primitive_spec(meta, session)
    authored = config["primitive"]
    if (authored["object_class"] != kind or authored["size_m"] is None
            or not np.allclose(authored["size_m"], size, rtol=0, atol=1e-12)):
        raise ValueError(f"Configured primitive differs from the {session} metadata: {kind} {size}")
    starts, native_starts = segments(meta, count), segments(native_meta, native_count)
    # The 60 Hz release is three samples per 20 Hz frame; this ties the provenance mapping to the files.
    if count != 3 * native_count or starts != [3 * s for s in native_starts]:
        raise ValueError("The 60 Hz release does not map onto the 20 Hz source as frame 3k -> k")
    start, end = frame_window(config["start"], config["end"], count)
    if any(start < s < end for s in starts):
        raise ValueError("The window crosses an official index_init_frame sequence boundary")
    with np.load(path, allow_pickle=False) as data:  # Every entry except metadata is a numeric array.
        source = {name: data[name][start:end].astype(float) for name in ARRAYS}
        lengths = {len(data[name]) for name in ARRAYS}
    n = end - start
    shapes = dict(hand_translations=(n, 3), hand_orientations_axis_angle=(n, 3), hand_poses=(n, 45),
                  hand_shapes=(n, 10), object_translations=(n, 3), object_orientations_quat_xyzw=(n, 4))
    if lengths != {count} or any(source[k].shape != s or not np.isfinite(source[k]).all() for k, s in shapes.items()):
        raise ValueError("Invalid DexterHand source arrays")
    invalid = np.asarray(meta["invalid_point_value"], dtype=float)
    if np.isclose(source["object_translations"], invalid, rtol=0, atol=1e-9).all(-1).any():
        raise ValueError("The object is missing in the window; no frames are dropped or filled")
    validity = config["quality"]["validity"]
    if not np.allclose(np.linalg.norm(source["object_orientations_quat_xyzw"], axis=-1), 1,
                       rtol=0, atol=validity["quaternion_norm_atol"]):
        raise ValueError("Invalid DexterHand object quaternion")
    shape = source["hand_shapes"][0]
    if not np.allclose(source["hand_shapes"], shape, rtol=0, atol=validity["mano_shape_atol"]):
        raise ValueError("DexterHand hand shape changes within the window")

    rotation = SOURCE_TO_BENCHMARK[:3, :3]
    objects = Rotation.from_matrix(rotation) * Rotation.from_quat(source["object_orientations_quat_xyzw"])
    hand = Rotation.from_rotvec(source["hand_orientations_axis_angle"])
    # Absolute MANO rotations: the source rotation about the origin is the wrist rotation, and the
    # wrist lies at R j0 + t, where j0 is the unposed wrist of the zero-orientation, zero-translation hand.
    quat = np.concatenate([hand.as_quat(scalar_first=True)[:, None],
                           Rotation.from_rotvec(source["hand_poses"].reshape(-1, 3))
                           .as_quat(scalar_first=True).reshape(n, 15, 4)], axis=1)
    wrist = hand.apply(common.rest_wrist(mano_dir, "left", shape)) + source["hand_translations"]
    quat, trans = to_common(mano_dir, "left", quat, wrist, shape, translation="wrist", transform=SOURCE_TO_BENCHMARK)
    ids = np.arange(start, end, dtype=np.int64)
    arrays = dict(source_frame=ids, source_time_s=ids / SOURCE_HZ, time_s=(ids - start) / SOURCE_HZ,
                  part_pos_m=(source["object_translations"] @ rotation.T)[:, None],
                  part_quat_wxyz=objects.as_quat(scalar_first=True)[:, None],
                  left_mano_quat=quat, left_mano_trans=trans, left_mano_shape=shape)
    segment = max(s for s in starts if s <= start)
    reference = dict(format="h2r-dexterhand-source-v1", dataset="dexterhand", dataset_revision=DATASET_REVISION,
        subject=None, sequence=session, object=session, status="reference_only",
        source_frame_range=[start, end], source_frame_count=count, stop_exclusive=True,
        source_hz=float(SOURCE_HZ), reference_hz=float(SOURCE_HZ), speed=1., duration_s=float(arrays["time_s"][-1]),
        frame_convention=dict(
            source="60 Hz release, zero-based frames; official smoothing and interpolation of the 20 Hz reconstruction",
            native_20hz=f"60 Hz frame 3k is 20 Hz frame k; frames in the window: [{ceil(start / 3)}, {ceil(end / 3)})",
            native_20hz_frame_range=[ceil(start / 3), ceil(end / 3)],
            index_init_frame=starts, segment_start=segment,
            clock_basis=f"metadata fps; official visualize.py at {VIEWER_REVISION}"),
        coordinates=dict(units="metres", quaternion="wxyz", source_up="-z", benchmark_up="+z",
                         source_to_benchmark=SOURCE_TO_BENCHMARK.tolist(),
                         benchmark_to_source=np.linalg.inv(SOURCE_TO_BENCHMARK).tolist()),
        mano=mano_metadata(sides=["left"], source=(
            "Left hand only: 45 axis-angle finger coefficients with a flat mean; vertices with zero global "
            "orientation and translation rotated about the source origin, then translated")),
        object_geometry=dict(part_order=[session], source_ids={session: session}, mesh_unit_to_m=1.,
                             primitive=dict(object_class=kind, size_m=size,
                                            convention=f"official visualize.py at {VIEWER_REVISION}; axis along local Y")),
        inputs={"source_60hz": dict(path=str(path.resolve()), sha256=sha256(path)),
                "source_20hz": dict(path=str(native.resolve()), sha256=sha256(native))},
        evaluation=None)
    return reference, arrays
