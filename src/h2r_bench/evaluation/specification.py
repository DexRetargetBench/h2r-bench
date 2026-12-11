"""Hydra configuration and immutable geometry/time bindings for common scoring."""

import hashlib
import json
import os
from pathlib import Path
import shutil

import numpy as np
from omegaconf import OmegaConf
from scipy.spatial.transform import Rotation, Slerp

from h2r_io.files import content_hash, member as file_in_bundle, sha256, write_json
from ..config import config_directory
from ..robots.model import colliding_geoms, finger_regions, hand_semantics
from .correspondence import load_correspondence
from .metrics import HAND_THRESHOLDS, pose_valid
from .recording import grid_stride
from .task import load_task

VERSION = "h2r-metrics-v1"


def compose_config(overrides=()):
    from hydra import compose, initialize_config_dir
    with initialize_config_dir(config_dir=str(config_directory() / "evaluation"), version_base="1.3"):
        return compose(config_name="prepare_metrics", overrides=list(overrides))


CONTACT = {"min_duration_frames": 1, "durations_ms": [200], "sampling": "physics_solve", "window": "full_task"}


def validate_contact(c):
    if not isinstance(c, dict) or set(c) != {"force_on_n", "force_off_n", *CONTACT}:
        raise ValueError("contact requires force_on_n, force_off_n, min_duration_frames, durations_ms, sampling and window")
    on, off = c["force_on_n"], c["force_off_n"]
    if (any(type(x) not in (int, float) or not np.isfinite(x) for x in (on, off)) or not 0 <= off < on):
        raise ValueError("contact forces must satisfy 0 <= force_off_n < force_on_n")
    if any(c[k] != v for k, v in CONTACT.items()):
        raise ValueError("This protocol fixes a one-frame minimum, a 200 ms CCR cutoff, physics-solve "
                         "sampling and the full task")


def validate_config(c):
    thresholds = {"position_threshold_m", "orientation_threshold_deg", "joint_threshold_deg"}
    keys = {"surface": {"num_points_per_body", "candidate_count", "seed"},
            "add_auc": {"max_distance_m"}, "filter": {"type"},
            "validation": {"quaternion_norm_atol"}, "aggregation": {"seed_std_ddof"}}
    # SR-Max, SR-Obj-Mean and SR-Mean are optional so that specifications sealed before them still load; they leave
    # them unavailable. SR-Mean builds on SR-Obj-Mean.
    object_rule, hand_rule = thresholds | {"position_metric"}, set(HAND_THRESHOLDS)
    rules = {"success": object_rule, "max_success": hand_rule, "object_mean_success": object_rule,
             "mean_success": hand_rule}
    keys.update({rule: fields for rule, fields in rules.items() if rule == "success" or rule in c})
    if "mean_success" in c and "object_mean_success" not in c:
        raise ValueError("mean_success needs object_mean_success")
    if set(c) != {*keys, "eval_hz", "contact"} or any(not isinstance(c[k], dict) or set(c[k]) != v
                                                      for k, v in keys.items()):
        raise ValueError("Unknown or missing metric configuration fields")
    positive = [c["eval_hz"], c["add_auc"]["max_distance_m"], c["validation"]["quaternion_norm_atol"]]
    if any(type(x) not in (int, float) or not np.isfinite(x) or x <= 0 for x in positive):
        raise ValueError("Metric frequencies, bounds and tolerances must be positive and finite")
    for rule, names in rules.items():
        if rule not in c:
            continue
        if "position_metric" in names and c[rule]["position_metric"] != "object_surface_mean":
            raise ValueError(f"This protocol judges position success by {rule}.position_metric=object_surface_mean")
        if any(type(c[rule][k]) not in (int, float) or not np.isfinite(c[rule][k]) or c[rule][k] < 0
               for k in names - {"position_metric"}):
            raise ValueError("Success thresholds must be finite and nonnegative")
    s = c["surface"]
    if (any(type(x) is not int for x in s.values()) or s["num_points_per_body"] < 1
            or s["candidate_count"] < s["num_points_per_body"] or s["seed"] < 0):
        raise ValueError("Invalid surface sampling counts or seed")
    if (c["add_auc"]["max_distance_m"] != 0.10 or c["filter"]["type"] != "none"
            or type(c["aggregation"]["seed_std_ddof"]) is not int
            or c["aggregation"]["seed_std_ddof"] != 1):
        raise ValueError("This protocol supports ADD-AUC10, no filter and sample std (ddof=1)")
    validate_contact(c["contact"])


def scored_objects(model, task, parts):
    """Group the scored parts by object: the parts articulated to one root, named after it.

    A hinged object is one object; objects that move independently are separate. Position success is
    judged per object, since a hinge error is already judged by its own angle.
    """
    roots = {root["body"]: name for name, root in task["object"]["roots"].items()}
    groups = {}
    for part in parts:
        top = model.body(task["object"]["parts"][part]).id
        while model.body(top).name not in roots and model.body_parentid[top]:
            top = int(model.body_parentid[top])
        groups.setdefault(top, []).append(part)
    # A scored part fixed in the world, outside every root, is an object of its own.
    return [{"name": roots.get(model.body(top).name, members[0]), "parts": members} for top, members in groups.items()]


def contact_binding(model, task, parts):
    """Concrete finger regions and target bodies of one task; None when its hand model has no finger map.

    Targets are the scoring parts' bodies that can make contact; context objects, scenery and
    other fingers are not targets.
    """
    import mujoco

    regions = finger_regions(model, task["semantics"]["hand"],
                             {side: hand for side, hand in task["semantics"]["hands"].items()
                              if side in task["hand_sides"]})
    if regions is None:
        return None
    touching = set(model.geom_bodyid[colliding_geoms(model)].tolist())
    targets = [(part, task["object"]["parts"][part]) for part in parts]
    targets = [(part, body) for part, body in targets if model.body(body).id in touching]
    if not targets:
        raise ValueError("No scoring part of the task has collision geometry")
    # Nominal weight of the free target parts and their rigidly attached bodies; a part on a fixed
    # root (welded to the world) carries no weight for the hand.
    mass = 0.0
    for _, body in targets:
        index = model.body(body).id
        chain, free = index, False
        while chain:
            free |= any(model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
                        for j in range(model.body_jntadr[chain], model.body_jntadr[chain] + model.body_jntnum[chain]))
            chain = int(model.body_parentid[chain])
        if free:
            rigid = [index] + [b for b in range(model.nbody) if model.body_weldid[b] == model.body_weldid[index]
                               and b != index and model.body(b).name not in {t for _, t in targets}]
            mass += float(model.body_mass[rigid].sum())
    return {"regions": regions["regions"], "finger_map": {k: regions[k] for k in ("source", "sha256")},
            "target_parts": [part for part, _ in targets], "target_bodies": [body for _, body in targets],
            "target_weight_n": mass * float(np.linalg.norm(model.opt.gravity)) or None}


def keypoint_binding(model, task, hands):
    """Bodies whose origins are each hand's keypoints on one task; None when its hand model has no keypoint map.

    The map lists, per finger, the bodies from the base to the tip. Every listed body must exist below
    that hand's wrist body and appear once. The wrist measurement frame is each hand's first keypoint
    and is not listed.
    """
    path = config_directory() / "evaluation" / "hands" / task["semantics"]["hand"] / "keypoints.yaml"
    if not path.is_file():
        return None
    source = path.relative_to(config_directory()).as_posix()
    data = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    fingers = data.get("keypoints") if isinstance(data, dict) and set(data) == {"keypoints"} else None
    if (not isinstance(fingers, dict) or not fingers or any(
            not isinstance(names, list) or not names or not all(isinstance(n, str) and "{side}" in n for n in names)
            for names in fingers.values())):
        raise ValueError(f"{source}: keypoints must map fingers to nonempty lists of '{{side}}' body patterns")
    bound = {}
    for side, hand in hands.items():
        wrist = model.body(hand["wrist_body"]).id
        bodies = [pattern.format(side=side) for patterns in fingers.values() for pattern in patterns]
        if len(set(bodies)) != len(bodies):
            raise ValueError(f"{source}: a body is listed twice for the {side} hand")
        for name in bodies:
            try:
                parent = model.body(name).id
            except KeyError:
                raise ValueError(f"Keypoint body missing from the model: {name}") from None
            while parent and parent != wrist:
                parent = int(model.body_parentid[parent])
            if parent != wrist or name == hand["wrist_body"]:
                raise ValueError(f"Keypoint body is not below the {side} wrist: {name}")
        bound[side] = bodies
    return {"hands": bound, "keypoint_map": {"source": source, "sha256": sha256(path)}}


# The human hand on the metric grid, per hand in grid_reference.npz as human_<side>_<name>.
HUMAN_REFERENCE = ("wrist_position_m", "wrist_wxyz", "fingertips_m")


def human_hand_binding(model, task, hands, reference, source_time, query):
    """The bench's MANO correspondence of each measured hand and its human reference on the metric grid.

    Returns (binding, arrays): the correspondence as the specification records it, and per hand the MANO wrist
    position, wrist rotation (wxyz) and correspondence fingertips, interpolated like the object reference.
    (None, {}) when the hand model has no correspondence.
    """
    correspondence = load_correspondence(task["semantics"]["hand"])
    if correspondence is None:
        return None, {}
    correspondence.check_model(model, hands)
    bound, arrays = {}, {}
    for side in hands:
        keys = [f"{side}_mano_trans", f"{side}_mano_quat", f"{side}_vertices_m"]
        if any(key not in reference for key in keys):
            raise ValueError(f"The demo has no MANO reference for the {side} hand")
        trans, quat, vertices = (reference[key] for key in keys)
        tips = correspondence.human_fingertips(vertices)
        if (trans.shape != (len(source_time), 3) or quat.shape[:2] != (len(source_time), 16)
                or not (np.isfinite(trans).all() and np.isfinite(quat[:, 0]).all() and np.isfinite(tips).all())):
            raise ValueError(f"Invalid MANO reference for the {side} hand")
        flat = tips.reshape(len(source_time), -1)
        grid = (np.column_stack([np.interp(query, source_time, v) for v in trans.T]),
                Slerp(source_time, Rotation.from_quat(quat[:, 0], scalar_first=True))(query).as_quat(scalar_first=True),
                np.column_stack([np.interp(query, source_time, v) for v in flat.T]).reshape(len(query), *tips.shape[1:]))
        arrays.update({f"human_{side}_{name}": value for name, value in zip(HUMAN_REFERENCE, grid)})
        bound[side] = {"mano_axes_in_wrist_frame": correspondence.mano_axes[side].tolist(),
                       "fingertips": [{"body": body, "xyz": point.tolist()} for body, (_, point)
                                      in zip(correspondence.robot_bodies(side), correspondence.robot_points)]}
    return {"hands": bound, "mano_vertices": list(correspondence.mano_vertices),
            "correspondence": {"source": correspondence.source, "sha256": correspondence.sha256}}, arrays


def sample_surface(vertices, faces, settings, identity):
    """Area-weighted triangle candidates followed by deterministic FPS."""
    triangles = np.asarray(vertices, dtype=np.float64)[faces]
    if not np.isfinite(triangles).all():
        raise ValueError("Non-finite object surface")
    area = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1) / 2
    keep = area > 0
    if not keep.any():
        raise ValueError("Object surface has zero area")
    triangles, weights = triangles[keep], area[keep] / area[keep].sum()
    seed = int.from_bytes(hashlib.sha256(f'{settings["seed"]}:{identity}'.encode()).digest()[:16], "big")
    rng = np.random.Generator(np.random.PCG64(seed))
    count, n = settings["candidate_count"], settings["num_points_per_body"]
    tri = triangles[rng.choice(len(triangles), size=count, p=weights)]
    u, v = rng.random((2, count))
    root = np.sqrt(u)
    candidates = (1 - root[:, None]) * tri[:, 0] + (root * (1 - v))[:, None] * tri[:, 1] + (root * v)[:, None] * tri[:, 2]
    chosen, distance, index = [], np.full(count, np.inf), 0
    for i in range(n):
        if i and distance[index] <= 0:
            raise ValueError("Not enough distinct surface candidates")
        chosen.append(index)
        distance = np.minimum(distance, np.sum((candidates - candidates[index])**2, axis=1))
        index = int(np.argmax(distance))
    return candidates[chosen], {"derived_seed": str(seed), "zero_area_faces": int((~keep).sum()),
                               "rng": "PCG64", "fps_start": 0, "fps_tie": "first_candidate"}


def body_surface(model, body_name, geom_names):
    """Compiled mesh/geom transforms, including fixed descendants, in body origin coordinates."""
    import mujoco
    body = model.body(body_name).id
    vertices, faces, resources = [], [], []
    offset = 0
    if not geom_names or len(set(geom_names)) != len(geom_names):
        raise ValueError("Surface geoms must be explicit and unique")
    for name in geom_names:
        geom = model.geom(name)
        if (geom.type[0] != mujoco.mjtGeom.mjGEOM_MESH or geom.contype[0] or geom.conaffinity[0]):
            raise ValueError(f"Expected visual surface mesh, not collision geometry: {name}")
        mid = int(geom.dataid[0])
        va, vn = int(model.mesh_vertadr[mid]), int(model.mesh_vertnum[mid])
        fa, fn = int(model.mesh_faceadr[mid]), int(model.mesh_facenum[mid])
        p = np.array(geom.pos)
        r = Rotation.from_quat(geom.quat, scalar_first=True)
        parent = int(geom.bodyid[0])
        while parent != body:
            if not parent or model.body_jntnum[parent]:
                raise ValueError(f"Surface is not rigidly attached to {body_name}: {name}")
            rotation = Rotation.from_quat(model.body_quat[parent], scalar_first=True)
            p, r = model.body_pos[parent] + rotation.apply(p), rotation * r
            parent = int(model.body_parentid[parent])
        v = r.apply(model.mesh_vert[va:va + vn].astype(float)) + p
        vertices.append(v)
        faces.append(model.mesh_face[fa:fa + fn] + offset)
        offset += vn
        resources.append({"geom": name, "mesh": model.mesh(mid).name,
                          "compiled_mesh_to_body_wxyz": [*p.tolist(), *r.as_quat(scalar_first=True).tolist()]})
    return np.concatenate(vertices), np.concatenate(faces), resources


# Where a specification was prepared: its location relative to the task and the record of its configuration,
# which holds absolute paths. Neither is part of its content.
LOCATION = ("spec_id", "task_path")
LOCATION_FILES = ("resolved_config.yaml",)


def spec_identity(spec):
    """The content hash of a specification: the same task, configuration and physics step give the same id."""
    content = {key: value for key, value in spec.items() if key not in LOCATION}
    content["files"] = {name: digest for name, digest in spec["files"].items() if name not in LOCATION_FILES}
    return content_hash(content)


def prepare_spec(task_path, output, config, *, physics_hz=None):
    """Seal the metric grid, reference and surface samples of one task at one evaluation physics step."""
    import mujoco
    validate_config(config)
    task_path, task = load_task(task_path, physics_hz=physics_hz)
    output = Path(output).resolve()
    if output.is_relative_to(task_path):
        raise ValueError("Metric output must be outside its sealed task")
    stride = grid_stride(task, config["eval_hz"], "Evaluation grid")
    ticks = np.arange(0, task["end_tick"] + 1, stride)
    times = ticks * task["dt_s"]
    model = mujoco.MjModel.from_xml_path(str(task_path / task["scene"]))
    # Only the hands the task uses are measured; a robot packaged whole may carry another.
    used = {side: hand for side, hand in task["semantics"]["hands"].items() if side in task["hand_sides"]}
    groups = task["semantics"]["joint_groups"]
    hands = hand_semantics(model, used, groups.get("base", {}).get("joints", []), groups.get("body", {}).get("joints", []))
    parts = task["object"]["scoring_parts"]
    if not parts or len(set(parts)) != len(parts) or not set(parts) <= set(task["object"]["parts"]):
        raise ValueError("Invalid scoring body selection")
    bodies = [task["object"]["parts"][name] for name in parts]
    if len(set(bodies)) != len(bodies):
        raise ValueError("Duplicate physical object body")
    body_ids = {model.body(n).id for n in bodies}
    for body in body_ids:
        p = body
        while model.body_parentid[p] and not model.body_jntnum[p]:
            p = int(model.body_parentid[p])
            if p in body_ids:
                raise ValueError("Fixed duplicate object parts must be merged")
    objects = scored_objects(model, task, parts)
    joint_names = list(task["object"]["joints"].values())
    all_joints = joint_names + [n for h in hands.values() for n in h["fingers"]["joints"]]
    if any(model.joint(n).type[0] != mujoco.mjtJoint.mjJNT_HINGE or not model.joint(n).limited[0] for n in all_joints):
        raise ValueError("Periodic joints need a declared unwrapping/velocity bound; only limited hinges supported")
    demo = Path(task["demo"])
    info = json.loads((demo / "reference.json").read_text())
    with np.load(demo / "reference.npz", allow_pickle=False) as data:
        ref = {key: data[key] for key in data.files}
    source_time = ref["time_s"]
    if (source_time.ndim != 1 or len(source_time) < 2 or not np.isfinite(source_time).all()
            or not (np.diff(source_time) > 0).all() or abs(source_time[0]) > 1e-12
            or not np.isclose(source_time[-1], times[-1], atol=1e-12, rtol=0)):
        raise ValueError("Invalid reference time domain")
    # Equal endpoints can differ by a few floating-point ulps (e.g. 50/300 vs 5/30).
    # Clamp only after validating the full domain; the recorded metric grid is unchanged.
    query = np.clip(times, source_time[0], source_time[-1])
    poses = np.empty((len(times), len(parts), 7))
    order = info["object_geometry"]["part_order"]
    if len(set(order)) != len(order) or set(task["object"]["parts"]) != set(order):
        raise ValueError("Reference and physical parts differ")
    for col, part in enumerate(parts):
        index = order.index(part)
        p, q = ref["part_pos_m"][:, index], ref["part_quat_wxyz"][:, index]
        if not pose_valid(np.column_stack((p, q)), config["validation"]["quaternion_norm_atol"]).all():
            raise ValueError("Invalid reference object pose")
        poses[:, col, :3] = np.column_stack([np.interp(query, source_time, v) for v in p.T])
        poses[:, col, 3:] = Slerp(source_time, Rotation.from_quat(q, scalar_first=True))(query).as_quat(scalar_first=True)
    joints = np.empty((len(times), len(joint_names)))
    for i, name in enumerate(task["object"]["joints"]):
        key = task["object"]["reference_joint_keys"][name]
        if key not in ref or ref[key].shape != source_time.shape or not np.isfinite(ref[key]).all():
            raise ValueError(f"Missing/invalid reference for joint {name}")
        joints[:, i] = np.interp(query, source_time, ref[key])
    samples, geometry = [], []
    for part, body in zip(parts, bodies):
        vertices, faces, resources = body_surface(model, body, task["object"]["surface_geoms"][part])
        identity = content_hash({"body": body, "vertices": vertices.tolist(), "faces": faces.tolist()})
        points, sampling = sample_surface(vertices, faces, config["surface"], identity)
        samples.append(points)
        geometry.append({"part": part, "body": body, "geometry_hash": identity,
                         "resources": resources, "sampling": sampling, "coordinates": "body_origin_m"})
    protocol = {"format": VERSION, "parameters": config, "derivatives": "grid_positions_so3_forward_differences",
                "reference_interpolation": "linear_position_joint_slerp_body", "failure": "full_horizon_v1",
                "sampling": "area_pcg64_fps_v1",
                "reference_sampling": {"frequency_hz": info["reference_hz"],
                                       "endpoint_policy": info["sampling"]["endpoint_policy"]},
                "body_selection": "explicit_targets_equal_weight",
                "keypoint_positions": "wrist_frame_and_mapped_body_origins_at_recorded_joints",
                "human_hand_reference": "mano_wrist_and_correspondence_fingertips_linear_slerp_v1"}
    spec = {**protocol, "protocol_id": content_hash(protocol), "task_id": task["task_id"],
            "task_path": os.path.relpath(task_path, output), "reference": info,
            "robot_name": task["robot_name"], "robot_id": task["robot_id"],
            "parts": parts, "bodies": bodies, "objects": objects, "joint_names": joint_names,
            "joints": [{"name": n, "axis": model.joint(n).axis.tolist(), "range_rad": model.joint(n).range.tolist(),
                        "qpos0_rad": float(model.qpos0[int(model.joint(n).qposadr[0])]), "periodic": False} for n in joint_names],
            "hands": hands, "geometry": geometry,
            # Ticks count steps of this physics step; a run with another step cannot use this specification.
            "dt_s": task["dt_s"], "stride_ticks": stride, "end_tick": task["end_tick"],
            "n_frames": len(times),
            "configuration_sources": {name: sha256(config_directory() / "evaluation" / name)
                                      for name in ("prepare_metrics.yaml", "metrics/default.yaml")},
            "success_thresholds_rad": {k: float(np.deg2rad(v)) for k, v in config["success"].items() if k.endswith("_deg")},
            "preparation_mujoco_version": mujoco.__version__,
            # The common rule is in parameters; these are this task's bodies.
            "contact": contact_binding(model, task, parts)}
    # World positions of these points come from the task model at the recorded joint positions.
    spec["keypoints"] = keypoint_binding(model, task, hands)
    # The human hand under the bench's correspondence; the robot side comes from the same kinematics.
    spec["human_hands"], human = human_hand_binding(model, task, hands, ref, source_time, query)
    output.mkdir(parents=True, exist_ok=False)
    try:
        np.savez_compressed(output / "surface_points.npz", points=np.asarray(samples))
        np.savez_compressed(output / "grid_reference.npz", poses=poses, joints=joints, tick=ticks, time_s=times,
                            **human)
        OmegaConf.save(OmegaConf.create({"task": str(task_path), "output": str(output), "physics_hz": physics_hz,
                                         "metrics": config}), output / "resolved_config.yaml", resolve=True)
        spec["files"] = {p.name: sha256(p) for p in sorted(output.iterdir())}
        spec["spec_id"] = spec_identity(spec)
        write_json(output / "metric_spec.json", spec)
    except Exception:
        shutil.rmtree(output)
        raise
    return output


def load_spec(path, task_path=None):
    path = Path(path).resolve()
    spec = json.loads((path / "metric_spec.json").read_text())
    if spec["format"] != VERSION or spec_identity(spec) != spec["spec_id"]:
        raise ValueError("Metric specification identity changed")
    # A sealed spec keeps the SR position rule it records; do not insert defaults into the hashed specification.
    validate_config(spec["parameters"])
    for name, digest in spec["files"].items():
        if sha256(file_in_bundle(path, name)) != digest:
            raise ValueError(f"Metric dependency changed: {name}")
    task_path, task = load_task(task_path if task_path is not None else path / spec["task_path"])
    if task["task_id"] != spec["task_id"]:
        raise ValueError("Metric specification and task identities differ")
    return task_path, spec
