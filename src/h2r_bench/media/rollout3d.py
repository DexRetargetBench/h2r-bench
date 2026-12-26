"""A recorded rollout for the project page's 3D viewer: the robot asset and the rollout's rigid tracks.

The robot asset (robot.json, robot.bin.gz) is written once per robot and shared by every task and method: its
visual meshes, their materials and the body each one is fixed to. A rollout track (track.json, track.bin.gz)
holds, for every recorded frame of the shown seed, the pose of each robot body and of each manipulated object
part's visual mesh in the task scene. The page shows the track in the task's own 3D scene (web3d.py), so the
camera, lights, tables and the human reference stay those of the task.

Poses are quantized per track: the position as int16 within the track's bounds and the quaternion (wxyz) as
four int16, so a body costs 14 bytes per frame. The export measures the resulting vertex error and refuses one
above MAX_ERROR_MM. An object joint the physics pushed past its limit is shown at the limit (display only).
"""

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from h2r_io.files import sha256
from ..evaluation.recording import Recording
from .materials import mesh_arrays, robot_material
from .web3d import STYLE, Blob, pack_mesh

ROBOT_FORMAT = "h2r-web3d-robot-v1"
TRACK_FORMAT = "h2r-web3d-track-v1"
MAX_ERROR_MM = .5


def affine(position, quaternion):
    """(..., 4, 4) transforms of positions and scalar-first quaternions."""
    matrix = np.zeros((*np.shape(position)[:-1], 4, 4))
    matrix[..., :3, :3] = Rotation.from_quat(quaternion, scalar_first=True).as_matrix()
    matrix[..., :3, 3] = position
    matrix[..., 3, 3] = 1
    return matrix


def shown_within_limits(model, task, poses):
    """Show an object joint that was pushed past its limit at the limit.

    Simulated joint limits yield under load and the parts of one object do not collide with each other,
    so a closed lid squeezed by the fingers sinks a few degrees into the part below it and the surfaces
    show through one another. poses maps each part to its measured (T, 4, 4) body transforms and is
    corrected in place; the excess of each limited joint is returned.
    """
    import mujoco

    part_of = {model.body(body).id: part for part, body in task["object"]["parts"].items()}
    excesses = {}
    for name in sorted(task["object"]["joints"].values(), key=lambda name: model.joint(name).bodyid[0]):
        joint = model.joint(name)
        child, kind = int(joint.bodyid[0]), int(joint.type[0])
        parent = int(model.body_parentid[child])
        if not joint.limited[0] or kind not in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
            continue
        if child not in part_of or parent not in part_of or model.body_jntnum[child] != 1:
            raise ValueError(f"Object joint does not connect two recorded parts: {name}")
        pose = poses[part_of[child]]
        # The joint's own motion: what remains of the child's pose after the parent's and its fixed mount.
        motion = np.linalg.solve(poses[part_of[parent]] @ affine(model.body_pos[child], model.body_quat[child]), pose)
        hinge = kind == mujoco.mjtJoint.mjJNT_HINGE
        value = (Rotation.from_matrix(motion[:, :3, :3]).as_rotvec() if hinge else motion[:, :3, 3]) @ joint.axis
        excess = value - np.clip(value, *joint.range)
        undo = np.tile(np.eye(4), (len(pose), 1, 1))
        if hinge:
            undo[:, :3, :3] = Rotation.from_rotvec(-excess[:, None] * joint.axis).as_matrix()
            undo[:, :3, 3] = joint.pos - undo[:, :3, :3] @ joint.pos
        else:
            undo[:, :3, 3] = -excess[:, None] * joint.axis
        in_world = pose @ undo @ np.linalg.inv(pose)
        for body, part in part_of.items():  # the child and every part mounted on it
            root = body
            while root not in (child, 0):
                root = int(model.body_parentid[root])
            if root == child:
                poses[part] = in_world @ poses[part]
        excesses[name] = excess
    return excesses


def display_scene(recording):
    """The evaluation videos' display model of the run's task, without textures or reference layers."""
    from ..evaluation.visualization.video_scene import VideoScene

    disabled = {"enabled": False}
    return VideoScene(recording, {"appearance": {"texture": "off"},
                                  "references": {k: disabled for k in ("object", "human_hand", "robot_hand")}})


def robot_geoms(model, task):
    """The robot's visual geoms (meshes) and the bodies they are fixed to, in model order."""
    import mujoco

    names = set(task["semantics"]["body_names"])
    geoms = []
    for g in range(model.ngeom):
        if model.body(model.geom_bodyid[g]).name not in names or model.geom_group[g] == 5:
            continue
        if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            raise ValueError(f"Unexpected robot visual primitive {model.geom(g).name}")
        geoms.append(g)
    bodies = sorted({int(model.geom_bodyid[g]) for g in geoms})
    return geoms, bodies


def robot_identity(model, geoms, bodies):
    """A hash of everything the robot asset holds, to check that two tasks share one asset."""
    digest = hashlib.sha256()
    for b in bodies:
        digest.update(model.body(b).name.encode())
    for g in geoms:
        digest.update(model.geom(g).name.encode())
        mesh = mesh_arrays(model, int(model.geom_dataid[g]))
        for array in (model.geom_pos[g], model.geom_quat[g], model.geom_rgba[g], *mesh.values()):
            digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def export_robot(run, task_path, out):
    """Write the robot asset of a run's robot into out (robot.json, robot.bin.gz); returns its identity."""
    recording = Recording(run, task_path)
    model = display_scene(recording).model
    geoms, bodies = robot_geoms(model, recording.task)
    identity = robot_identity(model, geoms, bodies)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    blob, meshes, mesh_index, actors = Blob(), [], {}, []
    for g in geoms:
        mid = int(model.geom_dataid[g])
        if mid not in mesh_index:
            arrays = mesh_arrays(model, mid)
            mesh_index[mid] = len(meshes)
            meshes.append(pack_mesh(blob, arrays["vertices"], arrays["faces"].astype(np.int64), None, None,
                                    STYLE["sharp_angle_deg"]))
        local = affine(model.geom_pos[g], model.geom_quat[g])[:3]
        actors.append(dict(name=model.geom(g).name or f"geom_{g}", mesh=mesh_index[mid],
                           material=robot_material(model, g), body=bodies.index(int(model.geom_bodyid[g])),
                           matrix=local.ravel().tolist()))
    raw, packed = blob.write(out / "robot.bin.gz")
    meta = dict(format=ROBOT_FORMAT, robot=recording.task["robot_name"], identity=identity,
                bodies=[model.body(b).name for b in bodies], meshes=meshes, actors=actors)
    (out / "robot.json").write_text(json.dumps(meta, separators=(",", ":")) + "\n")
    return identity, (f"robot {meta['robot']}: {len(bodies)} bodies, {len(actors)} meshes, "
                      f"{sum(m['triangles'] for m in meshes)} triangles; {raw / 1e6:.2f} MB raw, {packed / 1e6:.2f} MB gzip")


def quantize_track(blob, transforms):
    """(F, 4, 4) rigid transforms as int16 positions within their bounds and int16 wxyz quaternions."""
    position = transforms[:, :3, 3]
    low, high = position.min(0), position.max(0)
    center, half = (low + high) / 2, np.maximum((high - low) / 2, 1e-9)
    q_position = np.round((position - center) / half * 32767).astype(np.int16)
    quaternion = Rotation.from_matrix(transforms[:, :3, :3]).as_quat(scalar_first=True)
    quaternion *= np.where(quaternion[:, :1] < 0, -1, 1)  # one sign, so neighbouring frames stay close
    q_quaternion = np.round(quaternion * 32767).astype(np.int16)
    decoded = np.tile(np.eye(4), (len(transforms), 1, 1))
    decoded[:, :3, 3] = q_position / 32767 * half + center
    decoded[:, :3, :3] = Rotation.from_quat(q_quaternion.astype(float), scalar_first=True).as_matrix()
    entry = dict(position=blob.add(q_position, np.int16), center=center.tolist(), half=half.tolist(),
                 quaternion=blob.add(q_quaternion, np.int16))
    return entry, decoded


def vertex_error(vertices, exact, decoded):
    """Largest distance between a mesh's vertices placed by the exact and by the decoded transforms."""
    points = np.c_[vertices, np.ones(len(vertices))]
    return float(np.linalg.norm(np.einsum("fij,vj->fvi", exact[:, :3] - decoded[:, :3], points), axis=2).max())


def export_track(run, seed, task_path, task_scene, out, robot_identity_expected=None):
    """Write the shown seed of a rollout as track.json and track.bin.gz in out; returns track.json's content."""
    recording = Recording(run, task_path)
    scene = display_scene(recording)
    model = scene.model
    source = json.loads((Path(task_scene) / "scene.json").read_text())
    if source["demo_id"] != recording.task["demo_id"]:  # The scene has no robot: tasks of one demo share it.
        raise ValueError(f"The task scene is not of the run's demo: {task_scene}")
    geoms, bodies = robot_geoms(model, recording.task)
    identity = robot_identity(model, geoms, bodies)
    if robot_identity_expected is not None and identity != robot_identity_expected:
        raise ValueError("The run's robot differs from the exported robot asset")
    arrays, result, _ = recording.load_seed(seed)
    count = len(arrays["tick"])
    if not count:
        raise ValueError(f"Seed {seed} has no recorded frame")
    # Recorded frames are on the task's frame grid: frame i of the track is frame i of the task scene.
    if recording.frame_hz != source["fps"] or count > source["length"] or not np.allclose(
            arrays["time_s"], recording.reference["time_s"][:count], rtol=0, atol=1e-9):
        raise ValueError(f"Seed {seed} is not on the task's frame grid")

    robot = np.empty((count, len(bodies), 4, 4))
    for i in range(count):
        scene.update(arrays, i)
        robot[i] = affine(scene.data.xpos[bodies], scene.data.xquat[bodies])

    # Each manipulated part's visual mesh keeps its place on the part and moves with the measured part pose.
    measured = {part: affine(arrays[f"object_{part}_pose"][:, :3], arrays[f"object_{part}_pose"][:, 3:])
                for part in recording.parts}
    excesses = shown_within_limits(model, recording.task, measured)
    with np.load(Path(task_scene) / "scene.npz", allow_pickle=False) as data:
        shown = data["transforms"]
        meshes = {key: data[key] for key in data.files if key.startswith("vertices_")}
    objects = []
    for j, actor in enumerate(source["actors"]):
        if not actor["moving"]:
            continue
        column = recording.part_columns[actor["part"]]
        reference = affine(recording.reference["part_pos_m"][:, column], recording.reference["part_quat_wxyz"][:, column])
        demo = np.concatenate((shown[:, j], np.broadcast_to([0, 0, 0, 1.], (len(shown), 1, 4))), axis=1)
        on_body = np.linalg.solve(reference[0], demo[0])
        if not np.allclose(reference @ on_body, demo, rtol=0, atol=1e-5):
            raise ValueError(f"The task scene does not follow the task reference: {actor['name']}")
        objects.append((j, measured[actor["part"]] @ on_body, meshes[f"vertices_{actor['mesh']}"]))

    blob, error = Blob(), 0.0
    body_tracks = []
    local = {int(b): [] for b in bodies}
    for g in geoms:
        local[int(model.geom_bodyid[g])].append(
            affine(model.geom_pos[g], model.geom_quat[g]) @ np.c_[mesh_arrays(model, int(model.geom_dataid[g]))["vertices"],
                                                                   np.ones(model.mesh_vertnum[model.geom_dataid[g]])].T)
    for k, b in enumerate(bodies):
        entry, decoded = quantize_track(blob, robot[:, k])
        vertices = np.concatenate(local[int(b)], axis=1)[:3].T
        error = max(error, vertex_error(vertices, robot[:, k], decoded))
        body_tracks.append(entry)
    object_tracks = []
    for j, transforms, vertices in objects:
        entry, decoded = quantize_track(blob, transforms)
        error = max(error, vertex_error(vertices, transforms, decoded))
        object_tracks.append(dict(entry, actor=j))
    if error * 1000 > MAX_ERROR_MM:
        raise ValueError(f"Quantized track error {error * 1000:.3f} mm exceeds {MAX_ERROR_MM} mm")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    raw, packed = blob.write(out / "track.bin.gz")
    meta = dict(
        format=TRACK_FORMAT, robot=recording.task["robot_name"], robot_identity=identity,
        fps=recording.frame_hz, frames=count, task_frames=source["length"], seed=seed,
        end=dict(time_s=float(arrays["time_s"][-1]), reason=result and result.get("reason"),
                 complete=bool(result and result.get("complete"))),
        bodies=body_tracks, objects=object_tracks, max_error_mm=round(error * 1000, 4),
        # Display only: how far each limited object joint was past its limit, and is shown at it.
        shown_at_joint_limit={name: dict(frames=int((np.abs(excess) > 1e-3).sum()), max_excess=float(np.abs(excess).max()))
                              for name, excess in excesses.items()},
        source=dict(run_sha256=sha256(recording.path / "run.json"),
                    physical_sha256=sha256(recording.path / f"seed-{seed}/physical.npz"),
                    task_id=recording.run["task_id"], task_scene_sha256=sha256(Path(task_scene) / "scene.json")),
        data=dict(raw_bytes=raw, gzip_bytes=packed))
    (out / "track.json").write_text(json.dumps(meta, separators=(",", ":")) + "\n")
    return meta
