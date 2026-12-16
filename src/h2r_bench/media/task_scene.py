"""A task's display scene: the human demonstration with its objects, tables and camera.

Reads sealed packages only: object parts follow the reference poses and hands are the packaged MANO surfaces.
The camera is fixed for the whole clip and looks from the evaluation videos' direction with their lens; by
default it stands as close as the action allows (framing "evaluation" keeps the evaluation videos' own camera).

A scene is a directory with scene.json (camera, tables, objects and their materials, poster frame), scene.npz
(meshes, per-frame poses, hand vertices) and appearance/ (texture images). It is the input of the 3D export
(web3d.py), of rollout scenes (rollout_scene.py) and of the camera of rollout videos.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml
from PIL import Image
from scipy.ndimage import uniform_filter1d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from h2r_io.files import sha256
from ..evaluation.visualization.video_config import resolve_video_config
from ..evaluation.visualization.video_scene import VideoScene, fit_camera
from .materials import mesh_arrays, object_material

CONTACT_M = .03   # a hand this close to an object is at work on it and belongs in the frame
FRAME_FILL = .95  # share of the frame the action may reach at its widest


def scene_name(case):
    """The scene directory of a suite case, as the project page names its tasks: <dataset>--<sequence>."""
    return f"{case.dataset}--{case.profile}"


def close_wrist(vertices, faces):
    """MANO leaves the wrist open. Add its centroid and a fan so the hand renders as a solid."""
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    undirected, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    rim = {tuple(e) for e in undirected[counts == 1]}
    if not rim:
        return vertices, faces
    # Walk the boundary in the direction of the existing triangles, then wind the fan against it.
    following = {a: b for a, b in edges if (min(a, b), max(a, b)) in rim}
    loop = [next(iter(following))]
    while following[loop[-1]] != loop[0]:
        loop.append(following[loop[-1]])
    if len(loop) != len(rim):
        raise ValueError("The hand surface has more than one open boundary")
    loop = np.asarray(loop)
    centre = vertices[:, loop].mean(axis=1, keepdims=True)
    fan = np.column_stack((np.roll(loop, -1), loop, np.full(len(loop), vertices.shape[1])))
    return np.concatenate((vertices, centre), axis=1), np.concatenate((faces, fan))


def appearance(demo, part, visual, output):
    """The sealed sidecar of one visual mesh, with its image converted to PNG."""
    manifest = (demo.path / visual).with_suffix(".appearance.json")
    if not manifest.is_file():
        return {"status": "unavailable"}
    info = json.loads(manifest.read_text())
    if info["mesh_sha256"] != sha256(demo.path / visual):
        raise ValueError(f"Appearance does not match visual mesh: {part}")
    if info["status"] == "textured":
        source = manifest.parent / info["image"]
        target = output / "appearance" / f"{sha256(source)}.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(source) as pixels:
            pixels.convert("RGB").save(target)
        info["image"] = str(target.relative_to(output))
    return info


def evaluation_camera(task, model, geoms, parts):
    """The evaluation video's fixed camera and frame size for this task, from its own framing code."""
    import mujoco

    demo, video = task.demo, resolve_video_config()
    view = SimpleNamespace(model=model, data=mujoco.MjData(model), object_geoms=dict(zip(geoms, parts)),
                           recording=SimpleNamespace(reference=demo.arrays, task={"hand_sides": demo.hand_sides},
                                                     part_columns={part: demo.part_order.index(part) for part in parts}))
    camera = fit_camera(VideoScene.reference_points(view), video["camera"], video["width"], video["height"],
                        float(model.vis.global_.fovy), float(model.vis.map.znear * model.stat.extent))
    return camera, [video["width"], video["height"]]


def close_camera(evaluation, size, objects, hands):
    """The closest fixed camera from the evaluation camera's direction, with its lens.

    objects is (T, N, 3) surface points of the manipulated parts; hands are (T, V, 3) vertices. The
    frame holds the parts for the whole clip and each hand whenever it touches them.
    """
    azimuth, elevation = np.radians([evaluation["azimuth"], evaluation["elevation"]])
    ca, sa, ce, se = np.cos(azimuth), np.sin(azimuth), np.cos(elevation), np.sin(elevation)
    basis = np.array([[sa, -ca, 0], [-se * ca, -se * sa, ce], [ce * ca, ce * sa, se]])  # right, up, depth
    vertical = np.tan(np.radians(evaluation["fovy"]) / 2) * FRAME_FILL
    half = np.array([vertical * size[0] / size[1], vertical])
    points = [objects.reshape(-1, 3)]
    for vertices in hands:
        touching = [cKDTree(surface).query(hand, distance_upper_bound=CONTACT_M)[0].min() < CONTACT_M
                    for surface, hand in zip(objects, vertices)]
        points.append(vertices[np.array(touching)].reshape(-1, 3))
    projected = np.concatenate(points) @ basis.T
    xy, depth = projected[:, :2], projected[:, 2:]
    low, high = (xy - half * depth).max(axis=0), (xy + half * depth).min(axis=0)
    eye = ((high - low) / (2 * half)).min()  # depth of the nearest viewpoint whose frame holds every point
    centre = np.r_[(low + high) / 2, (depth.min() + depth.max()) / 2]
    return {"lookat": (centre @ basis).tolist(), "distance": float(centre[2] - eye),
            **{key: evaluation[key] for key in ("elevation", "azimuth", "fovy")}}


def poster_frame(demo, transforms):
    """The hands at work on a clearly displaced object, away from the first and last moments."""
    centres = transforms[:, :, :, 3]
    near = np.zeros(len(centres), dtype=bool)
    for hand in demo.hands.values():
        near |= np.linalg.norm(hand.joints_m[:, None] - centres[:, :, None], axis=3).min(axis=(1, 2)) < .12
    position, rotation = demo.arrays["part_pos_m"], demo.arrays["part_quat_wxyz"]
    turned = np.stack([(Rotation.from_quat(q[0], scalar_first=True).inv()
                        * Rotation.from_quat(q, scalar_first=True)).magnitude() for q in rotation.transpose(1, 0, 2)])
    # Count a radian as a 5 cm arc, so rotations and translations both contribute.
    excursion = (np.linalg.norm(position - position[0], axis=2) + .05 * turned.T).max(axis=1)
    window = max(1, round(demo.reference_hz * .4))
    score = uniform_filter1d(near.astype(float), window) + excursion / max(excursion.max(), 1e-8)
    margin = min(len(score) // 5, window)
    return int(margin + np.argmax(score[margin:len(score) - margin or None]))


def export_task_scene(case, suite, output, framing="close", frame_size=None):
    """Write one case's scene to output; returns its scene.json content."""
    import mujoco

    task = case.load()
    demo = task.demo
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    model = mujoco.MjSpec.from_file(str(task.scene_xml)).compile()
    config = yaml.safe_load((demo.path / "resolved_config.yaml").read_text())
    # Manipulated parts follow the reference; static scene objects (a container to scoop from, a plate
    # to put things on) belong to the environment and keep the pose the scene gives them.
    visuals = {body: (part, demo.scene["resources"][part]["visual"], True)
               for obj in demo.objects.values() for part, body in obj.parts.items()}
    visuals.update({item["body"]: (name, item["resources"]["visual"], False)
                    for name, item in demo.environment.items() if item["shape"] == "mesh"})
    geoms, meshes, actors, resources = [], {}, [], {}
    for g in range(model.ngeom):
        owner = visuals.get(model.body(model.geom_bodyid[g]).name)
        if owner is None or model.geom_contype[g] or model.geom_conaffinity[g]:
            continue
        name, visual, moving = owner
        if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            raise ValueError(f"Unexpected visual primitive {model.geom(g).name}")
        mesh = int(model.geom_dataid[g])
        if mesh not in meshes:
            meshes[mesh] = mesh_arrays(model, mesh)
        if name not in resources:
            resources[name] = appearance(demo, name, visual, output)
        material = object_material(name, resources[name], demo.dataset, config)
        if "image" in material and "uv" not in meshes[mesh]:
            raise ValueError(f"Textured visual mesh lost its UVs: {name}")
        actors.append({"name": model.geom(g).name or f"geom_{g}", "part": name, "moving": moving,
                       "mesh": mesh, "material": material})
        geoms.append(g)
    missing = {name for name, _, _ in visuals.values()} - {actor["part"] for actor in actors}
    if missing:
        raise ValueError(f"Scene objects without visual geometry: {sorted(missing)}")

    count = len(demo.time_s)
    rest = mujoco.MjData(model)
    mujoco.mj_kinematics(model, rest)
    transforms = np.empty((count, len(geoms), 3, 4), dtype=np.float32)
    for j, (g, actor) in enumerate(zip(geoms, actors)):
        if not actor["moving"]:
            transforms[:, j, :, :3] = rest.geom_xmat[g].reshape(3, 3)
            transforms[:, j, :, 3] = rest.geom_xpos[g]
            continue
        position, quaternion = demo.part_pose(actor["part"])
        rotation = Rotation.from_quat(quaternion, scalar_first=True).as_matrix()
        local = Rotation.from_quat(model.geom_quat[g], scalar_first=True).as_matrix()
        transforms[:, j, :, :3] = rotation @ local
        transforms[:, j, :, 3] = position + rotation @ model.geom_pos[g]
    hands = {side: close_wrist(hand.vertices_m.astype(np.float32), hand.faces.astype(np.int32))
             for side, hand in demo.hands.items()}
    # Both framings follow the manipulated parts; static scene objects are seen when they are nearby.
    moving = [(j, g, actor) for j, (g, actor) in enumerate(zip(geoms, actors)) if actor["moving"]]
    studio, size = evaluation_camera(task, model, [g for _, g, _ in moving], [actor["part"] for _, _, actor in moving])
    size = list(frame_size or size)  # another frame keeps the evaluation lens and refits the close camera to it
    surface = []
    for j, _, actor in moving:
        vertices = meshes[actor["mesh"]]["vertices"]
        vertices = vertices[::max(1, len(vertices) // 800)]
        surface.append(np.einsum("fij,kj->fki", transforms[:, j, :, :3], vertices) + transforms[:, j, None, :, 3])
    surface, hand_vertices = np.concatenate(surface, axis=1), [vertices for vertices, _ in hands.values()]
    camera = studio if framing == "evaluation" else close_camera(studio, size, surface, hand_vertices)
    poster = {"frame": poster_frame(demo, transforms[:, [actor["moving"] for actor in actors]]),
              "source": "automatic: hands at work on a displaced object", "view": None}

    np.savez(output / "scene.npz", transforms=transforms,
             **{f"{key}_{m}": array for m, values in meshes.items() for key, array in values.items()},
             **{f"hand_{side}_{key}": array for side, pair in hands.items()
                for key, array in zip(("vertices", "faces"), pair)})
    # The visible environment of the evaluation videos: every box and cylinder, at its physical size and pose.
    # A cylinder's size is its bounding box (2r, 2r, length), so every reader of `size` keeps working.
    tables = [dict(name=name, pos=body["pos_m"], rotation=body["quat_wxyz"], shape=body["shape"],
                   size=body["size_m"] if body["shape"] == "box"
                   else [2 * body["radius_m"], 2 * body["radius_m"], body["length_m"]])
              for name, body in demo.environment.items() if body["shape"] in ("box", "cylinder")]
    meta = {"case": case.case_id, "dataset": demo.dataset, "sequence": demo.profile, "robot": None,
            "suite": suite.name, "suite_id": suite.suite_id, "task_id": task.task_id, "demo_id": demo.demo_id,
            "fps": demo.reference_hz, "length": count, "poster": poster,
            # studio: the evaluation camera, which spans the whole motion; the lights are set around it.
            "camera": camera, "studio": studio, "size": size, "framing": framing,
            "tables": tables, "actors": actors, "hands": list(hands)}
    (output / "scene.json").write_text(json.dumps(meta, indent=2))
    return meta
