"""Display-only scene, fixed camera and reference layers for a physical recording."""

from itertools import product
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ...robots.model import joint_addresses
from .video_config import resolve_video_config


def fit_camera(points, camera, width, height, fovy, near):
    """Fit the MuJoCo perspective camera to the points with 10% margins."""
    azimuth, elevation = np.radians([camera["azimuth"], camera["elevation"]])
    ca, sa, ce, se = np.cos(azimuth), np.sin(azimuth), np.cos(elevation), np.sin(elevation)
    basis = np.array([[sa, -ca, 0], [-se * ca, -se * sa, ce], [ce * ca, ce * sa, se]])
    projected = np.asarray(points) @ basis.T
    vertical = math.tan(math.radians(fovy) / 2) * .8
    horizontal = vertical * width / height
    lookat = camera["lookat"]
    if lookat is None:
        x, y, z = projected.T
        left, right = np.max(x - horizontal * z), np.min(x + horizontal * z)
        lower, upper = np.max(y - vertical * z), np.min(y + vertical * z)
        eye = min((right - left) / (2 * horizontal), (upper - lower) / (2 * vertical), z.min() - near)
        center = np.array([(left + right) / 2, (lower + upper) / 2, (z.min() + z.max()) / 2])
        lookat, distance = (center @ basis).tolist(), center[2] - eye
    else:
        x, y, z = (projected - np.asarray(lookat) @ basis.T).T
        distance = max(np.max(np.abs(x) / horizontal - z), np.max(np.abs(y) / vertical - z), near - z.min())
    return {**camera, "lookat": lookat,
            "distance": float(distance) if camera["distance"] is None else camera["distance"], "fovy": fovy}


class VideoScene:
    """Independent display model; object parts use measured poses, even across backends."""

    def __init__(self, recording, config, output=None):
        import mujoco
        from .appearance import bind_textures, style_scene, style_robot

        config = resolve_video_config(config)
        self.recording, self.config = recording, config
        appearance = config["appearance"]
        self.appearance = {"texture": appearance["texture"], "resources": {}}
        spec = mujoco.MjSpec.from_file(str(recording.task_path / recording.task["scene"]))
        # Display-only lighting and materials, applied to this disposable copy of the task model.
        spec.visual.map.shadowclip = 4.0
        table = spec.geom("table")
        if table is not None:
            material = spec.add_material(name="h2r_video_table")
            material.rgba = [.75, .77, .8, 1]
            material.specular, material.shininess, material.reflectance = .1, .15, 0
            table.material = material.name
        for direction, diffuse, shadow in (([-.4, -.6, -1], .65, True), ([.5, .3, -1], .25, False)):
            light = spec.worldbody.add_light()
            light.dir = direction
            light.diffuse = [diffuse] * 3
            light.specular = [0, 0, 0]
            light.castshadow = shadow
            light.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
        style_scene(spec, appearance)
        if appearance["name"] == "presentation" or appearance["texture"] == "original":
            self.appearance["resources"] = bind_textures(
                spec, recording, appearance["asset_root"], Path(output) if output is not None else None,
                textures=appearance["texture"] == "original")
        for name, specular, shininess in (("shell", .25, .25), ("connector", .6, .6)):
            spec.add_material(name=f"h2r_robot_{name}", specular=specular, shininess=shininess)
        from .overlays import ReferenceOverlays

        self.overlays = ReferenceOverlays(recording, config["references"])
        model = spec.compile()
        if config["references"]["human_hand"]["enabled"]:
            # Extra display surfaces must not alter the original camera, clipping or light scale.
            spec.stat.extent, spec.stat.center = model.stat.extent, model.stat.center
            self.overlays.add_human_meshes(spec)
            model = spec.compile()
        self.model = model
        self.appearance["robot"] = style_robot(model, recording.task, appearance["name"])
        model.vis.global_.offwidth = config["width"]
        model.vis.global_.offheight = config["height"]
        self.data = mujoco.MjData(model)
        self.q_indices = joint_addresses(model, recording.task["semantics"])[0]  # robot_q is the q layout
        parts = {model.body(body).id: part for part, body in recording.task["object"]["parts"].items()}
        self.object_geoms = {}
        # Boxes and cylinders are shown at their physical size, as in the task's own video; the floor plane is
        # not, as seen from above it would fill the frame.
        visible_environment = {g for e in recording.task["environment"].values()
                               if e["shape"] in ("box", "cylinder") for g in e["collision_geoms"]}
        for geom in range(model.ngeom):
            if model.geom(geom).name in {"table", *visible_environment}:
                model.geom_rgba[geom] = [.75, .77, .8, 1]
            elif model.geom_contype[geom] or model.geom_conaffinity[geom]:
                model.geom_group[geom] = 5
            elif model.geom_bodyid[geom] in parts:
                self.object_geoms[geom] = parts[model.geom_bodyid[geom]]
        self.option = mujoco.MjvOption()
        self.option.geomgroup[:] = 1
        self.option.geomgroup[5] = 0
        self.option.sitegroup[:] = 0
        self.camera_config = fit_camera(self.reference_points(), config["camera"],
            config["width"], config["height"], float(model.vis.global_.fovy),
            float(model.vis.map.znear * model.stat.extent))
        self.overlays.bind(self)
        self.camera = mujoco.MjvCamera()
        for key in ("lookat", "distance", "elevation", "azimuth"):
            setattr(self.camera, key, self.camera_config[key])

    def reference_points(self):
        model, recording = self.model, self.recording
        corners = np.array(list(product((-1, 1), repeat=3)))
        by_frame = []
        for geom, part in self.object_geoms.items():
            column = recording.part_columns[part]
            local = model.geom_aabb[geom, :3] + corners * model.geom_aabb[geom, 3:]
            local = local @ Rotation.from_quat(model.geom_quat[geom], scalar_first=True).as_matrix().T
            local += model.geom_pos[geom]
            rotations = Rotation.from_quat(recording.reference["part_quat_wxyz"][:, column], scalar_first=True)
            world = local @ rotations.as_matrix().transpose(0, 2, 1)
            by_frame.append(world + recording.reference["part_pos_m"][:, column, None, :])
        if not by_frame:
            raise ValueError("Video framing requires object visual geometry")
        objects = np.concatenate(by_frame, axis=1)
        points = [objects.reshape(-1, 3)]
        lo, hi = objects.min(axis=1), objects.max(axis=1)
        # Common human geometry substitutes for method-private IK in the framing only.
        for side in recording.task["hand_sides"]:
            hand = recording.reference[f"{side}_vertices_m"]
            gap = np.maximum(np.maximum(lo - hand.max(axis=1), hand.min(axis=1) - hi), 0)
            points.append(hand[np.linalg.norm(gap, axis=1) <= .15].reshape(-1, 3))
        foreground = np.concatenate(points)
        # Include the table's footprint under the foreground.
        import mujoco
        table = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "table")
        if table >= 0:
            mujoco.mj_kinematics(model, self.data)
            local = model.geom_aabb[table, :3] + corners * model.geom_aabb[table, 3:]
            world = local @ self.data.geom_xmat[table].reshape(3, 3).T + self.data.geom_xpos[table]
            lo, hi = world.min(axis=0), world.max(axis=0)
            lo[:2] = np.maximum(lo[:2], foreground.min(axis=0)[:2])
            hi[:2] = np.minimum(hi[:2], foreground.max(axis=0)[:2])
            if np.all(lo[:2] < hi[:2]):
                foreground = np.concatenate((foreground, (lo + hi) / 2 + corners * (hi - lo) / 2))
        return foreground

    def geom_pose(self, geom, pose):
        position, quaternion = np.asarray(pose[:3]), pose[3:7]
        rotation = Rotation.from_quat(quaternion, scalar_first=True).as_matrix()
        local_rotation = Rotation.from_quat(self.model.geom_quat[geom], scalar_first=True).as_matrix()
        return position + rotation @ self.model.geom_pos[geom], rotation @ local_rotation

    def update(self, arrays, index):
        import mujoco

        self.data.qpos[self.q_indices] = arrays["robot_q"][index]
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        for geom, part in self.object_geoms.items():
            position, rotation = self.geom_pose(geom, arrays[f"object_{part}_pose"][index])
            self.data.geom_xpos[geom], self.data.geom_xmat[geom] = position, rotation.ravel()

    def render(self, renderer, arrays, index):
        self.update(arrays, index)
        self.overlays.update(renderer, arrays["time_s"][index])
        renderer.update_scene(self.data, camera=self.camera, scene_option=self.option)
        self.overlays.append(renderer.scene)
        return renderer.render()
