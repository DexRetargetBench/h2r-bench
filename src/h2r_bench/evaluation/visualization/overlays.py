"""Three optional display layers, all sampled at the physical recording's time."""

from copy import deepcopy

import numpy as np
from scipy.spatial.transform import Rotation

from h2r_io.files import sha256
from ...robots.model import joint_addresses
from .robot_reference import RobotReference


def vertex_normals(vertices, faces):
    triangles = vertices[faces]
    area_normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals = np.zeros_like(vertices)
    for corner in range(3):
        np.add.at(normals, faces[:, corner], area_normals)
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    return normals / np.maximum(lengths, 1e-15)


def ghost_style(geom, rgba):
    import mujoco

    geom.rgba = rgba
    geom.matid, geom.texcoord = -1, False
    geom.specular, geom.shininess, geom.reflectance, geom.emission = .05, .1, 0, 0
    geom.category = mujoco.mjtCatBit.mjCAT_DECOR
    geom.transparent = rgba[3] < 1


class ReferenceOverlays:
    def __init__(self, recording, config):
        self.recording, self.config = recording, config
        self.provenance = deepcopy(config)
        for name in ("object", "human_hand"):
            self.provenance[name]["source"] = "demo/reference.npz"
        self.hands = {}
        robot = config["robot_hand"]
        self.robot = RobotReference(robot["path"], recording.task, robot["sides"]) if robot["enabled"] else None
        if self.robot is not None:
            self.provenance["robot_hand"].update(self.robot.provenance)

    def add_human_meshes(self, spec):
        import mujoco

        cfg = self.config["human_hand"]
        if not cfg["enabled"]:
            return
        sides = self.recording.task["hand_sides"] if cfg["sides"] is None else cfg["sides"]
        self.provenance["human_hand"]["sides"] = list(sides)
        for side in sides:
            reference = self.recording.reference
            if f"{side}_vertices_m" not in reference or f"{side}_faces" not in reference:
                raise ValueError(f"Task has no {side} human hand surface")
            vertices, faces = reference[f"{side}_vertices_m"], reference[f"{side}_faces"]
            if (vertices.ndim != 3 or vertices.shape[2] != 3 or vertices.shape[1] < 4
                    or len(vertices) != len(reference["time_s"]) or not np.isfinite(vertices).all()
                    or faces.ndim != 2 or faces.shape[1] != 3 or not len(faces)
                    or not np.issubdtype(faces.dtype, np.integer)
                    or faces.min() < 0 or faces.max() >= vertices.shape[1]):
                raise ValueError(f"Invalid {side} human reference mesh")
            name = f"h2r_human_{side}"
            spec.add_mesh(name=name, uservert=vertices[0].ravel(), userface=faces.ravel(),
                          usernormal=vertex_normals(vertices[0], faces).ravel(), userfacenormal=faces.ravel())
            spec.worldbody.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name,
                                    rgba=cfg["rgba"], contype=0, conaffinity=0)
            self.hands[side] = {"name": name, "faces": faces}

    def bind(self, scene):
        import mujoco

        self.scene = scene
        model = scene.model
        self.human_geoms = set()
        for side, hand in self.hands.items():
            mesh, geom = model.mesh(hand["name"]), model.geom(hand["name"])
            vertex_start, face_start = int(mesh.vertadr[0]), int(mesh.faceadr[0])
            normal_start = int(model.mesh_normaladr[mesh.id])
            count, face_count = int(mesh.vertnum[0]), int(mesh.facenum[0])
            rotation = Rotation.from_quat(geom.quat, scalar_first=True).as_matrix()
            vertices = model.mesh_vert[vertex_start:vertex_start + count]
            original = self.recording.reference[f"{side}_vertices_m"][0]
            if (vertices.shape != original.shape or int(model.mesh_normalnum[mesh.id]) != count
                    or not np.array_equal(model.mesh_face[face_start:face_start + face_count], hand["faces"])
                    or not np.array_equal(model.mesh_facenormal[face_start:face_start + face_count], hand["faces"])
                    or not np.allclose(vertices @ rotation.T + geom.pos, original, atol=1e-6, rtol=0)):
                raise ValueError("MuJoCo changed human mesh topology or vertex mapping")
            hand.update(mesh=mesh.id, geom=geom.id, vertices=vertices, rotation=rotation,
                        position=geom.pos.copy(), normals=model.mesh_normal[normal_start:normal_start + count])
            self.human_geoms.add(geom.id)
        self.robot_geoms = set()
        if self.robot is not None:
            self.robot_data = mujoco.MjData(model)
            self.robot_indices = joint_addresses(model, self.recording.task["semantics"])[0]
            # Hand ownership comes from named components and the model's body tree.
            roots = {int(model.joint(name).bodyid[0]) for side in self.robot.sides
                     for name in self.robot.components[side]}
            robot_bodies = set(self.recording.task["semantics"]["body_names"])
            for geom in range(model.ngeom):
                body = int(model.geom_bodyid[geom])
                if (model.body(body).name not in robot_bodies
                        or model.geom_contype[geom] or model.geom_conaffinity[geom]):
                    continue
                while body and body not in roots:
                    body = int(model.body_parentid[body])
                if body in roots:
                    self.robot_geoms.add(geom)
            if not self.robot_geoms:
                raise ValueError("No visual geometry for the requested robot reference sides")

    def update(self, renderer, time_s):
        import mujoco

        self.parts = None
        if self.config["object"]["enabled"] or self.hands:
            self.parts, hands, _ = self.recording.sample_reference(time_s)
        if self.hands:
            # MuJoCo's Python Renderer exposes its upload context only through these attributes.
            if renderer._gl_context:
                renderer._gl_context.make_current()
            model = self.scene.model
            for side, hand in self.hands.items():
                vertices = (hands[side] - hand["position"]) @ hand["rotation"]
                hand["vertices"][:] = vertices
                hand["normals"][:] = vertex_normals(vertices, hand["faces"])
                lo, hi = vertices.min(axis=0), vertices.max(axis=0)
                model.geom_aabb[hand["geom"]] = np.r_[(lo + hi) / 2, (hi - lo) / 2]
                model.geom_rbound[hand["geom"]] = np.linalg.norm(vertices, axis=1).max()
                mujoco.mjr_uploadMesh(model, renderer._mjr_context, hand["mesh"])
        if self.robot is not None:
            self.robot_data.qpos[self.robot_indices] = self.robot.sample(time_s)
            mujoco.mj_kinematics(self.scene.model, self.robot_data)

    def append(self, scene):
        import mujoco

        # Snapshot the native geom count, so appended ghosts never become inputs.
        for i in range(scene.ngeom):
            original = scene.geoms[i]
            if original.objtype != mujoco.mjtObj.mjOBJ_GEOM:
                continue
            geom = original.objid
            if geom in self.human_geoms:
                ghost_style(original, self.config["human_hand"]["rgba"])
                continue
            if geom in self.scene.object_geoms and self.config["object"]["enabled"]:
                position, quaternion = self.parts[self.scene.object_geoms[geom]]
                pos, rotation = self.scene.geom_pose(geom, np.r_[position, quaternion])
                rgba = self.config["object"]["rgba"]
            elif geom in self.robot_geoms:
                pos = self.robot_data.geom_xpos[geom]
                rotation = self.robot_data.geom_xmat[geom].reshape(3, 3)
                rgba = self.config["robot_hand"]["rgba"]
            else:
                continue
            if scene.ngeom >= scene.maxgeom:
                raise ValueError("Video scene has insufficient reference geometry capacity")
            ghost = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(ghost, original.type, original.size, pos, rotation.ravel(),
                               np.asarray(rgba, dtype=np.float32))
            ghost.dataid = original.dataid  # Native draw ID, including MuJoCo 3.11's mesh/hull mapping.
            ghost.modelrbound = original.modelrbound
            ghost_style(ghost, rgba)
            scene.ngeom += 1

    def verify_sources(self):
        if self.robot is not None:
            for path, digest in self.robot.files.items():
                if sha256(path) != digest:
                    raise ValueError(f"Robot reference changed during rendering: {path}")
