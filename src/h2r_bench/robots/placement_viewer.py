"""Place a fixed robot relative to each task's scene in Viser (`view-placement`).

One case of a built suite is shown in task coordinates: the robot, the table, the objects along the reference and the
demonstrator's MANO hands. Each robot wrist follows the MANO wrist that the bench's hand correspondence assigns to it
(`conf/evaluation/hands/<hand>/correspondence.yaml`), by damped least squares on the hand's arm joints, so the
remaining position and orientation errors show where the arms cannot reach. This is kinematics only: no physics is
stepped and the fingers stay at zero.

The robot's base can be moved relative to the scene (x, y, z, yaw) with sliders or a handle. Saving writes the
equivalent scene placement into the sequence configuration of the suite version (`scene.placement` and
`scene.table.top_height_m`): the robot stays fixed in task coordinates and the scene moves the other way.
`prepare-suite` then rebuilds the moved tasks.
"""

from pathlib import Path
import threading
import time

import numpy as np
from omegaconf import OmegaConf

import h2r_io

from ..config import config_directory, suite_version_directory
from ..evaluation.correspondence import load_correspondence
from .viewer import geom_mesh

HUMAN_COLOR = (230, 190, 160)
BASE_RANGE = {"x": (-1.0, 1.0), "y": (-1.0, 1.0), "z": (-0.5, 0.5), "yaw": (-180.0, 180.0)}  # m, m, m, degrees


def settings() -> dict:
    return OmegaConf.to_container(OmegaConf.load(config_directory() / "view_placement.yaml"), resolve=True)


def yaw_rotation(yaw_deg: float) -> np.ndarray:
    """The 2x2 rotation by `yaw_deg`."""
    angle = np.radians(yaw_deg)
    return np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])


def placement_after(placement: dict, base: dict) -> dict:
    """The scene placement that shows the scene as it is now seen from the robot moved by `base`.

    `placement` holds a sequence's `yaw_deg`, `table_center_xy_m` and `top_height_m` (the table top in task
    coordinates); `base` the robot's move x, y, z (m) and yaw (degrees) about the vertical through the task origin.
    The robot stays where it is, so the scene undoes the move: it turns by -yaw and its table center and top move by
    the inverse. Angles are rounded to 0.01 degree and lengths to 0.1 mm, and the yaw is kept in (-180, 180].
    """
    inverse = yaw_rotation(-base["yaw"])
    center = inverse @ (np.asarray(placement["table_center_xy_m"], dtype=float) - [base["x"], base["y"]])
    yaw = round(-((180.0 - (placement["yaw_deg"] - base["yaw"])) % 360.0) + 180.0, 2)
    return {"yaw_deg": int(yaw) if yaw == int(yaw) else yaw,
            "table_center_xy_m": [round(float(value), 4) + 0.0 for value in center],
            "top_height_m": round(float(placement["top_height_m"] - base["z"]), 4)}


def write_placement(path: Path, values: dict) -> None:
    """Write `placement_after` values into a sequence configuration, keeping its leading comment lines."""
    import yaml

    text = path.read_text()
    lines = text.splitlines(keepends=True)
    header = "".join(line for line in lines[:next((i for i, line in enumerate(lines) if not line.startswith("#")),
                                                   len(lines))])
    data = yaml.safe_load(text)
    scene = data.setdefault("scene", {})
    scene.setdefault("table", {})["top_height_m"] = values["top_height_m"]
    scene.setdefault("placement", {}).update(yaw_deg=values["yaw_deg"], table_center_xy_m=values["table_center_xy_m"])
    path.write_text(header + yaml.safe_dump(data, sort_keys=False, allow_unicode=True))


def sequence_path(suite_version: str, dataset: str, profile: str) -> Path:
    """The sequence configuration a placement is saved to; refused for a released version or a segment profile."""
    root = suite_version_directory(suite_version)
    if (root / "release.json").is_file():
        raise ValueError(f"Suite version {suite_version} is released; its sequences cannot change")
    path = root / "preprocess" / dataset / "sequences" / f"{profile}.yaml"
    if not path.is_file():
        raise ValueError(f"No sequence configuration to save to: {path}")
    return path


class ArmIK:
    """Wrist-following inverse kinematics of one task model: each hand's wrist measurement frame onto its MANO
    wrist, through the hand's arm joints; the robot's base is moved by changing its root bodies' poses."""

    def __init__(self, model, semantics, correspondence, ik, start):
        import mujoco

        self.model, self.data = model, mujoco.MjData(model)
        self.ik, self.correspondence = ik, correspondence
        self.hands = semantics["hands"]
        self.arm = {side: [model.joint(name) for name in hand["arm"]["joints"]] for side, hand in self.hands.items()}
        self.qpos = {side: [int(j.qposadr[0]) for j in joints] for side, joints in self.arm.items()}
        self.dofs = {side: [int(j.dofadr[0]) for j in joints] for side, joints in self.arm.items()}
        self.limits = {side: np.array([model.jnt_range[j.id] for j in joints]) for side, joints in self.arm.items()}
        self.wrist = {side: (model.body(hand["wrist_body"]).id, np.asarray(hand["wrist_frame_in_body"], dtype=float))
                      for side, hand in self.hands.items()}
        robot = {model.body(name).id for name in semantics["body_names"]}
        # The robot hangs from the world by these bodies: moving them moves the whole robot.
        self.roots = [b for b in robot if model.body_parentid[b] == 0]
        self.root_pose = {b: (model.body_pos[b].copy(), model.body_quat[b].copy()) for b in self.roots}
        hand_bodies = set()
        for body, _ in self.wrist.values():
            hand_bodies |= {b for b in range(model.nbody) if self._below(b, body)}
        self.arm_geoms = {g for g in range(model.ngeom) if int(model.geom_bodyid[g]) in robot - hand_bodies
                          - set(self.roots) and (model.geom_contype[g] or model.geom_conaffinity[g])}
        self.robot_geoms = {g for g in range(model.ngeom) if int(model.geom_bodyid[g]) in robot}
        self.start = np.zeros(model.nq)
        self.start[:] = model.qpos0
        for name, value in start.items():
            self.start[model.joint(name).qposadr[0]] = value
        self.reset()

    def _below(self, body, root):
        while body:
            if body == root:
                return True
            body = int(self.model.body_parentid[body])
        return False

    def reset(self):
        self.data.qpos[:] = self.start
        self.warm = False

    def move_base(self, x, y, z, yaw_deg):
        """Move the robot's root bodies: a turn about the world vertical, then a translation."""
        from scipy.spatial.transform import Rotation

        spin = Rotation.from_euler("z", yaw_deg, degrees=True)
        for body, (position, quaternion) in self.root_pose.items():
            self.model.body_pos[body] = spin.apply(position) + [x, y, z]
            turned = spin * Rotation.from_quat(quaternion, scalar_first=True)
            self.model.body_quat[body] = turned.as_quat(scalar_first=True)

    def targets(self, arrays, k):
        """Per hand, the world position and rotation matrix its wrist measurement frame should take at frame k."""
        from scipy.spatial.transform import Rotation

        result = {}
        for side in self.hands:
            if f"{side}_mano_trans" not in arrays:
                continue
            mano = Rotation.from_quat(arrays[f"{side}_mano_quat"][k, 0], scalar_first=True).as_matrix()
            result[side] = (arrays[f"{side}_mano_trans"][k], mano @ self.correspondence.mano_axes[side].T)
        return result

    def wrist_frame(self, side):
        body, local = self.wrist[side]
        rotation = self.data.xmat[body].reshape(3, 3)
        return self.data.xpos[body] + rotation @ local[:3], rotation @ _matrix(local[3:])

    def descend(self, side, position, rotation, iterations):
        """Damped least squares from the current arm joints; returns the remaining error (m, degrees)."""
        import mujoco
        from scipy.spatial.transform import Rotation

        ik, weight = self.ik, self.ik["rotation_weight_m"]
        for _ in range(iterations + 1):
            mujoco.mj_kinematics(self.model, self.data)
            mujoco.mj_comPos(self.model, self.data)
            current, frame = self.wrist_frame(side)
            linear = position - current
            angular = Rotation.from_matrix(rotation @ frame.T).as_rotvec()
            if np.linalg.norm(linear) < 1e-5 and np.linalg.norm(angular) < 1e-4:
                break
            # Bounded steps keep the solution on the branch it starts from instead of jumping across the joint range.
            stride = np.r_[_clamp(linear, ik["max_step_m"]), _clamp(angular, ik["max_step_rad"])]
            jacp, jacr = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
            mujoco.mj_jac(self.model, self.data, jacp, jacr, current, self.wrist[side][0])
            J = np.vstack([jacp, weight * jacr])[:, self.dofs[side]]
            step = J.T @ np.linalg.solve(J @ J.T + ik["damping"] * np.eye(6), np.r_[stride[:3], weight * stride[3:]])
            q = self.qpos[side]
            self.data.qpos[q] = np.clip(self.data.qpos[q] + step, *self.limits[side].T)
        return float(np.linalg.norm(linear)), float(np.degrees(np.linalg.norm(angular)))

    def out_of_reach(self, error):
        return error[0] > self.ik["position_tolerance_m"] or error[1] > self.ik["rotation_tolerance_deg"]

    def solve(self, targets):
        """Move each hand's arm onto its target; returns the remaining errors {side: (m, degrees)}.

        Continues from the current arm joints: the start pose after `reset`, otherwise the previous solution. There
        are no other starts: a target the arm cannot reach from there is reported as out of reach. The IK ignores
        collisions.
        """
        iterations = self.ik["iterations"] if self.warm else self.ik["start_iterations"]
        errors = {side: self.descend(side, position, rotation, iterations)
                  for side, (position, rotation) in targets.items()}
        self.warm = True
        return errors

    def arm_contacts(self, links=False):
        """The deepest penetration (m) of an arm link into anything that is not the robot, after kinematics; with
        `links`, also the deepest penetration of each such link {body name: m}."""
        import mujoco

        mujoco.mj_fwdPosition(self.model, self.data)
        depth, per_link = 0.0, {}
        for contact in self.data.contact[:self.data.ncon]:
            pair = {int(contact.geom1), int(contact.geom2)}
            if pair & self.arm_geoms and not pair <= self.robot_geoms:
                depth = max(depth, -float(contact.dist))
                for geom in pair & self.arm_geoms:
                    name = self.model.body(int(self.model.geom_bodyid[geom])).name
                    per_link[name] = max(per_link.get(name, 0.0), -float(contact.dist))
        return (depth, per_link) if links else depth


def _clamp(vector, length):
    norm = np.linalg.norm(vector)
    return vector if norm <= length else vector * (length / norm)


def _matrix(quaternion):
    from scipy.spatial.transform import Rotation

    return Rotation.from_quat(np.asarray(quaternion, dtype=float), scalar_first=True).as_matrix()


def set_objects(model, data, demo, k):
    """Objects at frame k of the reference: free roots from their poses, articulations from their angles."""
    for i, part in enumerate(demo.part_order):
        try:
            joint = model.joint(f"object_{part}_free")
        except KeyError:
            continue
        address = int(joint.qposadr[0])
        data.qpos[address:address + 7] = np.r_[demo.arrays["part_pos_m"][k, i], demo.arrays["part_quat_wxyz"][k, i]]
    for key, values in demo.arrays.items():
        if key.startswith("joint_") and key.endswith("_rad"):
            try:
                data.qpos[model.joint(f"object_{key[6:-4]}").qposadr[0]] = values[k]
            except KeyError:
                pass


class Case:
    """One case: its task, demo, current scene placement and wrist-following IK."""

    def __init__(self, suite, case, options):
        import json
        import mujoco

        self.case = case
        self.task = h2r_io.load_task(case.task)
        self.demo = self.task.demo
        semantics = self.task.robot.semantics
        correspondence = load_correspondence(semantics["hand"])
        if correspondence is None:
            raise ValueError(f"Hand model {semantics['hand']!r} has no correspondence.yaml")
        scene = json.loads((self.demo.path / "scene.json").read_text())["recipe"]["scene"]
        placement = scene.get("placement")
        if placement is None:
            raise ValueError(f"{case.case_id}: its suite version places no scene relative to a fixed robot")
        self.placement = {**placement, "top_height_m": scene["table"]["top_height_m"]}
        self.model = mujoco.MjModel.from_xml_path(str(self.task.path / "scene.xml"))
        start = options["start_pose"].get(self.task.robot.name, {})
        self.ik = ArmIK(self.model, semantics, correspondence, options["ik"], start)
        self.frames = len(self.demo.arrays["time_s"])
        self.suite_version = suite.provenance.get("suite_version")

    def pose(self, k, base, follow):
        """Kinematics at frame k with the base moved; returns the IK errors (empty without following)."""
        import mujoco

        self.ik.move_base(base["x"], base["y"], base["z"], base["yaw"])
        set_objects(self.model, self.ik.data, self.demo, k)
        errors = self.ik.solve(self.ik.targets(self.demo.arrays, k)) if follow else {}
        if not follow:
            self.ik.data.qpos[[a for q in self.ik.qpos.values() for a in q]] = \
                self.ik.start[[a for q in self.ik.qpos.values() for a in q]]
        mujoco.mj_kinematics(self.model, self.ik.data)
        return errors

    def check(self, base):
        """Follow the whole clip from the start pose: per hand the worst errors, the frames out of reach and the
        first of them (None if all reach), and the frames where an arm link penetrates the scene."""
        ik = self.ik.ik
        self.ik.reset()
        worst = {side: [0.0, 0.0, 0, None] for side in self.ik.hands}
        collisions = 0
        for k in range(self.frames):
            for side, error in self.pose(k, base, True).items():
                worst[side][0] = max(worst[side][0], error[0])
                worst[side][1] = max(worst[side][1], error[1])
                if self.ik.out_of_reach(error):
                    worst[side][2] += 1
                    worst[side][3] = k if worst[side][3] is None else worst[side][3]
            collisions += self.ik.arm_contacts() > ik["contact_depth_m"]
        return worst, collisions


class PlacementViewer:
    def __init__(self, server, suite, cases, options):
        self.server, self.suite, self.options = server, suite, options
        self.lock = threading.RLock()
        self.case, self.nodes, self.last = None, [], None
        server.gui.configure_theme(control_width="large", show_share_button=False)
        server.scene.set_up_direction("+z")
        server.gui.add_markdown(f"# Placement · `{suite.name}`")
        self.case_choice = server.gui.add_dropdown("Case", [case.case_id for case in cases],
                                                   initial_value=cases[0].case_id)
        with server.gui.add_folder("Playback"):
            self.frame = server.gui.add_slider("Frame", 0, 1, 1, 0)
            self.playing = server.gui.add_checkbox("Play", True)
            self.speed = server.gui.add_slider("Speed", 0.1, 2.0, 0.1, 1.0)
        with server.gui.add_folder("Display"):
            self.follow = server.gui.add_checkbox("Arms follow the human wrists", True,
                                                  hint="IK of each wrist measurement frame onto its MANO wrist")
            self.show = {name: server.gui.add_checkbox(label, True) for name, label in
                         (("robot", "Robot"), ("human", "Human hands"), ("frames", "Wrist frames"))}
            self.reset_ik = server.gui.add_button("Reset IK", hint="Start the arms again from the start pose")
            self.errors = server.gui.add_markdown("")
        with server.gui.add_folder("Base placement"):
            server.gui.add_markdown("The robot's move relative to the built scene; drag the handle or the sliders.")
            self.base = {axis: server.gui.add_slider(f"{axis} ({'deg' if axis == 'yaw' else 'm'})", *bounds,
                                                     0.1 if axis == "yaw" else 0.001, 0.0)
                         for axis, bounds in BASE_RANGE.items()}
            self.zero = server.gui.add_button("Back to the built placement")
            self.result = server.gui.add_markdown("")
            self.save = server.gui.add_button("Save placement", hint="Write it into the sequence configuration")
            self.saved = server.gui.add_markdown("")
        with server.gui.add_folder("Reachability over the clip"):
            self.check = server.gui.add_button("Check the whole clip")
            self.report = server.gui.add_markdown("")
        self.handle = server.scene.add_transform_controls("/base_handle", scale=0.3, disable_sliders=True)
        self.dragging = False
        self.handle.on_update(lambda _: self.dragged())
        self.case_choice.on_update(lambda _: self.load(self.case_choice.value))
        self.reset_ik.on_click(lambda _: self.restart())
        self.zero.on_click(lambda _: self.set_base({axis: 0.0 for axis in BASE_RANGE}))
        self.save.on_click(lambda _: self.store())
        self.check.on_click(lambda _: self.run_check())
        for slider in self.base.values():
            slider.on_update(lambda _: self.moved())
        self.cases = {case.case_id: case for case in cases}
        self.load(cases[0].case_id)

        @server.on_client_connect
        def camera(client):
            client.camera.position = (-1.6, -1.2, 1.9)
            client.camera.look_at = (0.0, 0.0, 0.85)
            client.camera.up_direction = (0.0, 0.0, 1.0)

    def load(self, case_id):
        with self.lock:
            for node in self.nodes:
                node.remove()
            self.case = Case(self.suite, self.cases[case_id], self.options)
            model, server, robot = self.case.model, self.server, set(self.case.task.robot.semantics["body_names"])
            self.frame.max = self.case.frames - 1
            self.frame.value = 0
            self.bodies, self.robot_nodes, self.nodes = {}, [], []
            for g in range(model.ngeom):
                name = model.geom(g).name
                if model.geom_group[g] == 3 and name not in ("table", "floor") and not name.startswith("support_"):
                    continue  # collision geometry; the table, floor and supports have no visual twin
                body = int(model.geom_bodyid[g])
                if body not in self.bodies:
                    self.bodies[body] = server.scene.add_frame(f"/case/bodies/{body}", show_axes=False)
                    self.nodes.append(self.bodies[body])
                    if model.body(body).name in robot:
                        self.robot_nodes.append(self.bodies[body])
                vertices, faces = geom_mesh(model, g)
                rgba = (0.80, 0.80, 0.78, 1.0) if name == "floor" else model.geom_rgba[g]
                self.nodes.append(server.scene.add_mesh_simple(
                    f"/case/bodies/{body}/geom-{g}", vertices=vertices, faces=faces,
                    color=tuple(int(255 * c) for c in rgba[:3]), opacity=float(rgba[3]),
                    position=model.geom_pos[g], wxyz=model.geom_quat[g]))
            arrays = self.case.demo.arrays
            self.hands = {side: server.scene.add_mesh_simple(
                f"/case/human/{side}", vertices=arrays[f"{side}_vertices_m"][0], faces=arrays[f"{side}_faces"],
                color=HUMAN_COLOR, opacity=0.5) for side in self.case.demo.hand_sides if f"{side}_vertices_m" in arrays}
            self.frames = {}
            for side in self.case.ik.hands:
                self.frames[side, "robot"] = server.scene.add_frame(f"/case/wrist/{side}/robot", axes_length=0.08,
                                                                    axes_radius=0.004)
                self.frames[side, "target"] = server.scene.add_frame(f"/case/wrist/{side}/target", axes_length=0.06,
                                                                     axes_radius=0.0015)
            self.nodes += [*self.hands.values(), *self.frames.values()]
            self.anchor = np.array([0.0, 0.0, self.case.placement["top_height_m"]])
            self.saved.content = ""
            self.report.content = ""
            self.set_base({axis: 0.0 for axis in BASE_RANGE})

    def base_values(self):
        return {axis: float(slider.value) for axis, slider in self.base.items()}

    def set_base(self, values):
        with self.lock:
            self.dragging = True
            for axis, value in values.items():
                self.base[axis].value = value
            self.dragging = False
            self.moved()

    def moved(self):
        """Sliders changed: move the handle and show what saving would write."""
        if self.dragging or self.case is None:
            return
        from scipy.spatial.transform import Rotation

        base = self.base_values()
        self.dragging = True
        self.handle.position = self.anchor + [base["x"], base["y"], base["z"]]
        self.handle.wxyz = Rotation.from_euler("z", base["yaw"], degrees=True).as_quat(scalar_first=True)
        self.dragging = False
        values = placement_after(self.case.placement, base)
        self.result.content = (f"Saving writes `yaw_deg: {values['yaw_deg']}`, "
                               f"`table_center_xy_m: {values['table_center_xy_m']}`, "
                               f"`top_height_m: {values['top_height_m']}`")
        self.last = None

    def dragged(self):
        """The handle moved: keep only its yaw about the vertical and update the sliders."""
        if self.dragging:
            return
        from scipy.spatial.transform import Rotation

        position = np.asarray(self.handle.position) - self.anchor
        x, y, z = (np.clip(position[i], *BASE_RANGE[axis]) for i, axis in enumerate("xyz"))
        heading = Rotation.from_quat(np.asarray(self.handle.wxyz), scalar_first=True).apply([1.0, 0.0, 0.0])
        yaw = float(np.degrees(np.arctan2(heading[1], heading[0])))
        self.set_base({"x": float(x), "y": float(y), "z": float(z), "yaw": yaw})

    def restart(self):
        with self.lock:
            self.case.ik.reset()
            self.last = None

    def store(self):
        with self.lock:
            case = self.case.case
            try:
                path = sequence_path(self.case.suite_version, case.dataset, case.profile)
                values = placement_after(self.case.placement, self.base_values())
                write_placement(path, values)
            except ValueError as error:
                self.saved.content = f"**Not saved:** {error}"
                return
            self.saved.content = (f"Saved to `{path}`. Rebuild with `h2r-bench prepare-suite "
                                  f"suite_version={self.case.suite_version}`, then reopen the new suite.")

    def run_check(self):
        with self.lock:
            self.report.content = "Checking ..."
            ik = self.options["ik"]
            worst, collisions = self.case.check(self.base_values())
            rows = [f"| {side} | {1000 * p:.1f} | {r:.1f} | {n} / {self.case.frames} | {'-' if first is None else first} |"
                    for side, (p, r, n, first) in worst.items()]
            failed = [side for side, (_, _, n, _) in worst.items() if n]
            self.report.content = (
                (f"**Error: out of reach from the start pose** ({', '.join(failed)})\n\n" if failed else "")
                + f"Frames out of reach: wrist error above {1000 * ik['position_tolerance_m']:.0f} mm or "
                f"{ik['rotation_tolerance_deg']:.0f} deg.\n\n| Hand | Max mm | Max deg | Out of reach | First |\n"
                "|---|---|---|---|---|\n" + "\n".join(rows) + f"\n\nFrames with an arm link in the scene: **{collisions}** / {self.case.frames}")
            self.case.ik.reset()
            self.last = None

    def render(self):
        with self.lock:
            state = (self.frame.value, self.follow.value, tuple(self.base_values().values()),
                     *(toggle.value for toggle in self.show.values()))
            if state == self.last:
                return
            self.last = state
            k = int(self.frame.value)
            errors = self.case.pose(k, self.base_values(), self.follow.value)
            data, arrays = self.case.ik.data, self.case.demo.arrays
            targets = self.case.ik.targets(arrays, k)
            with self.server.atomic():
                for body, node in self.bodies.items():
                    node.position, node.wxyz = data.xpos[body], data.xquat[body]
                for node in self.robot_nodes:
                    node.visible = self.show["robot"].value
                for side, node in self.hands.items():
                    node.vertices = arrays[f"{side}_vertices_m"][k]
                    node.visible = self.show["human"].value
                for side in self.case.ik.hands:
                    position, rotation = self.case.ik.wrist_frame(side)
                    self.frames[side, "robot"].position = position
                    self.frames[side, "robot"].wxyz = _quaternion(rotation)
                    if side in targets:
                        self.frames[side, "target"].position = targets[side][0]
                        self.frames[side, "target"].wxyz = _quaternion(targets[side][1])
                    for kind in ("robot", "target"):
                        self.frames[side, kind].visible = self.show["frames"].value
            ik = self.options["ik"]
            rows = [f"| {side} | {1000 * p:.1f} | {r:.1f} |" + (" ⚠ |" if self.case.ik.out_of_reach((p, r)) else " |")
                    for side, (p, r) in errors.items()]
            failed = [side for side, error in errors.items() if self.case.ik.out_of_reach(error)]
            _, links = self.case.ik.arm_contacts(links=True)
            deep = {name: depth for name, depth in links.items() if depth > ik["contact_depth_m"]}
            contacts = ("Arm links in the scene: " + ", ".join(f"`{name}` {1000 * depth:.0f} mm" for name, depth in
                                                              sorted(deep.items())) if deep else "No arm link in the scene")
            self.errors.content = (f"**Error: out of reach** ({', '.join(failed)})\n\n" if failed else "") + (
                                   ("Wrist error at this frame (thick axes: robot, thin: human)\n\n"
                                    "| Hand | mm | deg | |\n|---|---|---|---|\n" + "\n".join(rows) + "\n\n")
                                   if rows else "") + contacts

    def loop(self):
        period = 1.0 / self.case.demo.reference_hz
        while True:
            started = time.monotonic()
            if self.playing.value:
                with self.lock:
                    self.frame.value = (int(self.frame.value) + 1) % self.case.frames
            self.render()
            time.sleep(max(0.0, period / self.speed.value - (time.monotonic() - started)))


def _quaternion(rotation):
    from scipy.spatial.transform import Rotation

    return Rotation.from_matrix(rotation).as_quat(scalar_first=True)


def serve(suite, *, case=None, host="127.0.0.1", port=11114):
    """Serve the cases of a built suite (or the cases whose case_id contains `case`)."""
    import viser

    suite = h2r_io.load_suite(suite)
    cases = [c for c in suite.cases if case is None or case in c.case_id]
    if not cases:
        raise ValueError(f"No case of {suite.name} matches {case!r}")
    server = viser.ViserServer(host=host, port=port)
    try:
        PlacementViewer(server, suite, cases, settings()).loop()
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()
