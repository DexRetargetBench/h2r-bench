"""Inspect a robot package in Viser: drag each joint and see the kinematic pose, without stepping physics.

Scalar joints have sliders. A pose joint (a free-floating wrist) has a 3D handle at its body: dragging its arrows
and rings sets the joint's world pose directly, so no angle coordinates and no gimbal lock are involved.

With "Simulate" on, the sliders and handles become targets: the robot alone (no scene, its own gravity
compensation) is stepped in plain MuJoCo at 300 Hz in real time, its servos track the targets and each pose joint
follows its handle through the documented pose-servo law. This shows the servos' feel; it is not the evaluation,
which runs the task scene through UniSim.
"""

from dataclasses import dataclass
from pathlib import Path
import tempfile
import threading
import time

import numpy as np

import h2r_io
from h2r_io.robot import POSE_UNIT

UNLIMITED = {"m": 1.0, "rad": np.pi}  # Slider half-range for a joint without limits.
SIMULATION_HZ = 300.0  # The evaluation's nominal physics rate, used by the viewer's simulation.
FRAME_S = 1 / 60  # Simulated time advanced per rendered frame.
SIDE_COLORS = {"left": (90, 140, 230), "right": (230, 140, 70)}


def geom_mesh(model, index):
    """Compiled vertices and faces of one geom in its local frame (MuJoCo's mesh frame for meshes)."""
    import mujoco
    import trimesh

    kind, size = int(model.geom_type[index]), model.geom_size[index]
    if kind == mujoco.mjtGeom.mjGEOM_MESH:
        mesh = int(model.geom_dataid[index])
        vertex, face = int(model.mesh_vertadr[mesh]), int(model.mesh_faceadr[mesh])
        return (model.mesh_vert[vertex:vertex + model.mesh_vertnum[mesh]].copy(),
                model.mesh_face[face:face + model.mesh_facenum[mesh]].copy())
    shapes = {  # Integer keys: a compiled geom type is a plain integer, not the enum.
        int(mujoco.mjtGeom.mjGEOM_BOX): lambda: trimesh.creation.box(extents=2 * size),
        int(mujoco.mjtGeom.mjGEOM_SPHERE): lambda: trimesh.creation.icosphere(radius=size[0]),
        int(mujoco.mjtGeom.mjGEOM_CAPSULE): lambda: trimesh.creation.capsule(height=2 * size[1], radius=size[0]),
        int(mujoco.mjtGeom.mjGEOM_CYLINDER): lambda: trimesh.creation.cylinder(radius=size[0], height=2 * size[1]),
        # A plane (the floor) is infinite; draw a 4 m square, or its own extent when it has one.
        int(mujoco.mjtGeom.mjGEOM_PLANE): lambda: trimesh.creation.box(
            extents=[2 * size[0] or 4.0, 2 * size[1] or 4.0, 1e-3]),
    }
    if kind not in shapes:
        raise ValueError(f"Unsupported geom type {kind}: {model.geom(index).name}")
    mesh = shapes[kind]()
    return mesh.vertices, mesh.faces


@dataclass(frozen=True)
class JointControl:
    """One slider: a robot joint shown in m (slide) or degrees (hinge)."""
    name: str
    side: str           # "left", "right", or "robot" for joints that belong to no single hand
    group: str          # "base", "body", "arm" or "fingers"
    unit: str           # joint unit, "m" or "rad"
    lower: float        # in joint units
    upper: float
    initial: float

    @property
    def scale(self):
        return 1.0 if self.unit == "m" else 180 / np.pi

    @property
    def label(self):
        return f"{self.name} ({'m' if self.unit == 'm' else 'deg'})"


class RobotPose:
    """Joint positions of one robot package and the kinematic quantities the viewer draws.

    `start` gives initial positions of scalar joints by name (joint units); the others start at zero.
    """

    def __init__(self, package, start=None):
        import mujoco

        start = start or {}
        self.package = package
        self.model = mujoco.MjModel.from_xml_path(str(package.mjcf))
        self.data = mujoco.MjData(self.model)
        semantics = package.semantics
        units = dict(zip(semantics["joint_names"], semantics["joint_units"]))
        self.controls = []
        # Base and body (torso) joints once, then each hand's own arm joints and fingers.
        order = [("robot", group, entry["joints"]) for group, entry in semantics["joint_groups"].items()]
        for side, hand in semantics["hands"].items():
            order += [(side, group, hand[group]["joints"]) for group in ("arm", "fingers")]
        self.poses = {}  # Each pose joint's side, by joint name; its world pose is its qpos.
        for side, group, names in order:
            for name in names:
                joint = self.model.joint(name)
                if units[name] == POSE_UNIT:
                    self.poses[name] = side
                    continue
                if joint.limited[0]:
                    lower, upper = (float(v) for v in joint.range)
                else:
                    lower, upper = -UNLIMITED[units[name]], UNLIMITED[units[name]]
                initial = float(np.clip(start.get(name, self.model.qpos0[joint.qposadr[0]]), lower, upper))
                self.controls.append(JointControl(name, side, group, units[name], lower, upper, initial))
        self.by_name = {control.name: control for control in self.controls}
        if unknown := set(start) - set(self.by_name):
            raise ValueError(f"Start pose names joints robot {package.name} does not have: {sorted(unknown)}")
        self.targets, self.pose_targets, self.velocity = {}, {}, set()  # Servo targets while simulating.
        self.reset()

    def reset(self):
        """Every scalar joint at its initial position, every pose joint at its model zero pose."""
        for name in self.poses:
            address = self.model.joint(name).qposadr[0]
            self.data.qpos[address:address + 7] = self.model.qpos0[address:address + 7]
        self.set({control.name: control.initial for control in self.controls})

    def set(self, values):
        """Set named scalar joint positions in joint units (clipped to the slider range) and update kinematics."""
        import mujoco

        for name, value in values.items():
            control = self.by_name[name]
            self.data.qpos[self.model.joint(name).qposadr[0]] = np.clip(value, control.lower, control.upper)
        mujoco.mj_kinematics(self.model, self.data)

    def set_pose(self, name, position, wxyz):
        """Set a pose joint's world pose (its quaternion normalized) and update kinematics."""
        import mujoco

        quaternion = np.asarray(wxyz, dtype=float)
        address = self.model.joint(name).qposadr[0]
        self.data.qpos[address:address + 3] = position
        self.data.qpos[address + 3:address + 7] = quaternion / np.linalg.norm(quaternion)
        mujoco.mj_kinematics(self.model, self.data)

    def pose(self, name):
        """A pose joint's world pose, [x, y, z, qw, qx, qy, qz]."""
        address = self.model.joint(name).qposadr[0]
        return self.data.qpos[address:address + 7].copy()

    def position(self, name):
        return float(self.data.qpos[self.model.joint(name).qposadr[0]])

    def start_simulation(self):
        """Hold the current pose: every servo's target is where its joint is, the robot at rest."""
        import mujoco

        from .model import actuator_map, actuated_joints, joint_controls

        semantics = self.package.semantics
        self.model.opt.timestep = 1 / SIMULATION_HZ
        self.model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        controls = joint_controls(semantics)
        self.actuators = actuator_map(self.model, actuated_joints(semantics), controls)
        self.data.qvel[:] = 0
        self.data.qfrc_applied[:] = 0
        self.velocity = {name for name in self.actuators if controls[name] == "velocity"}
        self.targets = {name: 0.0 if name in self.velocity else self.position(name) for name in self.actuators}
        self.pose_targets = {name: self.pose(name) for name in self.poses}
        mujoco.mj_forward(self.model, self.data)

    def simulate(self, seconds):
        """Advance the robot alone by `seconds` of physics, each servo tracking its target.

        A pose joint gets the pose-servo law as its generalized force: F = kp_t (p* - p) - kd_t v in the world
        at the body origin, tau = kp_r Log(q^-1 q*) - kd_r w in the body frame, on the shortest arc.
        """
        import mujoco

        for name, index in self.actuators.items():
            self.data.ctrl[index] = self.targets[name]
        servos = self.package.semantics.get("pose_servos", {})
        relative, error = np.empty(4), np.empty(3)
        for _ in range(max(1, round(seconds / self.model.opt.timestep))):
            for name, target in self.pose_targets.items():
                servo, joint = servos[name], self.model.joint(name)
                q, v = int(joint.qposadr[0]), int(joint.dofadr[0])
                quaternion = self.data.qpos[q + 3:q + 7] / np.linalg.norm(self.data.qpos[q + 3:q + 7])
                mujoco.mju_mulQuat(relative, quaternion * [1, -1, -1, -1], target[3:])
                mujoco.mju_quat2Vel(error, -relative if relative[0] < 0 else relative, 1.0)
                self.data.qfrc_applied[v:v + 3] = (servo["kp_translation"] * (target[:3] - self.data.qpos[q:q + 3])
                                                   - servo["kd_translation"] * self.data.qvel[v:v + 3])
                self.data.qfrc_applied[v + 3:v + 6] = (servo["kp_rotation"] * error
                                                       - servo["kd_rotation"] * self.data.qvel[v + 3:v + 6])
            mujoco.mj_step(self.model, self.data)
        mujoco.mj_kinematics(self.model, self.data)

    def stop_simulation(self):
        """Back to kinematics: the robot stays where the physics left it."""
        import mujoco

        self.data.qvel[:] = 0
        self.data.qfrc_applied[:] = 0
        self.targets, self.pose_targets = {}, {}
        mujoco.mj_kinematics(self.model, self.data)

    def wrist_frames(self):
        """World pose (xyz, wxyz) of each hand's wrist measurement frame."""
        import mujoco

        frames = {}
        for side, hand in self.package.semantics["hands"].items():
            body = self.model.body(hand["wrist_body"]).id
            local = np.asarray(hand["wrist_frame_in_body"], dtype=float)
            position = np.empty(3)
            mujoco.mju_rotVecQuat(position, local[:3], self.data.xquat[body])
            orientation = np.empty(4)
            mujoco.mju_mulQuat(orientation, self.data.xquat[body], local[3:])
            frames[side] = (self.data.xpos[body] + position, orientation)
        return frames

    def joint_axes(self, length):
        """Segments through each scalar joint's anchor along its world axis, in control order."""
        ids = [self.model.joint(control.name).id for control in self.controls]
        anchor, axis = self.data.xanchor[ids], self.data.xaxis[ids]
        return np.stack([anchor - length * axis, anchor + length * axis], axis=1)


class RobotViewer:
    def __init__(self, server, pose):
        self.server, self.pose = server, pose
        self.lock = threading.RLock()
        model, package = pose.model, pose.package
        semantics = package.semantics
        server.gui.configure_theme(control_width="large", show_share_button=False)
        server.scene.set_up_direction("+z")
        server.gui.add_markdown(f"# Robot `{package.name}`")
        with server.gui.add_folder("Package", expand_by_default=False):
            server.gui.add_markdown(
                f"Arm: **{semantics['arm']}** · Hand: **{semantics['hand']}**  \n"
                f"Hands: **{', '.join(package.hands)}** · Joints: **{len(semantics['joint_names'])}**\n\n"
                f"Robot ID:\n`{package.robot_id}`\n\nPath:\n```text\n{package.path}\n```")
        with server.gui.add_folder("Display"):
            toggles = [("visual", "Visual geometry", True), ("collision", "Collision geometry", False),
                       ("wrists", "Wrist measurement frames", True), ("axes", "Joint axes", False)]
            if pose.poses:
                toggles.append(("handles", "Wrist pose handles", True))
            self.toggles = {name: server.gui.add_checkbox(label, value) for name, label, value in toggles}
        self.simulating = server.gui.add_checkbox(
            "Simulate", False, hint="Sliders and handles become servo targets; the robot alone is stepped in plain "
                                    "MuJoCo at 300 Hz in real time (not the evaluation's UniSim scene)")
        self.reset = server.gui.add_button(
            "Reset to initial pose", hint="The robot's start pose if configured, otherwise each joint at its zero, "
                                          "clipped to its limits")
        self.sliders, self.readouts = {}, {}
        folders = [("robot", "base", "Base"), ("robot", "body", "Body")]
        folders += [(side, group, f"{side.capitalize()} {group}") for side in package.hands for group in ("arm", "fingers")]
        for side, group, title in folders:
            controls = [c for c in pose.controls if (c.side, c.group) == (side, group)]
            handles = [name for name, owner in pose.poses.items() if (owner, group) == (side, "arm")]
            if handles:  # A pose joint: dragged in the scene, its pose shown here.
                with server.gui.add_folder(title):
                    for name in handles:
                        self.readouts[name] = server.gui.add_markdown(self.readout(name))
            if not controls:
                continue
            with server.gui.add_folder(title, expand_by_default=group != "fingers"):
                for control in controls:
                    low, high = control.lower * control.scale, control.upper * control.scale
                    self.sliders[control.name] = server.gui.add_slider(
                        control.label, min=low, max=high, step=0.001 if control.unit == "m" else 0.1,
                        initial_value=control.initial * control.scale)
        # Geoms hang from per-body frames under two roots, so each geometry kind can be hidden at once.
        self.roots = {kind: server.scene.add_frame(f"/{kind}", show_axes=False) for kind in ("visual", "collision")}
        self.bodies = {}
        for index in range(model.ngeom):
            body = int(model.geom_bodyid[index])
            kind = "collision" if model.geom_contype[index] or model.geom_conaffinity[index] else "visual"
            parent = f"/{kind}/{model.body(body).name or body}"
            if (kind, body) not in self.bodies:
                self.bodies[kind, body] = server.scene.add_frame(parent, show_axes=False)
            vertices, faces = geom_mesh(model, index)
            color = (tuple((model.geom_rgba[index, :3] * 255).astype(int)) if kind == "visual" else (220, 60, 60))
            server.scene.add_mesh_simple(f"{parent}/geom-{index}", vertices=vertices, faces=faces,
                                         position=model.geom_pos[index], wxyz=model.geom_quat[index],
                                         color=color, opacity=1.0 if kind == "visual" else 0.5)
        self.wrists = {side: server.scene.add_frame(f"/wrists/{side}", axes_length=0.06, axes_radius=0.003)
                       for side in package.hands}
        # A 3D handle per pose joint, at its body: arrows translate, rings rotate, the plane squares slide.
        self.handles = {}
        for name in pose.poses:
            current = pose.pose(name)
            self.handles[name] = server.scene.add_transform_controls(
                f"/handles/{name}", scale=0.15, position=current[:3], wxyz=current[3:])
            self.handles[name].on_update(lambda _, name=name: self.dragged(name))
        self.axis_colors = np.repeat([[SIDE_COLORS.get(c.side, (120, 120, 120))] for c in pose.controls], 2, axis=1)
        self.axes = server.scene.add_line_segments("/axes", pose.joint_axes(0.03), self.axis_colors,
                                                   thickness=3, thickness_units="screen", visible=False)
        for name, slider in self.sliders.items():
            slider.on_update(lambda _, name=name: self.moved(name))
        self.reset.on_click(lambda _: self.home())
        self.simulating.on_update(lambda _: self.toggle_simulation())
        for toggle in self.toggles.values():
            toggle.on_update(lambda _: self.update_visibility())

        @server.on_client_connect
        def camera(client):
            center = np.mean([position for position, _ in pose.wrist_frames().values()], axis=0)
            client.camera.position = center + [0.6, -0.6, 0.4]
            client.camera.look_at = center
            client.camera.up_direction = np.array([0.0, 0.0, 1.0])

        self.render()
        self.update_visibility()
        self.running = True
        threading.Thread(target=self.loop, daemon=True).start()

    def loop(self):
        """While simulating, advance the physics in real time and draw it."""
        while self.running:
            started = time.monotonic()
            with self.lock:
                if self.simulating.value:
                    self.pose.simulate(FRAME_S)
                    self.render()
            time.sleep(max(0.0, FRAME_S - (time.monotonic() - started)))

    def toggle_simulation(self):
        with self.lock:
            if self.simulating.value:
                self.pose.start_simulation()
            else:
                self.pose.stop_simulation()
                self.follow()
            self.render()

    def follow(self):
        """Put every slider and handle at the robot's current pose."""
        with self.server.atomic():
            for control in self.pose.controls:
                self.sliders[control.name].value = self.pose.position(control.name) * control.scale
            for name, handle in self.handles.items():
                current = self.pose.pose(name)
                handle.position, handle.wxyz = current[:3], current[3:]

    def moved(self, name):
        with self.lock:
            control = next(c for c in self.pose.controls if c.name == name)
            value = float(np.clip(self.sliders[name].value / control.scale, control.lower, control.upper))
            if self.simulating.value:
                if name not in self.pose.velocity:  # A velocity joint's target stays at rest.
                    self.pose.targets[name] = value
                return
            self.pose.set({name: value})
            self.render()

    def dragged(self, name):
        with self.lock:
            handle = self.handles[name]
            if self.simulating.value:
                quaternion = np.asarray(handle.wxyz, dtype=float)
                self.pose.pose_targets[name] = np.r_[handle.position, quaternion / np.linalg.norm(quaternion)]
                return
            self.pose.set_pose(name, handle.position, handle.wxyz)
            self.render()

    def readout(self, name):
        x, y, z, *quaternion = self.pose.pose(name)
        return (f"`{name}`: drag its handle in the scene.  \n"
                f"Position (m): {x:.3f}, {y:.3f}, {z:.3f}  \n"
                f"Quaternion (wxyz): {', '.join(f'{v:.3f}' for v in quaternion)}")

    def home(self):
        with self.lock, self.server.atomic():
            self.pose.reset()
            if self.simulating.value:
                self.pose.start_simulation()
            self.follow()
            self.render()

    def render(self):
        data = self.pose.data
        with self.server.atomic():
            for (_, body), handle in self.bodies.items():
                handle.position, handle.wxyz = data.xpos[body], data.xquat[body]
            for side, (position, orientation) in self.pose.wrist_frames().items():
                self.wrists[side].position, self.wrists[side].wxyz = position, orientation
            self.axes.points = self.pose.joint_axes(0.03)
            for name, markdown in self.readouts.items():
                markdown.content = self.readout(name)

    def update_visibility(self):
        with self.server.atomic():
            for kind, root in self.roots.items():
                root.visible = self.toggles[kind].value
            for handle in self.wrists.values():
                handle.visible = self.toggles["wrists"].value
            self.axes.visible = self.toggles["axes"].value
            for handle in self.handles.values():
                handle.visible = self.toggles["handles"].value


def robot_package(path=None, *, suite_version=None, robot=None, hands=None, output_root=None):
    """A robot package from a package or task directory, or prepared under `output_root` from a suite version's robot."""
    if path is not None:
        path = Path(path)
        return h2r_io.load_task(path).robot if (path / "task.json").is_file() else h2r_io.load_robot(path)
    from omegaconf import OmegaConf

    from .model import compose_config, prepare_robot

    config = compose_config(suite_version, [] if robot is None else [f"robot={robot}"])
    selected = list(config.hands) if hands is None else list(hands)
    return h2r_io.load_robot(prepare_robot({"suite_version": suite_version, "hands": selected,
                                            "robot": OmegaConf.to_container(config.robot, resolve=True),
                                            "output_root": str(output_root)}))


def start_pose(robot):
    """The start pose of a robot by name (joint positions in rad), empty when none is configured."""
    from omegaconf import OmegaConf

    from ..config import config_directory

    return dict(OmegaConf.load(config_directory() / "view_placement.yaml").start_pose.get(robot, {}))


def serve(path=None, *, suite_version=None, robot=None, hands=None, host="127.0.0.1", port=11112):
    """Serve one package or task directory, or a suite version's robot prepared into a temporary directory."""
    import viser

    if path is not None and (suite_version is not None or robot is not None or hands is not None):
        raise ValueError("Give either a package or task directory, or a suite version with a robot and its hands")
    # The compiled model stays in memory, so a temporary package is removed before serving.
    with tempfile.TemporaryDirectory(prefix="h2r-view-robot-") as temporary:
        package = robot_package(path, suite_version=suite_version, robot=robot, hands=hands, output_root=temporary)
        pose = RobotPose(package, start_pose(package.name))
    server = viser.ViserServer(host=host, port=port)
    try:
        RobotViewer(server, pose)
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()
