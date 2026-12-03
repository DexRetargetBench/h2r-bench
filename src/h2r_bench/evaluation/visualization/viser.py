"""Replay saved evaluation states and common references without stepping physics."""

import threading
import time

import numpy as np

from ...robots.model import joint_addresses
from ...robots.viewer import geom_mesh
from ..recording import Recording


class PlaybackScene:
    def __init__(self, server, recording):
        import mujoco

        self.model = model = mujoco.MjModel.from_xml_path(str(recording.task_path / recording.task["scene"]))
        self.data = mujoco.MjData(model)
        mujoco.mj_kinematics(model, self.data)
        self.q_indices = joint_addresses(model, recording.task["semantics"])[0]  # robot_q is the q layout
        self.robot = server.scene.add_frame("/physical/robot", show_axes=False)
        self.object = server.scene.add_frame("/physical/object", show_axes=False)
        self.target = server.scene.add_frame("/reference/object", show_axes=False)
        self.human = server.scene.add_frame("/reference/human", show_axes=False)
        self.robot_frames, self.object_frames, self.target_frames = {}, {}, {}
        robot_names = set(recording.task["semantics"]["body_names"])
        parts = {body: part for part, body in recording.task["object"]["parts"].items()}
        environment = recording.task["environment"]
        static_bodies = {e["body"]: n for n, e in environment.items() if e["body"] != "world"}
        static_geoms = {g: n for n, e in environment.items() if e["shape"] != "mesh"
                        for g in e["collision_geoms"]}
        self.table = server.scene.add_frame("/environment", show_axes=False)
        for index in range(model.ngeom):
            body = int(model.geom_bodyid[index])
            name = model.body(body).name
            if model.geom(index).name in {"table", *static_geoms}:
                parent = "/environment"
            elif model.geom_contype[index] or model.geom_conaffinity[index]:
                continue  # Visual meshes only; no duplicate collision surfaces.
            elif name in robot_names:
                parent = f"/physical/robot/{name}"
                if body not in self.robot_frames:
                    self.robot_frames[body] = server.scene.add_frame(parent, show_axes=False)
            elif name in parts:
                part = parts[name]
                parent = f"/physical/object/{part}"
                self.object_frames[part] = server.scene.add_frame(parent, show_axes=False)
                self.target_frames[part] = server.scene.add_frame(f"/reference/object/{part}", show_axes=False)
            elif name in static_bodies:
                parent = f"/environment/{static_bodies[name]}"
                server.scene.add_frame(parent, show_axes=False, position=self.data.xpos[body],
                                       wxyz=self.data.xquat[body])
            else:
                continue
            vertices, faces = geom_mesh(model, index)
            arguments = dict(vertices=vertices, faces=faces, position=model.geom_pos[index],
                             wxyz=model.geom_quat[index])
            server.scene.add_mesh_simple(f"{parent}/geom-{index}", **arguments,
                color=tuple((model.geom_rgba[index, :3] * 255).astype(int)))
            if name in parts:
                server.scene.add_mesh_simple(f"/reference/object/{parts[name]}/geom-{index}",
                    **arguments, color=(50, 210, 160), opacity=.3)
        colors = {"left": (120, 170, 240), "right": (240, 180, 130)}
        self.hands = {side: server.scene.add_mesh_simple(f"/reference/human/{side}",
            recording.reference[f"{side}_vertices_m"][0], recording.reference[f"{side}_faces"],
            color=colors[side], opacity=.3, side="double") for side in recording.task["hand_sides"]}

    def update(self, arrays, index, reference):
        import mujoco

        self.data.qpos[self.q_indices] = arrays["robot_q"][index]
        mujoco.mj_kinematics(self.model, self.data)
        for body, handle in self.robot_frames.items():
            handle.position = self.data.xpos[body]
            handle.wxyz = self.data.xquat[body]
        for part, handle in self.object_frames.items():
            pose = arrays[f"object_{part}_pose"][index]
            handle.position, handle.wxyz = pose[:3], pose[3:]
        parts, hands, _ = reference
        for part, handle in self.target_frames.items():
            handle.position, handle.wxyz = parts[part]
        for side, handle in self.hands.items():
            handle.vertices = hands[side]


class EvaluationViewer:
    def __init__(self, server, recording, seed=None):
        self.server, self.recording = server, recording
        self.lock = threading.RLock()
        self.index, self.playback_time = 0, 0.0
        self.last_wall = time.monotonic()
        self.arrays = {"tick": np.array([])}
        server.gui.configure_theme(control_width="large", show_share_button=False)
        server.scene.set_up_direction("+z")
        server.gui.add_markdown("# Physical evaluation\nSaved physical states; reference overlays are interpolated.")
        server.gui.add_markdown(f"Simulator: **{recording.run['simulator']}**")
        with server.gui.add_folder("Preprocessed human demo"):
            info, task = recording.reference_info, recording.task
            self.demo_info = server.gui.add_markdown(
                f"Dataset: **{task['dataset']}**  \n"
                f"Sequence: **{task['profile']}**  \n"
                f"Hands: **{', '.join(task['hand_sides'])}**  \n"
                f"Reference rate: **{info['reference_hz']} Hz**\n\n"
                f"Demo ID:\n`{task['demo_id']}`")
        with server.gui.add_folder("Recording"):
            server.gui.add_markdown(f"Task ID:\n`{task['task_id']}`\n\n"
                                    f"Robot: `{task['robot_name']}`")
            self.paths = server.gui.add_markdown("")
        with server.gui.add_folder("Playback"):
            options = [f"seed-{value}" for value in recording.seeds]
            selected = recording.seeds[0] if seed is None else seed
            if selected not in recording.seeds:
                raise ValueError(f"Unknown seed: {selected}")
            self.seed = server.gui.add_dropdown("Episode", options, initial_value=f"seed-{selected}")
            self.play = server.gui.add_checkbox("Play", True)
            self.loop = server.gui.add_checkbox("Loop", True)
            self.frame = server.gui.add_slider("Recorded frame", min=0, max=1, step=1, initial_value=0)
            self.previous = server.gui.add_button("Previous frame")
            self.following = server.gui.add_button("Next frame")
            self.speed = server.gui.add_number("Playback speed", 1.0, min=.05, max=10., step=.05)
            self.clock = server.gui.add_markdown("")
            self.outcome = server.gui.add_markdown("")
        with server.gui.add_folder("Display"):
            self.toggles = {name: server.gui.add_checkbox(label, value) for name, label, value in (
                ("robot", "Robot", True), ("object", "Recorded object", True),
                ("table", "Table", True), ("target", "Reference object (green)", False),
                ("human", "Reference hands", False))}
        self.scene = PlaybackScene(server, recording)
        self.seed.on_update(lambda _: self.select_seed())
        self.frame.on_update(lambda _: self.seek(int(self.frame.value)))
        self.previous.on_click(lambda _: self.seek(self.index - 1))
        self.following.on_click(lambda _: self.seek(self.index + 1))
        self.play.on_update(lambda _: self.reset_clock())
        self.speed.on_update(lambda _: self.reset_clock())
        for toggle in self.toggles.values():
            toggle.on_update(lambda _: self.update_visibility())

        @server.on_client_connect
        def camera(client):
            center = recording.reference["part_pos_m"][0].mean(axis=0)
            client.camera.position = center + [.8, -.9, .5]
            client.camera.look_at = center
            client.camera.up_direction = np.array([0., 0., 1.])

        self.select_seed()

    def reset_clock(self):
        with self.lock:
            self.last_wall = time.monotonic()
            if len(self.arrays["tick"]):
                self.playback_time = float(self.arrays["time_s"][self.index])

    def select_seed(self):
        with self.lock, self.server.atomic():
            self.play.value = False
            self.arrays, result, source = self.recording.load_seed(int(self.seed.value[5:]))
            count = len(self.arrays["tick"])
            self.index = 0
            self.frame.max = max(1, count - 1)
            self.frame.value = 0
            for handle in (self.frame, self.play, self.loop, self.previous, self.following):
                handle.disabled = count < 2
            directory = self.recording.path / self.seed.value
            data_path = directory / ("physical.npz" if source == "Finalized NPZ" else "physical.jsonl")
            self.paths.content = (f"Rollout directory:\n```text\n{self.recording.path}\n```\n\n"
                                  f"Selected episode directory:\n```text\n{directory}\n```\n\n"
                                  + (f"Physical data:\n```text\n{data_path}\n```" if data_path.is_file()
                                     else "No physical data file was saved."))
            reason = result["reason"] if result else "not finalized"
            coverage = (int(self.arrays["tick"][-1]) / self.recording.task["end_tick"]) if count else 0
            self.outcome.content = (f"Recorded outcome: **{reason}**  \n"
                                    f"Time coverage: **{coverage:.1%}**  \n"
                                    f"States: **{count}** · {source}\n\n"
                                    "Reaching the task endpoint does not indicate task success.")
            self.reset_clock()
            self.render()
            self.update_visibility()
            self.play.value = count > 1

    def update_visibility(self):
        with self.lock, self.server.atomic():
            for name, toggle in self.toggles.items():
                getattr(self.scene, name).visible = toggle.value and (
                    name == "table" or bool(len(self.arrays["tick"])))

    def render(self):
        with self.server.atomic():
            if not len(self.arrays["tick"]):
                self.clock.content = "No physical states were recorded for this episode."
                return
            t = float(self.arrays["time_s"][self.index])
            reference = self.recording.sample_reference(t)
            self.scene.update(self.arrays, self.index, reference)
            self.frame.value = self.index
            duration = self.recording.task["end_tick"] * self.recording.task["dt_s"]
            self.clock.content = (f"Time: **{t:.4f} / {duration:.4f} s**  \n"
                                  f"Tick: **{self.arrays['tick'][self.index]} / {self.recording.task['end_tick']}**  \n"
                                  f"Source frame: **{reference[2]:.2f}** (interpolated reference)")

    def seek(self, index):
        with self.lock:
            if not len(self.arrays["tick"]):
                return
            index = max(0, min(index, len(self.arrays["tick"]) - 1))
            if index != self.index:
                self.play.value = False
                self.index = index
                self.reset_clock()
                self.render()

    def tick(self, now=None):
        with self.lock:
            now = time.monotonic() if now is None else now
            elapsed, self.last_wall = now - self.last_wall, now
            if not self.play.value or len(self.arrays["tick"]) < 2:
                return
            times = self.arrays["time_s"]
            self.playback_time += elapsed * self.speed.value
            if self.loop.value and self.playback_time > times[-1]:
                self.playback_time %= times[-1]
            else:
                self.playback_time = min(times[-1], self.playback_time)
            index = int(np.searchsorted(times, self.playback_time, side="right")) - 1
            if index != self.index:
                self.index = index
                self.render()
            if self.index == len(times) - 1 and not self.loop.value:
                self.play.value = False


def serve(run_path, task_path=None, *, seed=None, host="127.0.0.1", port=11111):
    import viser

    recording = Recording(run_path, task_path)
    server = viser.ViserServer(host=host, port=port)
    try:
        viewer = EvaluationViewer(server, recording, seed)
        while True:
            viewer.tick()
            time.sleep(1 / 60)
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()
