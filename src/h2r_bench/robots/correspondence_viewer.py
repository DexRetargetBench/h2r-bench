"""Show the bench's MANO-to-robot hand correspondence in Viser (`view-hand-correspondence`).

The robot is shown as in `view-robot`, with its sliders and wrist handles. On each hand, a flat mean MANO hand
(zero shape) is placed at the MANO wrist that corresponds to the hand's wrist measurement frame, so it follows the
wrist. The fingertips of both hands are marked and joined by lines, and their distances are listed. The human hand
can be hidden, or shifted up along the world z axis so that it does not overlap the robot.
"""

import os
from pathlib import Path
import tempfile
import time

import numpy as np

from ..evaluation.correspondence import FINGERS, load_correspondence
from .viewer import RobotPose, RobotViewer, robot_package

FINGER_COLORS = np.array([(220, 50, 50), (240, 160, 30), (60, 170, 60), (40, 120, 220), (150, 70, 200)])
MANO_COLOR = (230, 190, 160)
SHIFT_M = 0.30  # Shift of the displayed human hand along world +z; the listed distances are measured without it.


def mano_hands(mano_root, sides):
    """Per side, the flat mean MANO hand: vertices relative to its wrist joint in the MANO frame, and faces."""
    import torch

    from h2r_io import mano

    hands = {}
    for side in sides:
        model = mano.model(str(mano_root), side)
        with torch.inference_mode():
            out = model(betas=torch.zeros(1, 10))
        hands[side] = (out.vertices[0].numpy() - out.joints[0, 0].numpy(), model.faces.astype(np.int32))
    return hands


class CorrespondenceViewer(RobotViewer):
    def __init__(self, server, pose, correspondence, hands):
        self.correspondence, self.mano, self.overlay = correspondence, hands, None
        super().__init__(server, pose)
        ids = list(correspondence.mano_vertices)
        with server.gui.add_folder("Correspondence"):
            self.overlay_toggles = {
                "show": server.gui.add_checkbox("Human hand correspondence", True,
                                                hint="The MANO hand, both hands' fingertips and their pairing"),
                "shift": server.gui.add_checkbox(
                    "Shift human hand up", False,
                    hint=f"Move the displayed MANO hands {SHIFT_M:.2f} m up along the world z axis")}
            server.gui.add_markdown(f"Source: `{correspondence.source}`  \nMANO vertices: "
                                    + ", ".join(f"{f} {i}" for f, i in zip(FINGERS, ids)))
            self.distances = server.gui.add_markdown("")
        self.overlay = {}
        for side, (vertices, faces) in hands.items():
            mesh = server.scene.add_mesh_simple(f"/mano/{side}", vertices=vertices, faces=faces, color=MANO_COLOR,
                                                opacity=0.55)
            # Children follow the MANO wrist: its axes and its fingertip vertices.
            server.scene.add_frame(f"/mano/{side}/wrist", axes_length=0.04, axes_radius=0.0015)
            server.scene.add_point_cloud(f"/mano/{side}/tips", points=vertices[ids], colors=FINGER_COLORS,
                                         point_size=0.006, point_shape="circle", precision="float32")
            robot = server.scene.add_point_cloud(f"/tips/{side}/robot", points=np.zeros((5, 3)), colors=FINGER_COLORS,
                                                 point_size=0.006, point_shape="square", precision="float32")
            pairs = server.scene.add_line_segments(f"/tips/{side}/pairs", np.zeros((5, 2, 3)),
                                                   np.repeat(FINGER_COLORS[:, None], 2, axis=1), thickness=2,
                                                   thickness_units="screen")
            self.overlay[side] = (mesh, robot, pairs)
        self.overlay_toggles["show"].on_update(lambda _: self.update_visibility())
        self.overlay_toggles["shift"].on_update(lambda _: self.shift_changed())
        self.render()

    def shift_changed(self):
        with self.lock:
            self.render()

    def fingertips(self):
        """Per side, the MANO wrist (position, rotation), the robot and MANO fingertips (5, 3) in the world, and the
        display shift of the human hand (3,)."""
        import mujoco

        result = {}
        for side, (position, orientation) in self.pose.wrist_frames().items():
            rotation = np.empty(9)
            mujoco.mju_quat2Mat(rotation, orientation)
            origin, frame = self.correspondence.mano_wrist(side, position, rotation.reshape(3, 3))
            human = origin + self.mano[side][0][list(self.correspondence.mano_vertices)] @ frame.T
            robot = self.correspondence.robot_fingertips(self.pose.model, self.pose.data, side)
            shift = np.array([0.0, 0.0, SHIFT_M if self.overlay_toggles["shift"].value else 0.0])
            result[side] = (origin, frame, robot, human, shift)
        return result

    def render(self):
        super().render()
        if self.overlay is None:
            return
        from scipy.spatial.transform import Rotation

        rows = []
        with self.server.atomic():
            for side, (origin, frame, robot, human, shift) in self.fingertips().items():
                mesh, robot_points, pairs = self.overlay[side]
                x, y, z, w = Rotation.from_matrix(frame).as_quat()
                mesh.position, mesh.wxyz = origin + shift, (w, x, y, z)
                robot_points.points = robot
                pairs.points = np.stack([robot, human + shift], axis=1)
                rows.append(f"| {side} | " + " | ".join(f"{d:.1f}" for d in 1000 * np.linalg.norm(robot - human, axis=1))
                            + " |")
            self.distances.content = ("Robot to MANO fingertip (mm, without the display shift)\n\n| Hand | " + " | ".join(FINGERS) + " |\n|"
                                      + "---|" * (len(FINGERS) + 1) + "\n" + "\n".join(rows))

    def update_visibility(self):
        super().update_visibility()
        if self.overlay is None:
            return
        with self.server.atomic():
            for nodes in self.overlay.values():
                for node in nodes:
                    node.visible = self.overlay_toggles["show"].value


def serve(path=None, *, suite_version=None, robot=None, hands=None, mano_root=None, host="127.0.0.1", port=11113):
    """Serve one package or task directory, or a suite version's robot prepared into a temporary directory."""
    import viser

    if path is not None and (suite_version is not None or robot is not None or hands is not None):
        raise ValueError("Give either a package or task directory, or a suite version with a robot and its hands")
    mano_root = mano_root or os.environ.get("H2R_MANO_ROOT")
    if not mano_root or not all((Path(mano_root) / f"MANO_{s}.pkl").is_file() for s in ("LEFT", "RIGHT")):
        raise ValueError("Give --mano-root or set H2R_MANO_ROOT to the directory with MANO_LEFT.pkl and MANO_RIGHT.pkl")
    with tempfile.TemporaryDirectory(prefix="h2r-view-correspondence-") as temporary:
        pose = RobotPose(robot_package(path, suite_version=suite_version, robot=robot, hands=hands,
                                       output_root=temporary))
    semantics = pose.package.semantics
    correspondence = load_correspondence(semantics["hand"])
    if correspondence is None:
        raise ValueError(f"Hand model {semantics['hand']!r} has no conf/evaluation/hands/<hand>/correspondence.yaml")
    correspondence.check_model(pose.model, semantics["hands"])
    server = viser.ViserServer(host=host, port=port)
    try:
        CorrespondenceViewer(server, pose, correspondence, mano_hands(mano_root, list(semantics["hands"])))
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()
