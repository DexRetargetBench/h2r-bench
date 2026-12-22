"""The bench's correspondence between the MANO hand of a demo and a robot hand.

Defined per hand model in `conf/evaluation/hands/<hand>/correspondence.yaml`: the MANO wrist joint corresponds to
each hand's wrist measurement frame (an axis alignment, no position offset), and each fingertip to a MANO vertex
and a point in a robot body.
"""

from dataclasses import dataclass

import numpy as np
from omegaconf import OmegaConf

from h2r_io.files import sha256
from ..config import config_directory

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
MANO_VERTICES = 778


@dataclass(frozen=True)
class HandCorrespondence:
    mano_axes: dict          # side -> (3, 3): columns are the MANO wrist axes in the wrist measurement frame
    mano_vertices: tuple     # one MANO vertex per finger, in FINGERS order
    robot_points: tuple      # (body pattern with "{side}", (3,) point in that body) per finger, in FINGERS order
    source: str
    sha256: str

    def mano_wrist(self, side, wrist_position, wrist_rotation):
        """World position and rotation matrix of the MANO wrist that corresponds to a wrist measurement frame."""
        return np.asarray(wrist_position, dtype=float), np.asarray(wrist_rotation, dtype=float) @ self.mano_axes[side]

    def human_fingertips(self, vertices):
        """Fingertip positions (..., 5, 3) from MANO vertices (..., 778, 3)."""
        return np.asarray(vertices)[..., list(self.mano_vertices), :]

    def robot_bodies(self, side):
        return [pattern.format(side=side) for pattern, _ in self.robot_points]

    def robot_fingertips(self, model, data, side):
        """World fingertip positions (5, 3) of one hand from MuJoCo kinematics."""
        points = []
        for name, (_, offset) in zip(self.robot_bodies(side), self.robot_points):
            body = model.body(name).id
            points.append(data.xpos[body] + data.xmat[body].reshape(3, 3) @ offset)
        return np.stack(points)

    def check_model(self, model, hands):
        """Every fingertip body exists below its hand's wrist body; hands maps a side to its semantics."""
        for side, hand in hands.items():
            if side not in self.mano_axes:
                raise ValueError(f"{self.source}: no wrist axes for the {side} hand")
            wrist = model.body(hand["wrist_body"]).id
            for name in self.robot_bodies(side):
                try:
                    parent = model.body(name).id
                except KeyError:
                    raise ValueError(f"{self.source}: fingertip body missing from the model: {name}") from None
                while parent and parent != wrist:
                    parent = int(model.body_parentid[parent])
                if parent != wrist:
                    raise ValueError(f"{self.source}: fingertip body is not below the {side} wrist: {name}")


def load_correspondence(hand):
    """The correspondence of a hand model, or None when it has none."""
    path = config_directory() / "evaluation" / "hands" / hand / "correspondence.yaml"
    if not path.is_file():
        return None
    source = path.relative_to(config_directory()).as_posix()
    data = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    try:
        axes = data["wrist"]["mano_axes_in_wrist_frame"]
        tips = data["fingertips"]
        vertices, robot = tips["mano_vertices"], tips["robot"]
        if set(data) != {"wrist", "fingertips"} or set(data["wrist"]) != {"mano_axes_in_wrist_frame"}:
            raise KeyError
        if set(tips) != {"mano_vertices", "robot"} or set(vertices) != set(FINGERS) or set(robot) != set(FINGERS):
            raise KeyError
    except (KeyError, TypeError):
        raise ValueError(f"{source}: expected wrist.mano_axes_in_wrist_frame and fingertips.mano_vertices/robot "
                         f"for {', '.join(FINGERS)}") from None
    mano_axes = {}
    for side, matrix in axes.items():
        matrix = np.asarray(matrix, dtype=float)
        if (side not in ("left", "right") or matrix.shape != (3, 3)
                or not np.allclose(matrix @ matrix.T, np.eye(3), atol=1e-6) or np.linalg.det(matrix) < 0):
            raise ValueError(f"{source}: wrist axes of {side!r} must be a 3x3 rotation matrix")
        mano_axes[side] = matrix
    ids = tuple(vertices[finger] for finger in FINGERS)
    if not all(type(i) is int and 0 <= i < MANO_VERTICES for i in ids) or len(set(ids)) != len(ids):
        raise ValueError(f"{source}: MANO fingertips must be distinct vertex ids below {MANO_VERTICES}")
    points = []
    for finger in FINGERS:
        entry = robot[finger]
        point = np.asarray(entry.get("xyz", ()) if isinstance(entry, dict) else (), dtype=float)
        if (not isinstance(entry, dict) or set(entry) != {"body", "xyz"} or not isinstance(entry["body"], str)
                or "{side}" not in entry["body"] or point.shape != (3,) or not np.isfinite(point).all()):
            raise ValueError(f"{source}: robot fingertip {finger!r} must have a '{{side}}' body and an xyz point")
        points.append((entry["body"], point))
    return HandCorrespondence(mano_axes, ids, tuple(points), source, sha256(path))
