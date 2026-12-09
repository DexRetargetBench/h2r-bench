"""Named, unreduced robot contacts from the last physical solve."""

from itertools import combinations
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

SCHEMA = "h2r-body-contacts-v1"
EXTERNAL_COVERAGE = "robot-object-environment"  # Robot against objects and environment, not robot-robot.
FULL_COVERAGE = "robot-all-v1"
CAPACITY = 64  # Per body pair; an extra sentinel detects truncation.


def resolve_contact_sensing(value=None):
    """Shared runtime sampling defaults, independent of method and collision physics.

    `log_observations` (optional, default off) also writes every frame sent to a controller that requested
    contact to contact_observations.jsonl: a large debugging log that scoring does not read.
    """
    if value is None:
        return {"enabled": True, "include_robot_robot": False, "log_observations": False}
    if not isinstance(value, dict) or not {"enabled", "include_robot_robot"} <= set(value) <= {
            "enabled", "include_robot_robot", "log_observations"}:
        raise ValueError("contact_sensing requires enabled and include_robot_robot, and may set log_observations")
    for key, enabled in value.items():
        if type(enabled) is not bool:
            raise ValueError(f"contact_sensing.{key} must be a boolean")
    return {"log_observations": False, **value}


def _host_stack(arrays, shape):
    """Stack equally shaped NumPy or Torch arrays into one host array."""
    if getattr(arrays[0], "is_cuda", False):
        import torch

        return torch.stack([a.reshape(shape) for a in arrays]).cpu().numpy()
    return np.stack([np.asarray(a).reshape(shape) for a in arrays])


class ContactSensors:
    """Authored per-body-pair contact sensors and last-solve body poses.

    Body-local surface points use last-solve poses, not post-integration
    kinematics. Force is in world coordinates and acts on the second body.
    """

    def __init__(self, model, robot_bodies, object_bodies, sensors, environment=None,
                 coverage=EXTERNAL_COVERAGE, *, observe_robot_robot_contacts=True):
        if coverage not in (EXTERNAL_COVERAGE, FULL_COVERAGE):
            raise ValueError(f"Unsupported contact coverage: {coverage}")
        if type(observe_robot_robot_contacts) is not bool:
            raise ValueError("observe_robot_robot_contacts must be a boolean")
        self.coverage = coverage if observe_robot_robot_contacts else EXTERNAL_COVERAGE
        enabled = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
        enabled[model.pair_geom1] = enabled[model.pair_geom2] = True
        colliding = {model.body(int(b)).name for b in model.geom_bodyid[enabled]}
        if coverage == FULL_COVERAGE:
            covered = set(robot_bodies) | set(object_bodies)
            world_geoms = set()
            for entity in (environment or {}).values():
                if entity["body"] == "world":
                    world_geoms.update(entity["collision_geoms"])
                else:
                    covered.add(entity["body"])
            missing = [model.geom(int(g)).name for g in np.flatnonzero(enabled)
                       if model.body(int(model.geom_bodyid[g])).name not in covered
                       and model.geom(int(g)).name not in world_geoms]
            if missing:
                raise ValueError(f"Full contact coverage has unbound collision geoms: {missing}")
        self.pairs = [(a, b) for a in robot_bodies for b in object_bodies
                      if a in colliding and b in colliding]
        if coverage == FULL_COVERAGE and observe_robot_robot_contacts:
            # body1/body2 select exact bodies, unlike subtree1/subtree2.
            # An unordered robot pair publishes each contact exactly once.
            self.pairs.extend(combinations(sorted(set(robot_bodies) & colliding), 2))
        selections = [{"body2": b} for _, b in self.pairs]
        self.environment_ids = [None] * len(self.pairs)
        for name, entity in (environment or {}).items():
            # Fixed source bodies have their own frame. World geoms need a geom
            # selector to distinguish the table from other static primitives.
            targets = ([{"geom2": g} for g in entity["collision_geoms"]]
                       if entity["body"] == "world" else [{"body2": entity["body"]}])
            for a in robot_bodies:
                if a in colliding:
                    for target in targets:
                        self.pairs.append((a, entity["body"]))
                        selections.append(target)
                        self.environment_ids.append(name)
        self.bodies = sorted({body for pair in self.pairs for body in pair})
        body_indices = {body: i for i, body in enumerate(self.bodies)}
        self._pair_body_indices = np.asarray([[body_indices[a], body_indices[b]]
                                             for a, b in self.pairs], dtype=np.intp).reshape(-1, 2)
        self.pair_sensors = [f"h2r_contact_{i}" for i in range(len(self.pairs))]
        for name, (a, _), selection in zip(self.pair_sensors, self.pairs, selections):
            ET.SubElement(sensors, "contact", name=name, body1=a, **selection, reduce="none",
                          num=str(CAPACITY + 1), data="found force dist pos normal tangent")
        self.pose_sensors = {"framepos": [], "framequat": []}
        for i, body in enumerate(self.bodies):
            for tag, names in self.pose_sensors.items():
                names.append(f"h2r_solve_{tag}_{i}")
                ET.SubElement(sensors, tag, name=names[-1], objtype="xbody", objname=body)
        self.names = [*self.pair_sensors, *(n for pair in zip(*self.pose_sensors.values()) for n in pair)]

    def read(self, sensors, count):
        """Decode named per-world sensor arrays in pair/world/slot order.

        Host data (NumPy or CPU Torch) is decoded with NumPy. CUDA tensors are
        validated and selected on the device; only active rows are copied.
        Validation covers every slot and the overflow sentinel. Solve poses are
        looked up only for bodies in active contacts.
        """
        if not self.pairs:
            return [[] for _ in range(count)]
        # nonzero keeps pair/world/slot order, including zero-force contacts.
        values = [sensors[name] for name in self.pair_sensors]
        if getattr(values[0], "is_cuda", False):
            import torch

            values = torch.stack([v.reshape(count, CAPACITY + 1, 14) for v in values])
            status = torch.stack((torch.isfinite(values).all(dim=(1, 2, 3)),
                                  (values[:, :, -1, 0] != 0).any(dim=1)), dim=1).cpu().numpy()
            self._validate_status(status[:, 0], status[:, 1])
            active = torch.nonzero(values[:, :, :CAPACITY, 0] != 0, as_tuple=True)
            rows = values[active].cpu().numpy()
            pair, world, _ = (index.cpu().numpy() for index in active)
        else:
            values = _host_stack(values, (count, CAPACITY + 1, 14))
            self._validate_status(np.isfinite(values.reshape(len(self.pairs), -1)).all(axis=1),
                                  (values[:, :, -1, 0] != 0).any(axis=1))
            pair, world, slot = np.nonzero(values[:, :, :CAPACITY, 0])
            rows = values[pair, world, slot]
        result = [[] for _ in range(count)]
        if not len(pair):
            return result
        used, local = np.unique(self._pair_body_indices[pair].ravel(), return_inverse=True)
        a, b = local.reshape(-1, 2).T
        positions = _host_stack([sensors[self.pose_sensors["framepos"][i]] for i in used], (count, 3))
        quaternions = _host_stack([sensors[self.pose_sensors["framequat"][i]] for i in used], (count, 4))
        rotations = Rotation.from_quat(quaternions.reshape(-1, 4)[:, [1, 2, 3, 0]])
        inverse = rotations.inv().as_matrix().reshape(len(used), count, 3, 3)
        force, distance, midpoint = rows[:, 1:4], rows[:, 4:5], rows[:, 5:8]
        normal, tangent = rows[:, 8:11], rows[:, 11:14]
        offset = 0.5 * distance * normal
        point1 = np.einsum("nij,nj->ni", inverse[a, world], midpoint - offset - positions[a, world])
        point2 = np.einsum("nij,nj->ni", inverse[b, world], midpoint + offset - positions[b, world])
        basis = np.stack((normal, tangent, np.cross(normal, tangent)), axis=1)
        force_world = (force[:, None, :] @ basis)[:, 0]
        for i, w, p1, p2, f in zip(pair, world, point1.tolist(), point2.tolist(), force_world.tolist()):
            body1, body2 = self.pairs[i]
            record = {"body1": body1, "body2": body2, "point1_local": p1, "point2_local": p2,
                      "force_on_body2_world": f}
            if self.environment_ids[i]:
                record["environment_id"] = self.environment_ids[i]
            result[w].append(record)
        return result

    def _validate_status(self, finite, overflow):
        bad = np.flatnonzero(~finite | overflow)
        if len(bad):
            i = bad[0]
            if not finite[i]:
                raise ValueError("Non-finite contact sensor data")
            a, b = self.pairs[i]
            raise ValueError(f"Contact sensor capacity exceeded for {a}/{b}: {CAPACITY}")


FINGER_FORCES = "h2r-finger-contact-forces-v1"
FINGER_FORCES_FILE = "finger_contact_forces.npz"


class FingerForces:
    """Per-finger compressive normal force on the target object bodies, from the last physical solve.

    One exact-body contact sensor per (finger body, target body) pair reports the normal component
    of every contact in its contact frame. The positive parts are summed per contact and then over
    each finger's pairs, so a contact moving between links of a finger or between target parts stays
    in the same column. Palms, other fingers, scenery and context objects have no sensor here.
    Independent of the contact observations a controller may request.
    """

    def __init__(self, model, binding, sensors):
        from ..robots.model import colliding_geoms

        touching = {model.body(int(b)).name for b in model.geom_bodyid[colliding_geoms(model)]}
        self.regions = [region["name"] for region in binding["regions"]]
        self.targets = list(binding["target_bodies"])
        self.pairs = [(k, body, target) for k, region in enumerate(binding["regions"])
                      for body in region["bodies"] for target in self.targets
                      if body in touching and target in touching]
        missing = {region["name"] for region in binding["regions"]} - {self.regions[k] for k, *_ in self.pairs}
        if missing or not self.targets:
            raise ValueError(f"Finger regions without a contact sensor: {sorted(missing)}")
        self.names = [f"h2r_finger_force_{i}" for i in range(len(self.pairs))]
        for name, (_, body, target) in zip(self.names, self.pairs):
            ET.SubElement(sensors, "contact", name=name, body1=body, body2=target, reduce="none",
                          num=str(CAPACITY + 1), data="found force")
        # Pair → finger assignment, applied as one matrix product.
        self.assignment = np.zeros((len(self.pairs), len(self.regions)))
        self.assignment[np.arange(len(self.pairs)), [k for k, *_ in self.pairs]] = 1
        self._device_assignment = None

    def metadata(self):
        return {"format": FINGER_FORCES, "file": FINGER_FORCES_FILE, "regions": self.regions,
                "target_bodies": self.targets, "sensor_pairs": [[self.regions[k], body, target]
                                                                for k, body, target in self.pairs],
                "force": "sum_of_positive_contact_frame_normal_force_n", "timing": "last_physics_solve",
                "capacity_per_body_pair": CAPACITY}

    def read(self, sensors, count):
        """[count, fingers] float64 forces; every slot, including the overflow sentinel, is validated."""
        values = [sensors[name] for name in self.names]
        if getattr(values[0], "is_cuda", False):
            import torch

            # Reduce on the device; only the per-finger forces and two flags are copied.
            values = torch.stack([v.reshape(count, CAPACITY + 1, 4) for v in values])
            if self._device_assignment is None or self._device_assignment.device != values.device:
                self._device_assignment = torch.as_tensor(self.assignment, dtype=values.dtype, device=values.device)
            active = values[:, :, :CAPACITY, 0] != 0
            pair = torch.where(active, values[:, :, :CAPACITY, 1].clamp(min=0), 0).sum(dim=2)
            status = torch.stack((torch.isfinite(values).all(dim=(1, 2, 3)),
                                  (values[:, :, -1, 0] != 0).any(dim=1)), dim=1)
            forces = pair.T @ self._device_assignment
            forces, status = forces.double().cpu().numpy(), status.cpu().numpy()
            finite, overflow = status[:, 0], status[:, 1]
        else:
            values = _host_stack(values, (count, CAPACITY + 1, 4))
            finite = np.isfinite(values.reshape(len(self.pairs), -1)).all(axis=1)
            overflow = (values[:, :, -1, 0] != 0).any(axis=1)
            active = values[:, :, :CAPACITY, 0] != 0
            pair = np.where(active, np.maximum(values[:, :, :CAPACITY, 1], 0), 0).sum(axis=2)
            forces = pair.T.astype(np.float64) @ self.assignment
        bad = np.flatnonzero(~finite | overflow)
        if len(bad):
            k, body, target = self.pairs[bad[0]]
            if not finite[bad[0]]:
                raise ValueError(f"Non-finite finger contact force: {body}/{target}")
            raise ValueError(f"Finger contact sensor capacity exceeded for {body}/{target}: {CAPACITY}")
        return forces
