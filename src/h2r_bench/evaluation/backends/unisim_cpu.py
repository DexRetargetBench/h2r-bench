"""UniSim CPU execution with the benchmark's canonical MJCF state ordering."""

import os
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from .backend_config import load_backend_config
from .cpu import central_inertia, collision_candidates, collision_geoms, geom_name


class UnsupportedBackend(NotImplementedError):
    pass


class UniSimCpuRuntime:
    def __init__(self, path, source, count, bodies, audit, *, workers=0):
        import mujoco
        from unisim import create_backend
        from unisim.scene import SceneCfg

        self.backend = None
        self.source, self.count, self.names = source, count, list(bodies)
        configuration = load_backend_config("motrix")
        audit.data["backend_config"] = configuration
        if np.any(source.jnt_pos != 0):
            raise UnsupportedBackend("Motrix body-origin velocity is unverified for nonzero joint anchors")
        tree = ET.parse(path)
        tree.find("option").set("solver", configuration["parameters"]["solver"])
        tree.write(path, encoding="unicode")
        import motrixsim.msd as msd
        imported = msd.from_file(str(path))
        if imported.simulate_option.solver_type != getattr(msd.SolverType, configuration["parameters"]["solver"]):
            raise UnsupportedBackend("UniSim Motrix cannot preserve the requested native solver")
        audit.data["solver_configuration"] = {"solver": configuration["parameters"]["solver"],
                                                "verification": "MSD import setting; native solver-type readback unavailable"}
        links = [body.link for body in imported.hierarchy.bodies]
        while links:
            link = links.pop()
            links.extend(link.children)
            audit.compare(f"body.{link.name}.gravcomp", source.body_gravcomp[source.body(link.name).id], link.gravcomp)
        options = {}
        if workers:
            available = sorted(os.sched_getaffinity(0))
            if workers > len(available):
                raise ValueError("workers exceeds available CPU affinity")
            options["cpu_ids"] = available[:workers]
        try:
            self.backend = create_backend("motrix", scene=SceneCfg(model_file=str(path)), num_envs=count,
                                          sim_dt=float(source.opt.timestep),
                                          base_name=source.body(source.jnt_bodyid[np.flatnonzero(source.jnt_type == 0)[0]]).name,
                                          **options)
            self.backend.materialize()
            self.source, self.count = source, count
            self.model, self.data = self.backend.model, self.backend.data
            self.model.options.solver_tolerance = float(source.opt.tolerance)
            self.model.options.max_iterations = int(source.opt.iterations)
            audit.data["unisim_import"] = self.backend.get_import_report().to_dict()
            audit.data["implementation"] = "unisim"
            self._audit(audit)
            self.qmap, self.vmap = np.full(source.nq, -1), np.full(source.nv, -1)
            for j in range(source.njnt):
                q, v = int(source.jnt_qposadr[j]), int(source.jnt_dofadr[j])
                if source.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                    layout = self.backend.get_root_state_layout(source.body(source.jnt_bodyid[j]).name)
                    self.qmap[q:q + 7], self.vmap[v:v + 6] = layout.qpos_indices, layout.qvel_indices
                else:
                    name = source.joint(j).name
                    self.qmap[q] = self.backend.get_joint_state_qpos_indices([name])[0]
                    self.vmap[v] = self.backend.get_joint_state_qvel_indices([name])[0]
            if (set(self.qmap) != set(range(source.nq)) or set(self.vmap) != set(range(source.nv))):
                raise UnsupportedBackend("UniSim CPU state mapping is not a complete permutation")
            actuators = list(self.backend.get_actuator_names())
            self.controls = [actuators.index(source.actuator(i).name) for i in range(source.nu)]
            self.names = bodies
            self.welds = {name: source.body(source.body_weldid[source.body(name).id]).name
                          for name in bodies if source.body_weldid[source.body(name).id] != 0}
            self.tracked = list(dict.fromkeys([*bodies, *self.welds.values()]))
            self.links = [self.model.get_link(name).index for name in self.tracked]
        except BaseException:
            self.close()
            raise

    def _audit(self, audit):
        m, source = self.model, self.source
        audit.compare("timestep", source.opt.timestep, m.options.timestep)
        audit.compare("gravity", source.opt.gravity, np.asarray(m.options.gravity).reshape(3))
        audit.compare("solver.iterations", source.opt.iterations, m.options.max_iterations)
        audit.compare("solver.tolerance", source.opt.tolerance, m.options.solver_tolerance)
        for j in range(source.njnt):
            if source.jnt_type[j] == 0:
                continue
            name = source.joint(j).name
            joint = m.get_joint(name)
            v = source.jnt_dofadr[j]
            for field, expected, actual in (
                ("axis", source.jnt_axis[j], joint.axis),
                ("armature", source.dof_armature[v], joint.armature),
                ("frictionloss", source.dof_frictionloss[v], joint.frictionloss),
                ("damping", source.dof_damping[v], m.low.dof_force_dampings[joint.dof_vel_index]),
                ("acc_damping", 0., m.low.dof_acc_dampings[joint.dof_vel_index])):
                audit.compare(f"joint.{name}.{field}", expected, actual)
            if source.jnt_limited[j]:
                audit.compare(f"joint.{name}.range", source.jnt_range[j], np.asarray(joint.range).reshape(2))
        for i in range(1, source.nbody):
            if source.body_weldid[i] == 0:
                continue
            name = source.body(i).name
            link = m.get_link(name)
            audit.compare(f"body.{name}.mass", source.body_mass[i], link.mass)
            if source.body_mass[i]:
                audit.compare(f"body.{name}.com", source.body_ipos[i], link.center_of_mass)
                inertia = central_inertia(source, i)
                six = inertia[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]
                audit.compare(f"body.{name}.inertia", six, link.get_inertia_override(self.data)[0],
                              atol=max(1e-12, 8 * np.finfo(np.float32).eps * np.max(np.abs(inertia))))
        colliders = {}
        for g in collision_geoms(source):
            name = geom_name(source, g)
            geom = m.get_geom(name)
            for field, expected, actual in (
                ("friction", source.geom_friction[g], geom.friction),
                ("contype", source.geom_contype[g], geom.collision_group),
                ("conaffinity", source.geom_conaffinity[g], geom.collision_affinity),
                ("margin", source.geom_margin[g], geom.margin), ("gap", source.geom_gap[g], geom.gap),
                ("position", source.geom_pos[g], geom.local_pose[:3]),
                ("rotation", Rotation.from_quat(source.geom_quat[g, [1, 2, 3, 0]]).as_matrix(),
                 Rotation.from_quat(geom.local_pose[3:]).as_matrix())):
                audit.compare(f"geom.{name}.{field}", expected, actual)
            if int(source.geom_type[g]) == 7:
                audit.compare(f"geom.{name}.mesh_transform", np.eye(3),
                              np.eye(3) if geom.mesh_transform is None else geom.mesh_transform)
            elif int(source.geom_type[g]) != 0:
                audit.compare(f"geom.{name}.size", source.geom_size[g], geom.size)
            colliders[g] = m.low.get_collider_indices(name)
            for i in colliders[g]:
                audit.compare(f"geom.{name}.condim", source.geom_condim[g], m.low.colliders[i].condim)
        ignored = {tuple(sorted(pair)) for pair in m.low.pairs_to_ignore}
        candidates, actual = collision_candidates(source), []
        for a, b in candidates:
            allowed = False
            for i in colliders[a]:
                for j in colliders[b]:
                    x, y = m.low.colliders[i], m.low.colliders[j]
                    same = (x.parent.ty, x.parent.index) == (y.parent.ty, y.parent.index)
                    adjacent = (x.parent.ty == y.parent.ty == "link"
                                and m.low.link_joint_indices[x.parent.index] >= 0
                                and m.low.link_joint_indices[y.parent.index] >= 0
                                and (m.low.link_parent_indices[x.parent.index] == y.parent.index
                                     or m.low.link_parent_indices[y.parent.index] == x.parent.index))
                    allowed |= (not same and not adjacent and tuple(sorted((i, j))) not in ignored
                                and bool((x.mask.group & y.mask.collide_with) or (y.mask.group & x.mask.collide_with)))
            actual.append(allowed)
        audit.compare("collision.candidate_mask", list(candidates.values()), actual)
        audit.difference("solver", "UniSim Motrix native PGS; runtime tolerance/iterations explicitly applied. Contact response differs from MuJoCo.")
        audit.difference("clock", "UniSim accumulated step clock; Motrix has no independent native time field.")

    def initialize(self, qpos, qvel):
        q, v = np.empty_like(qpos), np.empty_like(qvel)
        q[:, self.qmap], v[:, self.vmap] = qpos, qvel
        # Tensor reset exposes the configured base plus actuated joints only.
        # The public physics snapshot covers every free root in a multi-object task.
        state = np.concatenate((np.zeros((self.count, 1)), q, v), axis=1)
        self.backend.set_physics_state(state)

    def state(self):
        state = self.backend.get_physics_state_layout().split_state(self.backend.get_physics_state())
        return state.qpos[:, self.qmap], state.qvel[:, self.vmap], state.time.reshape(self.count)

    def bodies(self):
        # Public UniSim model/data expose the actual integrated native poses.
        fields = self.model.get_link_states(self.data, self.links, quat_order="wxyz")
        values = np.concatenate(fields, axis=-1)
        rows = {name: values[:, i].copy() for i, name in enumerate(self.tracked)}
        for name, root in self.welds.items():
            rows[name][:, 7:10] = rows[root][:, 7:10] + np.cross(rows[root][:, 10:13], rows[name][:, :3] - rows[root][:, :3])
        return {name: rows[name] for name in self.names}

    def step(self, forces):
        import torch

        controls = np.empty_like(forces, dtype=np.float32)
        controls[:, self.controls] = forces
        if not np.isfinite(controls).all():
            raise ValueError("Nonfinite UniSim CPU control")
        self.backend.step_tensor(torch.from_numpy(controls), 1)
        return controls[:, self.controls].astype(float)

    def close(self):
        if self.backend is not None:
            self.backend.close()
            self.backend = None
