"""Reference playback and read-only physics inspection of a demo package."""

from colorsys import hsv_to_rgb
import json
from pathlib import Path
import threading
import time

import numpy as np

from ..bundle import Bundle, load_bundle


def _unit(field: str) -> str:
    for suffix, unit in (("_kg_m2", "kg·m²"), ("_kg_m3", "kg/m³"), ("_m_s2", "m/s²"),
                         ("_kg", "kg"), ("_rad", "rad"), ("_m", "m"), ("_s", "s")):
        if field.endswith(suffix):
            return unit
    return {"friction": "N·m", "damping": "N·m·s/rad", "stiffness": "N·m/rad",
            "armature": "kg·m²"}.get(field, "—")


def physics_rows(bundle: Bundle, selection: str) -> list[dict]:
    """Use compiled values for physical quantities, and retain provenance units."""
    scene = bundle.scene
    rows = []

    def add(field, value, source, unit=None):
        rows.append({"parameter": field, "value": value, "unit": unit or _unit(field.split(".")[-1]),
                     "source": source})

    if not scene:  # A source-only package has no physical scene.
        add("scope", "source reference only; no dynamics", "source-only reference")
        add("sampling", bundle.reference["sampling"], "preprocessing")
        return rows
    history = scene["parameter_sources"]["fields"]

    def origin(field):
        chain = history.get("scene." + field, [])
        return chain[-1]["layer"] if chain else "MuJoCo compiled default"

    if selection in scene["environment"]:
        add("constraint", "Static environment; no tracking target", "benchmark")
        for field, value in scene["environment"][selection].items():
            add(field, value, "fixed environment; no tracking target")
    elif selection in scene["compiled"]["joints"]:
        for field, value in scene["compiled"]["joints"][selection].items():
            add(field, value, "explicit benchmark physical profile")
    elif selection in scene["parts"]:
        part = scene["parts"][selection]
        for field, value in scene["compiled"]["parts"][selection].items():
            add(field, value, part["origins"][field])
        add("density_kg_m3", part["density_kg_m3"], "material mesh inference, or unknown for imported inertials")
        add("inertia_frame", "about COM, expressed in part-local axes", "explicit local body frame")
    elif selection == "Collision":
        for field, value in scene["compiled"]["collision_rules"].items():
            add(field, value, "compiled scene")
        for name, resource in scene["resources"].items():
            if "collision_primitive" in resource:
                add(f"{name}.collision_primitive", resource["collision_primitive"], "authored native collider")
            else:
                add(f"{name}.convex_pieces", len(resource["collision"]), "saved CoACD resource")
        validation = json.loads((bundle.path / "diagnostics.json").read_text())["validation"]
        add("max_table_penetration_m", validation["max_table_penetration_m"],
            "geometric diagnostic over selected source window")
        add("worst_source_frame", validation["worst_source_frame"], "geometric diagnostic")
        # All effective per-geom filtering and solver values remain inspectable.
        for name, values in scene["compiled"]["geoms"].items():
            add(f"geom.{name}", values, "MuJoCo compiled model")
    else:
        table = scene["compiled"]["geoms"]["table"]
        cylinder = scene["environment"]["table"]["shape"] == "cylinder"
        half = table["size"][1] if cylinder else table["size"][2]
        add("table.position_m", table["pos"], "derived from center_xy_m, height_m and thickness_m")
        add("table.quaternion_wxyz", table["quat"], "axis-aligned unless scene.placement turns it")
        add("table.center_xy_m", table["pos"][:2], origin("table.center_xy_m"))
        if cylinder:
            add("table.radius_m", table["size"][0], origin("table.radius_m"))
        else:
            add("table.size_m", (2 * np.asarray(table["size"])).tolist(), "derived from size_xy_m and thickness_m")
            add("table.size_xy_m", (2 * np.asarray(table["size"][:2])).tolist(), origin("table.size_xy_m"))
        add("table.thickness_m", 2 * half, origin("table.thickness_m"))
        add("table.height_m", table["pos"][2] + half, origin("table.height_m"))
        add("gravity_m_s2", scene["compiled"]["options"]["gravity"], origin("gravity_m_s2"))
        add("timestep_s", scene["compiled"]["options"]["timestep"], origin("timestep_s"))
        for field in ("integrator", "solver", "iterations", "ls_iterations", "tolerance", "cone", "impratio"):
            add(field, scene["settings"][field], origin(field))
        for field in ("friction", "condim", "solref", "solimp", "margin", "gap"):
            unit = {"friction": "[dimensionless, m, m]", "solref": "[s, ratio]",
                    "margin": "m", "gap": "m"}.get(field, "—")
            source_field = field + "_m" if field in {"margin", "gap"} else field
            add("contact." + field, table[field], origin("contact." + source_field), unit)
    return rows


def parameter_markdown(bundle: Bundle, selection: str) -> str:
    rows = physics_rows(bundle, selection)
    text = ""
    for row in rows:
        value = json.dumps(row["value"], ensure_ascii=False)
        text += (f"**{row['parameter']}** ({row['unit']})  \n"
                 f"Source: {row['source']}\n\n```json\n{value}\n```\n\n")
    return text


def configuration_markdown(bundle: Bundle) -> str:
    return "The saved configuration and evidence.\n\n```yaml\n" + (bundle.path / "resolved_config.yaml").read_text() + "\n```"


def unreliable_frame_ranges(reliable):
    """List every flagged output index, compacting contiguous runs inclusively."""
    indices = np.flatnonzero(~np.asarray(reliable, dtype=bool))
    runs = np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)
    return ", ".join(str(run[0]) if len(run) == 1 else f"{run[0]}–{run[-1]}"
                     for run in runs if len(run)) or "None"


def quality_overview_markdown(arrays):
    lines = ["Output frame indices are **zero-based**; ranges include both endpoints."]
    for layer in ("pose", "velocity"):
        reliable = arrays[f"frame_{layer}_reliable"]
        lines.append(f"**{layer.title()} unreliable frames: {np.count_nonzero(~reliable)} / {len(reliable)}**"
                     f"\n\n{unreliable_frame_ranges(reliable)}")
    return "\n\n".join(lines)


def quality_markdown(report, arrays, frame):
    lines = [f"**Output frame {frame}**"]
    for layer in ("pose", "velocity"):
        reliable = arrays[f"frame_{layer}_reliable"][frame]
        lines.append(f"**{layer.title()} reliability: {'reliable' if reliable else 'unreliable'}**")
    for j, name in enumerate(report["entity_ids"]):
        if not arrays["pose_reliable"][frame, j]:
            lines.append(f"\n`{name}` — pose: reason mask {arrays['pose_reason'][frame, j]}; "
                         f"position {arrays['position_residual_m'][frame, j]:.6g} m; "
                         f"orientation {arrays['orientation_residual_rad'][frame, j]:.6g} rad; "
                         f"limits `{report['thresholds'][name]['pose']}`; "
                         f"{arrays['pose_prediction_mode'][frame]}; frames {arrays['pose_dependency_indices'][frame].tolist()}")
        if not arrays["velocity_reliable"][frame, j]:
            for k in sorted({max(0, frame-1), min(frame, len(arrays['interval_time_s'])-1)}):
                if k < 0 or k >= len(arrays['interval_time_s']):
                    continue
                lines.append(f"\n`{name}` — velocity interval {k} ({k} → {k+1}): "
                             f"reason mask {arrays['interval_velocity_reason'][k, j]}; "
                             f"linear {arrays['linear_velocity_residual_m_s'][k, j]:.6g} m/s; "
                             f"angular {arrays['angular_velocity_residual_rad_s'][k, j]:.6g} rad/s; "
                             f"limits `{report['thresholds'][name]['velocity']}`; "
                             f"{arrays['interval_velocity_prediction_mode'][k]}; "
                             f"frames {arrays['interval_velocity_dependency_indices'][k].tolist()}")
    return "\n\n".join(lines)


def collisions_markdown(report, arrays, frame):
    if report.get("parameters", {}).get("enabled") is False:
        return "Collision checks disabled (`collision_check.enabled=false`). Not evaluated; no collision admission gate."
    rows = ["Every output frame; local convex penetration only. No insertion conclusion."]
    for j, pair in enumerate(report["pairs"]):
        valid = arrays["query_valid"][frame, j]
        status = (f"{arrays['depth_m'][frame, j]*1000:.3f} mm" if valid else "query unavailable")
        if arrays["exceeds"][frame, j]:
            status += " — exceeds tolerance"
        rows.append(f"- `{' / '.join(pair)}`: {status}")
    return "\n\n".join(rows)


class DemoViewer:
    def __init__(self, server, bundle: Bundle, settings: dict):
        import trimesh
        from ..resample import resample

        self.server, self.bundle = server, bundle
        self.lock = threading.RLock()
        self.frames = len(bundle.arrays["time_s"])
        self.part_frames, self.visuals, self.collisions, self.axes, self.coms = [], [], [], [], []
        self.quality_markers = []
        marker_heights = {}
        self.playback_started_at = time.monotonic()
        self.playback_start_time = 0.0
        reference, scene = bundle.reference, bundle.scene  # The scene is empty for a source-only package.
        parts = reference["object_geometry"]["part_order"]
        joints = {name: joint for item in scene.get("interaction_objects", {}).values()
                  for name, joint in item["joints"].items()}
        # A source-only package has no scene.json; the pipeline names its visual meshes by part.
        resources = scene.get("resources") or {name: {"visual": f"meshes/{name}_visual.obj", "collision": []}
                                               for name in parts}
        with np.load(bundle.path / "sampling.npz", allow_pickle=False) as values:
            self.sampling = dict(values)
        server.gui.configure_theme(control_width="large", show_share_button=False)
        server.scene.set_up_direction("+z")
        server.gui.add_markdown("# Human demonstration\nReference playback, not a physical rollout.")
        server.gui.add_markdown(f"**{reference['dataset']}/{reference['profile']}**  \n"
                                f"Demo: `{bundle.manifest.get('demo_id', 'source-only')[:12]}` · "
                                f"Recipe: `{bundle.manifest['input_key'][:12]}`  \n"
                                f"Source window: `{reference['source']['source_frame_range']}`  \n"
                                f"Reference: **{reference['reference_hz']:g} Hz** · "
                                f"Duration: **{reference['duration_s']:.3f} s**")
        with server.gui.add_folder("Playback"):
            self.play = server.gui.add_checkbox("Play", False)
            self.loop = server.gui.add_checkbox("Loop", settings.get("loop", True),
                                               hint="Repeat from the first frame after the last frame.")
            self.frame = server.gui.add_slider("Frame", min=0, max=self.frames - 1, step=1, initial_value=0)
            previous = server.gui.add_button("Previous")
            following = server.gui.add_button("Next")
            self.speed = server.gui.add_number("Speed", settings["playback_speed"], min=.05, max=10., step=.05)
            self.clock = server.gui.add_markdown("")
        with server.gui.add_folder("Display"):
            self.toggles = {key: server.gui.add_checkbox(label, settings[key]) for key, label in (
                ("show_hands", "Hands"), ("show_visual", "Visual meshes"),
                ("show_collision", "Collision geometry"), ("show_table", "Tables and supports"),
                ("show_axes", "Part and joint axes"), ("show_com", "Center of mass"),
                ("show_physics_panel", "Physics panel"))}
        for name in parts:
            prefix = f"/object/{name}"
            self.part_frames.append(server.scene.add_frame(prefix, show_axes=False))
            resource = resources[name]
            mesh = trimesh.load_mesh(bundle.path / resource["visual"], process=False)
            marker_heights[name] = float(np.linalg.norm(mesh.vertices, axis=1).max()) + .04
            self.visuals.append(server.scene.add_mesh_simple(prefix + "/visual", mesh.vertices, mesh.faces,
                                color=(215, 140, 65), side="double"))
            for piece, filename in enumerate(resource["collision"]):
                mesh = trimesh.load_mesh(bundle.path / filename, process=False)
                # Spread consecutive hulls around the hue wheel, across both parts.
                hue = (len(self.collisions) * 0.618033988749895) % 1.0
                color = tuple(round(channel * 255) for channel in hsv_to_rgb(hue, .65, .9))
                self.collisions.append(server.scene.add_mesh_simple(prefix + f"/collision/{piece}",
                    mesh.vertices, mesh.faces, color=color, wireframe=False, opacity=1.0, side="double"))
            if "collision_primitive" in resource:
                primitive = resource["collision_primitive"]
                mesh = trimesh.creation.capsule(radius=primitive["radius_m"], height=2 * primitive["half_length_m"])
                self.collisions.append(server.scene.add_mesh_simple(prefix + "/collision/capsule",
                    mesh.vertices, mesh.faces, position=np.asarray(primitive["pos_m"]),
                    wxyz=np.asarray(primitive["quat_wxyz"]), color=(70, 190, 170), side="double"))
            self.axes.append(server.scene.add_frame(prefix + "/axes", axes_length=.06, axes_radius=.001))
            if scene:
                self.coms.append(server.scene.add_icosphere(prefix + "/com", radius=.004, color=(240, 40, 70),
                position=np.asarray(scene["compiled"]["parts"][name]["com_m"])))
        for name, joint in joints.items():
            origin = np.asarray(joint["origin_m"])
            self.axes.append(server.scene.add_line_segments(f"/object/{joint['child']}/{name}",
                np.array([[origin, origin + .1 * np.asarray(joint["axis"])]]), colors=(210, 30, 210), thickness=.003))
        colors = {"left": (140, 170, 230), "right": (230, 180, 150)}
        self.hands = {side: server.scene.add_mesh_simple(f"/hands/{side}",
            bundle.arrays[f"{side}_vertices_m"][0], bundle.arrays[f"{side}_faces"],
            color=colors[side], side="double") for side in reference["task"]["hand_sides"]}
        self.supports = []
        for name, entity in scene.get("environment", {}).items():
            prefix = f"/environment/{name}"
            self.supports.append(server.scene.add_frame(prefix, show_axes=False,
                position=np.asarray(entity["pos_m"]), wxyz=np.asarray(entity["quat_wxyz"])))
            if entity["shape"] == "box":
                mesh = trimesh.creation.box(extents=entity["size_m"])
            elif entity["shape"] == "cylinder":
                mesh = trimesh.creation.cylinder(radius=entity["radius_m"], height=entity["length_m"], sections=48)
            elif entity["shape"] == "plane":  # The infinite floor, drawn as a 4 m square just below z=0.
                mesh = trimesh.creation.box(extents=[4.0, 4.0, 0.002])
                mesh.apply_translation([0, 0, -0.001])
            else:
                mesh = trimesh.load_mesh(bundle.path / entity["resources"]["visual"], process=False)
            server.scene.add_mesh_simple(prefix + "/visual", mesh.vertices, mesh.faces,
                                         color=(145, 120, 95), side="double")
            if entity["shape"] == "mesh":
                for i, path in enumerate(entity["resources"]["collision"]):
                    mesh = trimesh.load_mesh(bundle.path / path, process=False)
                    self.collisions.append(server.scene.add_mesh_simple(prefix + f"/collision/{i}",
                        mesh.vertices, mesh.faces, color=(90, 180, 220), side="double"))
        self.raw_frames = []
        self.quality_report = json.loads((bundle.path / "quality.json").read_text())
        with np.load(bundle.path / "quality.npz", allow_pickle=False) as values:
            self.quality_arrays = {k: values[k] for k in values.files}
        with server.gui.add_folder("Reference quality"):
            ready = json.loads((bundle.path / "readiness.json").read_text())
            server.gui.add_markdown(f"Task admission: **{'ready' if ready['ready'] else 'not ready'}**\n\n" +
                                    "\n".join(f"- `{r}`" for r in ready["reasons"]))
            server.gui.add_markdown(quality_overview_markdown(self.quality_arrays))
            self.show_quality_markers = server.gui.add_checkbox("Scene quality markers", True,
                hint="Object motion only. Red: pose unreliable. Orange: velocity unreliable.")
            self.show_quality_markers.on_update(lambda _: self.update_quality_markers())
            self.add_quality_markers(marker_heights)
            bad = ~(self.quality_arrays["frame_pose_reliable"] & self.quality_arrays["frame_velocity_reliable"])
            issues = {}
            for i in np.flatnonzero(bad):
                layers = [layer.title() for layer in ("pose", "velocity")
                          if not self.quality_arrays[f"frame_{layer}_reliable"][i]]
                issues[f"{i} ({bundle.arrays['time_s'][i]:.3f} s): {', '.join(layers)}"] = int(i)
            issue_selector = server.gui.add_dropdown("Unreliable frame", list(issues) or ["None"], disabled=not issues)
            go_to_issue = server.gui.add_button("Go to selected frame", disabled=not issues)
            def seek_selected_issue(_):
                self.play.value = False
                self.seek_frame(issues[issue_selector.value])
            go_to_issue.on_click(seek_selected_issue)
            self.quality_panel = server.gui.add_markdown("")
            self.show_raw = server.gui.add_checkbox("Raw object overlay", False,
                hint="Unfiltered object poses resampled for display; native anomalies remain in the quality report.")
            next_issue = server.gui.add_button("Next quality issue", disabled=not bad.any())
            def seek_issue(_):
                indices = np.flatnonzero(bad)
                later = indices[indices > self.frame.value]
                if len(indices):
                    self.play.value = False
                    self.seek_frame(int(later[0] if len(later) else indices[0]))
            next_issue.on_click(seek_issue)
        raw_ref = json.loads((bundle.path / "source_reference.json").read_text())
        with np.load(bundle.path / "source_reference.npz", allow_pickle=False) as data:
            _, self.raw_arrays = resample(raw_ref, {k: data[k] for k in data.files}, reference["reference_hz"])
        raw_names = raw_ref["object_geometry"]["part_order"]
        source_ids = reference["source"]["object_geometry"]["source_ids"]
        for name in parts:
            index = raw_names.index(source_ids[name])
            frame = server.scene.add_frame(f"/raw/{name}", show_axes=False)
            mesh = trimesh.load_mesh(bundle.path / resources[name]["visual"], process=False)
            server.scene.add_mesh_simple(f"/raw/{name}/mesh", mesh.vertices, mesh.faces,
                                         color=(80, 160, 250), opacity=.3, side="double")
            self.raw_frames.append((frame, index))
        self.show_raw.on_update(lambda _: self.update_visibility())
        with server.gui.add_folder("Endpoint supports"):
            support = json.loads((bundle.path / "support.json").read_text())
            server.gui.add_markdown("Fixed scene shared by both endpoints.\n\n```json\n" +
                json.dumps({k: support[k] for k in
                    ("endpoint_frames", "fixed_objects", "endpoint_checks", "unresolved")}, indent=2) + "\n```")
            if support.get("rest_checks_enabled") is False:
                server.gui.add_markdown("Unheld rest checks disabled (`support.rest_checks_enabled=false`). Not evaluated.")
        with server.gui.add_folder("Object collisions"):
            self.collision_report = json.loads((bundle.path / "collisions.json").read_text())
            with np.load(bundle.path / "collisions.npz", allow_pickle=False) as values:
                self.collision_arrays = dict(values)
            self.collision_panel = server.gui.add_markdown("")
            worst_button = server.gui.add_button("Go to worst penetration")
            worst_button.disabled = self.collision_report.get("parameters", {}).get("enabled") is False
            def seek_worst_output(_):
                worst = self.collision_report.get("worst")
                if worst:
                    self.seek_frame(worst["frame_idx"])
            worst_button.on_click(seek_worst_output)
        with server.gui.add_folder("Source diagnostics"):
            show_source = server.gui.add_checkbox("Show source anomalies", False)
            self.source_panel = server.gui.add_markdown("", visible=False)
            show_source.on_update(lambda _: setattr(self.source_panel, "visible", show_source.value))
        self.physics_folder = server.gui.add_folder("Physical parameters")
        with self.physics_folder:
            selector = server.gui.add_dropdown("Inspect", ["Scene", *scene.get("parts", {}), *scene.get("environment", {}), *joints, "Collision"])
            self.parameters = server.gui.add_markdown(parameter_markdown(bundle, "Scene"))
            selector.on_update(lambda _: setattr(self.parameters, "content", parameter_markdown(bundle, selector.value)))
        if scene:  # A source-only package records no configuration history.
            with server.gui.add_folder("Parameter provenance", expand_by_default=False):
                fields = scene["parameter_sources"]["fields"]
                selected = server.gui.add_dropdown("Field", sorted(fields))
                explanation = server.gui.add_markdown("")

                def provenance(_=None):
                    entries = fields[selected.value]
                    explanation.content = "\n\n".join(f"**{item['layer']}** `{item.get('file', '')}`\n\n"
                        f"```json\n{json.dumps(item['value'], ensure_ascii=False)}\n```" for item in entries)

                selected.on_update(provenance)
                provenance()
        with server.gui.add_folder("Configuration and evidence", expand_by_default=False):
            server.gui.add_markdown(configuration_markdown(bundle))
        self.frame.on_update(self.frame_changed)
        self.play.on_update(self.play_changed)
        self.loop.on_update(self.reset_playback_clock)
        self.speed.on_update(self.reset_playback_clock)
        previous.on_click(lambda _: self.seek_frame(max(0, self.frame.value - 1)))
        following.on_click(lambda _: self.seek_frame(min(self.frames - 1, self.frame.value + 1)))
        for toggle in self.toggles.values():
            toggle.on_update(lambda _: self.update_visibility())

        self.update_frame()
        self.update_visibility()

    def reset_camera(self, client):
        center = self.bundle.arrays["part_pos_m"][0].mean(axis=0)
        client.camera.position = center + [.7, -.8, .55]
        client.camera.look_at = center + [0, 0, .12]
        client.camera.up_direction = np.array([0., 0., 1.])

    def add_quality_markers(self, object_heights):
        """Two independent labels per object, positioned in world coordinates."""
        names = self.quality_report["entity_ids"]
        reference = self.bundle.reference
        source_ids = reference["source"]["object_geometry"]["source_ids"]
        targets = [(f"object_{name}", source_ids[name], [names.index(f"object:{source_ids[name]}")],
                    "part_pos_m", i, object_heights[name]) for i, name in enumerate(reference["object_geometry"]["part_order"])]
        for key, label, columns, positions, index, height in targets:
            if not columns:
                continue
            nodes = {}
            for layer, color in (("pose", (235, 55, 65)), ("velocity", (255, 165, 35))):
                path = f"/quality/{key}/{layer}"
                nodes[layer] = self.server.scene.add_frame(path, show_axes=False, visible=False)
                self.server.scene.add_icosphere(path + "/indicator", radius=.006, color=color, subdivisions=1)
                self.server.scene.add_label(path + "/label", f"{layer.title()} unreliable: {label}",
                                            position=(.012, 0, 0), anchor="center-left")
            self.quality_markers.append(dict(columns=columns, positions=positions, index=index, height=height, nodes=nodes))

    def update_quality_markers(self):
        with self.lock, self.server.atomic():
            frame = int(self.frame.value)
            for marker in self.quality_markers:
                anchor = self.bundle.arrays[marker["positions"]][frame, marker["index"]]
                for row, (layer, node) in enumerate(marker["nodes"].items()):
                    node.position = anchor + [0, 0, marker["height"] + row*.04]
                    node.visible = bool(self.show_quality_markers.value and
                                        not self.quality_arrays[f"{layer}_reliable"][frame, marker["columns"]].all())

    def update_frame(self):
        with self.lock, self.server.atomic():
            frame = int(self.frame.value)
            arrays, sampling = self.bundle.arrays, self.sampling
            for index, handle in enumerate(self.part_frames):
                handle.position = arrays["part_pos_m"][frame, index]
                handle.wxyz = arrays["part_quat_wxyz"][frame, index]
            for side, handle in self.hands.items():
                handle.vertices = arrays[f"{side}_vertices_m"][frame]
            source = (f"{sampling['source_frame_left'][frame]} → {sampling['source_frame_right'][frame]}, "
                      f"weight {sampling['source_weight'][frame]:.4f}")
            self.clock.content = (f"Source frame mapping: **{source}**  \n"
                                  f"Source time: **{arrays['source_time_s'][frame]:.4f} s**  \n"
                                  f"Relative time: **{arrays['time_s'][frame]:.4f} s**")
            self.quality_panel.content = quality_markdown(self.quality_report, self.quality_arrays, frame)
            self.update_quality_markers()
            self.collision_panel.content = collisions_markdown(self.collision_report, self.collision_arrays, frame)
            flagged = self.quality_arrays["source_dependency_state"][frame] != 0
            names = self.quality_report["source_audit"]["channels"]
            self.source_panel.content = "Source contributors only; these do not set output reliability.\n\n" + (
                "\n".join(f"- `{names[j]}`" for j in np.flatnonzero(flagged)) or "No flagged source contributors.")
            for handle, index in self.raw_frames:
                handle.position = self.raw_arrays["part_pos_m"][frame, index]
                handle.wxyz = self.raw_arrays["part_quat_wxyz"][frame, index]

    def reset_playback_clock(self, _=None):
        with self.lock:
            self.playback_started_at = time.monotonic()
            self.playback_start_time = float(self.bundle.arrays["time_s"][int(self.frame.value)])

    def play_changed(self, _=None):
        with self.lock:
            if self.play.value and self.frame.value == self.frames - 1:
                self.frame.value = 0
            self.reset_playback_clock()

    def frame_changed(self, event):
        with self.lock:
            # Playback sets the slider programmatically; only manual seeks
            # establish a new time origin.
            if event.client_id is not None:
                self.reset_playback_clock()
            self.update_frame()

    def seek_frame(self, frame):
        with self.lock:
            self.frame.value = frame
            self.reset_playback_clock()

    def update_visibility(self):
        with self.lock, self.server.atomic():
            for name, handles in (("show_hands", self.hands.values()), ("show_visual", self.visuals),
                                  ("show_collision", self.collisions), ("show_axes", self.axes),
                                  ("show_com", self.coms), ("show_table", self.supports)):
                for handle in handles:
                    handle.visible = self.toggles[name].value
            self.physics_folder.visible = self.toggles["show_physics_panel"].value
            for handle, _ in self.raw_frames:
                handle.visible = self.show_raw.value

    def tick(self):
        with self.lock:
            if not self.play.value:
                return
            elapsed = (time.monotonic() - self.playback_started_at) * float(self.speed.value)
            reference_time = self.playback_start_time + elapsed
            times = self.bundle.arrays["time_s"]
            if self.loop.value:
                # Show the last frame for one sample interval. Keep elapsed time
                # across wraps so delayed rendering cannot slow successive loops.
                reference_time %= times[-1] + 1 / self.bundle.reference["reference_hz"]
            # Rendering and scheduler delays may skip display frames, but must
            # never stretch the reference timeline or accumulate playback lag.
            frame = int(np.searchsorted(times, reference_time + 1e-10, side="right")) - 1
            self.frame.value = min(self.frames - 1, max(0, frame))
            if not self.loop.value and reference_time >= times[-1]:
                self.play.value = False


def viewer_demos(config: dict) -> dict:
    """Resolve one demo package or an explicit label-to-path YAML collection."""
    from omegaconf import OmegaConf

    demo, collection = config.get("demo"), config.get("collection")
    if bool(demo) == bool(collection):
        raise ValueError("Provide exactly one of demo or collection")
    if demo:
        return {"Demonstration": Path(demo).expanduser().resolve()}
    path = Path(collection).expanduser().resolve()
    entries = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    if not isinstance(entries, dict) or not entries:
        raise ValueError("Collection must be a nonempty mapping of labels to demo package paths")
    result = {}
    for label, value in entries.items():
        if not isinstance(label, str) or not label.strip() or not isinstance(value, str) or not value.strip():
            raise ValueError("Collection labels and demo package paths must be nonempty strings")
        target = Path(value).expanduser()
        result[label] = (path.parent / target).resolve()
    return result


class DemoBrowser:
    """Replace the active demonstration while keeping one Viser server."""

    def __init__(self, server, demos, settings):
        self.server, self.demos, self.settings = server, demos, settings
        self.lock = threading.RLock()
        self.viewer = None
        self.select(next(iter(demos)))
        server.on_client_connect(self.reset_camera)

    def select(self, label):
        with self.lock:
            # Load before resetting, so an invalid package preserves the current view.
            bundle = load_bundle(self.demos[label])
            if self.viewer is not None:
                self.viewer.play.value = False
            self.server.scene.reset()
            self.server.gui.reset()
            if len(self.demos) > 1:
                selector = self.server.gui.add_dropdown("Sequence", list(self.demos), initial_value=label)
                selector.on_update(lambda _: self.select(selector.value))
            self.viewer = DemoViewer(self.server, bundle, self.settings)
            for client in self.server.get_clients().values():
                self.viewer.reset_camera(client)

    def reset_camera(self, client):
        with self.lock:
            self.viewer.reset_camera(client)

    def tick(self):
        with self.lock:
            self.viewer.tick()


def serve(config: dict) -> None:
    import viser

    demos = viewer_demos(config)
    settings = config["viewer"]
    if not .05 <= settings["playback_speed"] <= 10:
        raise ValueError("Playback speed must be between 0.05 and 10")
    server = viser.ViserServer(host=settings["host"], port=settings["port"])
    try:
        viewer = DemoBrowser(server, demos, settings)
        while True:
            viewer.tick()
            time.sleep(.01)
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()
