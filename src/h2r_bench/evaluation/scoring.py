"""Score immutable physical records; no physics stepping or method imports."""

import json
from pathlib import Path

import h2r_io
import numpy as np
from omegaconf import OmegaConf

from h2r_io.files import sha256, write_json

from ..config import config_directory
from ..robots.model import joint_addresses
from .execution_config import resolve_physics_hz, validate_seeds, validate_training_seed
from .conditions import condition_metadata
from .contacts import FINGER_FORCES, FINGER_FORCES_FILE
from .metrics import contact_metrics, evaluate, pose_valid, prepare_reference, unavailable_contact
from .recording import FLOAT32_CLOCK, FORMAT, physics_time_grid, read_physical
from .specification import HUMAN_REFERENCE, load_spec, prepare_spec
from .task import load_task


class Scorer:
    def __init__(self, spec_path, task_path=None):
        self.path = Path(spec_path).resolve()
        self.task_path, self.spec = load_spec(self.path, task_path)
        _, task = load_task(self.task_path)
        # Ticks are counted on the physics step the specification was prepared for.
        self.task = {**task, "dt_s": self.spec["dt_s"], "end_tick": self.spec["end_tick"]}
        with np.load(self.path / "grid_reference.npz", allow_pickle=False) as data:
            self.reference = {k: data[k] for k in data.files}
        with np.load(self.path / "surface_points.npz", allow_pickle=False) as data:
            self.points = data["points"]
        # Part columns of each object.
        self.objects = [[self.spec["parts"].index(part) for part in item["parts"]] for item in self.spec["objects"]]
        self._prepared_reference = None
        self._kinematics = None
        self.physics_times = {}

    def release_surface_reference(self):
        """Release the expanded surface grid and the kinematic model when a report switches specifications."""
        self._prepared_reference = None
        self._kinematics = None

    def hand_kinematics(self, robot):
        """Hand keypoints and frames at robot joint positions [T,J]: (keypoints, frames).

        Forward kinematics of the task model at the recorded joints; no physics is stepped. keypoints maps a hand
        to world positions [T,K,3]: the wrist measurement frame, then the origins of the specification's bodies;
        empty without keypoints. frames maps a hand to its wrist measurement frame (positions [T,3], rotations
        [T,3,3]) and the correspondence's fingertip points [T,5,3]; empty without a hand correspondence.
        """
        keypoint_binding, human = self.spec.get("keypoints"), self.spec.get("human_hands")
        bodies = (keypoint_binding or {}).get("hands", {})
        tips = (human or {}).get("hands", {})
        if not bodies and not tips:
            return {}, {}
        if self._kinematics is None:
            import mujoco
            from scipy.spatial.transform import Rotation

            try:
                model = mujoco.MjModel.from_xml_path(str(self.task_path / self.task["scene"]))
                address = joint_addresses(model, self.task["semantics"])[0]
                hands = {}
                for side in sorted({*bodies, *tips}):
                    local = np.asarray(self.spec["hands"][side]["wrist_frame_in_body"], dtype=float)
                    hands[side] = {
                        "wrist": model.body(self.spec["hands"][side]["wrist_body"]).id, "offset": local[:3],
                        "rotation": Rotation.from_quat(local[3:], scalar_first=True).as_matrix(),
                        "keypoints": [model.body(name).id for name in bodies[side]] if side in bodies else None,
                        "tips": [model.body(t["body"]).id for t in tips[side]["fingertips"]] if side in tips else None,
                        "tip_points": np.array([t["xyz"] for t in tips[side]["fingertips"]]) if side in tips else None}
            except (ValueError, KeyError) as error:
                # A task model that cannot be read is a scoring failure, never an invalid recording.
                raise RuntimeError(f"Cannot bind the hand keypoints to the task model: {error}") from error
            self._kinematics = (mujoco, model, mujoco.MjData(model), address, hands)
        mujoco, model, data, address, hands = self._kinematics
        t = len(robot)
        keypoints = {side: np.empty((t, 1 + len(h["keypoints"]), 3)) for side, h in hands.items()
                     if h["keypoints"] is not None}
        frames = {side: (np.empty((t, 3)), np.empty((t, 3, 3)), np.empty((t, len(h["tips"]), 3)))
                  for side, h in hands.items() if h["tips"] is not None}
        for i, q in enumerate(robot):
            data.qpos[address] = q
            mujoco.mj_kinematics(model, data)
            for side, h in hands.items():
                frame = data.xmat[h["wrist"]].reshape(3, 3)
                position = data.xpos[h["wrist"]] + frame @ h["offset"]
                if h["keypoints"] is not None:
                    keypoints[side][i, 0] = position
                    keypoints[side][i, 1:] = data.xpos[h["keypoints"]]
                if h["tips"] is not None:
                    frames[side][0][i], frames[side][1][i] = position, frame @ h["rotation"]
                    frames[side][2][i] = data.xpos[h["tips"]] + np.einsum(
                        "kij,kj->ki", data.xmat[h["tips"]].reshape(-1, 3, 3), h["tip_points"])
        return keypoints, frames

    def run_metadata(self, run_path):
        path = Path(run_path) / "run.json"
        if not path.is_file():
            return {}, "missing_run"
        try:
            run = json.loads(path.read_text())
            if not isinstance(run, dict) or run.get("format") != FORMAT or run.get("task_id") != self.spec["task_id"]:
                raise ValueError("Run/task identity mismatch")
            if run.get("dt_s") != self.spec["dt_s"]:
                raise ValueError("Run and metric specification use different physics steps")
            if type(run.get("record_stride_ticks")) is not int or run["record_stride_ticks"] < 1:
                raise ValueError("Run has no valid recording grid")
            seeds = run["seeds"]
            validate_seeds(seeds)
            validate_training_seed(run.get("training_seed"))
            condition_metadata(run)
            clock = run.get("physics_time_clock")
            if clock not in {None, FLOAT32_CLOCK} or (
                    clock is not None and run.get("simulator") != "mjwarp"):
                raise ValueError("Unsupported backend physics time clock")
            if "num_trajectories" in run and (type(run["num_trajectories"]) is not int
                                               or run["num_trajectories"] != len(seeds)):
                raise ValueError("Run trajectory count differs from seed list")
            return run, None
        except (ValueError, KeyError, TypeError) as error:
            return {}, str(error)

    def contact(self, directory, run, complete):
        """CCR and coverage from the per-finger force trace on the physics clock; (metrics, details).

        Only a complete, valid trace of a complete rollout is scored. Failures of the trace leave
        these metrics empty with a reason; the other metrics keep their own validity.
        """
        config, binding = self.spec["parameters"]["contact"], self.spec["contact"]
        if binding is None:
            return unavailable_contact("unavailable", "robot_without_finger_regions"), None
        regions = [region["name"] for region in binding["regions"]]
        details = {"force_on_n": config["force_on_n"], "force_off_n": config["force_off_n"],
                   "min_duration_frames": config["min_duration_frames"],
                   "durations_ms": config["durations_ms"], "dt_s": self.spec["dt_s"], "regions": regions,
                   "target_bodies": binding["target_bodies"], "trace": FINGER_FORCES_FILE}
        path = Path(directory) / FINGER_FORCES_FILE
        if not path.is_file():
            # Self-reported (method-sim) rollouts have no force trace.
            return unavailable_contact("unavailable", "missing_trace"), {**details, "status": "missing_trace"}
        try:
            recorded = run.get("finger_contact_forces") or {}
            if (recorded.get("format") != FINGER_FORCES or recorded.get("regions") != binding["regions"]
                    or recorded.get("target_bodies") != binding["target_bodies"]
                    or recorded.get("dt_s") != self.spec["dt_s"]):
                raise ValueError("Recorded finger regions, targets or physics step differ from the specification")
            with np.load(path, allow_pickle=False) as data:
                trace = {key: data[key] for key in data.files}
            if (trace["regions"].tolist() != regions or trace["target_bodies"].tolist() != binding["target_bodies"]
                    or float(trace["dt_s"]) != self.spec["dt_s"]):
                raise ValueError("Trace regions, targets or physics step differ from the specification")
            if str(trace["error"]):
                raise ValueError(f"Recording stopped: {trace['error']}")
            ticks, forces = trace["solve_tick"], trace["normal_force_n"]
            n = len(ticks) if ticks.ndim == 1 else -1
            if (n < 0 or not np.issubdtype(ticks.dtype, np.integer) or not np.array_equal(ticks, np.arange(n))
                    or forces.shape != (n, len(regions))):
                raise ValueError("Trace solve ticks must be 0, 1, … with one force per finger")
            if not np.isfinite(forces).all() or (forces < 0).any():
                raise ValueError("Trace forces must be finite and nonnegative")
        except (ValueError, KeyError, TypeError, OSError) as error:
            return unavailable_contact("invalid_trace", str(error)), {**details, "status": "invalid_trace"}
        details["n_intervals"] = n
        if not complete:
            # Early termination stays a failure in SR and AUC; a full-trajectory rate needs the full interval.
            return (unavailable_contact("incomplete_or_invalid", "incomplete_rollout", n_intervals=n),
                    {**details, "status": "incomplete_rollout"})
        if n != self.spec["end_tick"]:
            return (unavailable_contact("invalid_trace", "trace_does_not_cover_the_task", n_intervals=n),
                    {**details, "status": "invalid_trace"})
        scores, result = contact_metrics(forces, self.spec["dt_s"], config, regions, self.spec["stride_ticks"],
                                         binding["target_weight_n"])
        status = "valid" if scores["contact_coverage_pct"]["value"] else "no_contact"
        return scores, {**details, **result, "status": status}

    def episode(self, run_path, seed, *, run=None, run_error=None):
        if self._prepared_reference is None:
            self._prepared_reference = prepare_reference(
                self.reference["poses"], self.reference["joints"], self.points, config=self.spec["parameters"])
        try:
            return self._episode(run_path, seed, run=run, run_error=run_error)
        except (ValueError, TypeError, KeyError, OSError, FloatingPointError) as error:
            # Unlocatable corruption has no trustworthy frames. Retain the task
            # and full denominator, with an explicit error rather than dropping it.
            return self._episode(run_path, seed, run={}, run_error=f"invalid_recording:{error}")

    def _episode(self, run_path, seed, *, run=None, run_error=None):
        if run is None:
            run, run_error = self.run_metadata(run_path)
        directory = Path(run_path) / f"seed-{seed}"
        raw, result, issues, source = {}, None, [], "unavailable"
        if run_error:
            issues.append(run_error)
        elif seed not in run["seeds"]:
            issues.append("missing_seed")
        else:
            try:
                raw, source = read_physical(directory)
                result = run.get("episodes", {}).get(f"seed-{seed}")
                if (directory / "result.json").is_file():
                    saved = json.loads((directory / "result.json").read_text())
                    if result is not None and saved != result:
                        raise ValueError("Run and episode results disagree")
                    result = saved
                if result is not None and not isinstance(result, dict):
                    raise ValueError("Invalid episode result")
            except (ValueError, OSError, KeyError, TypeError) as error:
                raw = {}
                issues.append(str(error))
        spec, task = self.spec, self.task
        # A missing or invalid run has no recording grid; the metric grid is then the least it owed.
        stride = run.get("record_stride_ticks", spec["stride_ticks"])
        expected_ticks = np.arange(0, task["end_tick"] + 1, stride)
        if spec["stride_ticks"] % stride:
            issues.append("metric_grid_not_recorded")
        ticks = np.asarray(raw.get("tick", []))
        count = len(ticks) if ticks.ndim else 0
        physical_valid = np.ones(count, dtype=bool)
        trustworthy = (ticks.shape == (count,) and (count == 0 or (
            np.issubdtype(ticks.dtype, np.integer) and (ticks >= 0).all()
            and (ticks <= task["end_tick"]).all() and (np.diff(ticks) > 0).all())))
        if not trustworthy:
            issues.append("invalid_tick_order_or_range")
            raw, ticks, count, physical_valid = {}, np.array([], dtype=int), 0, np.zeros(0, dtype=bool)

        def field(name, width):
            try:
                value = np.asarray(raw.get(name, np.full((count, width), np.nan)), dtype=float)
            except (ValueError, TypeError):
                value = np.array([])
            if value.shape != (count, width):
                issues.append(f"invalid_shape:{name}")
                return np.full((count, width), np.nan)
            return value

        physics_time = np.asarray(raw.get("physics_time_s", np.full(count, np.nan)), dtype=float)
        if physics_time.shape != (count,):
            physical_valid[:] = False
            issues.append("invalid_shape:physics_time_s")
        else:
            clock = run.get("physics_time_clock")
            if clock not in self.physics_times:
                self.physics_times[clock] = physics_time_grid(task, clock)
            expected_time = self.physics_times[clock][ticks.astype(np.int64, copy=False)]
            physical_valid &= np.isfinite(physics_time) & (
                np.abs(physics_time - expected_time) <= 1e-4 + 1e-5 * expected_time)
        clock_valid = physical_valid.copy()
        layout = h2r_io.joint_layout(task["semantics"])
        robot = field("robot_q", sum(q.stop - q.start for q, _ in layout.values()))
        joint = field("object_q", len(spec["joint_names"]))
        physical_valid &= np.isfinite(robot).all(axis=1) & np.isfinite(joint).all(axis=1)
        poses = np.stack([field(f"object_{part}_pose", 7) for part in spec["parts"]], axis=1)
        object_valid = pose_valid(poses, spec["parameters"]["validation"]["quaternion_norm_atol"])
        physical_valid &= object_valid.all(axis=1)
        endpoint = bool(np.array_equal(ticks, expected_ticks))
        result_complete = bool(result and result.get("reason") == "target_end" and result.get("complete") is True)
        if result and result.get("last_recorded_tick") != (int(ticks[-1]) if count else None):
            issues.append("result_last_tick_disagrees")
        complete = bool(endpoint and result_complete and physical_valid.all() and not issues)
        grid = self.reference["tick"]
        n = len(grid)
        lookup = {int(tick): i for i, tick in enumerate(ticks)}
        indices = np.array([lookup.get(int(tick), -1) for tick in grid])
        present = indices >= 0

        def sample(value):
            output = np.full((n, *value.shape[1:]), np.nan)
            output[present] = value[indices[present]]
            return output

        # Missing/bad physical clock invalidates a frame, not its neighbours.
        poses[~clock_valid] = np.nan
        wrists, fingers, wrist_source = {}, {}, {}
        for side, hand in spec["hands"].items():
            fingers[side] = sample(robot[:, [layout[x][0].start for x in hand["fingers"]["joints"]]])
            key = f"wrist_{side}_pose_wxyz"
            wrists[side] = None
            if key in raw:
                if run.get("hands") == spec["hands"]:
                    wrists[side] = sample(field(key, 7))
                    wrist_source[side] = "recorded_pose"
                else:
                    wrist_source[side] = "unverified_recorded_frame"
        # Only a complete record has every joint position of the metric grid.
        keypoints, hand_frames = self.hand_kinematics(sample(robot)) if complete else ({}, {})
        human = {side: {"robot": hand_frames.get(side), "mano_axes": hand["mano_axes_in_wrist_frame"],
                        "reference": tuple(self.reference[f"human_{side}_{name}"] for name in HUMAN_REFERENCE)}
                 for side, hand in (spec.get("human_hands") or {}).get("hands", {}).items()}
        report, frames = evaluate(sample(poses), self.reference["poses"], sample(joint), self.reference["joints"],
                                  self.points, dt=1 / spec["parameters"]["eval_hz"], config=spec["parameters"],
                                  complete=complete, wrists=wrists, fingers=fingers, keypoints=keypoints, human=human,
                                  prepared_reference=self._prepared_reference, objects=self.objects)
        contact, contact_details = self.contact(directory, run, complete)
        report["metrics"].update(contact)
        report["contact"] = contact_details
        first = report["first_violation"]
        if first is not None:
            first["tick"] = int(grid[first["frame"]])
            first["time_s"] = float(self.reference["time_s"][first["frame"]])
            if first["kind"] == "surface_position":
                first["name"] = spec["objects"][first["column"]]["name"]
            else:
                first["name"] = (spec["joint_names"] if first["kind"] == "joint" else spec["parts"])[first["column"]]
        maxima = {}
        for key in ("position_error_m", "orientation_error_rad", "joint_error_rad", "part_surface_error_m",
                    "object_surface_error_m"):
            a = frames[key]
            maxima[key] = [float(x) if np.isfinite(x) else None for x in a.max(axis=0)] if a.shape[1] else []
        surface_max = frames["surface_error_m"].max()
        maxima["surface_error_m"] = float(surface_max) if np.isfinite(surface_max) else None
        report.update(seed=seed, training_seed=run.get("training_seed"),
                      task_id=spec["task_id"], spec_id=spec["spec_id"], protocol_id=spec["protocol_id"],
                      robot_name=spec["robot_name"], robot_id=spec["robot_id"],
                      dataset=spec["reference"]["dataset"], reference=spec["reference"],
                      evaluation_simulator=run.get("simulator"), binding=run.get("binding"),
                      rollout_path=str(directory.resolve()), spec_path=str(self.path),
                      rollout_complete=result_complete, recording_errors=issues,
                      termination_reason=(result or {}).get("reason"),
                      failure_detail=(result or {}).get("detail"),
                      initialization_collision=(result or {}).get("initialization_collision"),
                      failure_reason=("invalid_recording" if issues else None if complete else
                                      "invalid_or_incomplete_recording" if result_complete else
                                      (result or {}).get("reason", "missing_result")),
                      n_physics_frames=count, n_expected_physics_frames=len(expected_ticks),
                      physical_frame_coverage=float(physical_valid.sum() / len(expected_ticks)),
                      auc_frame_coverage=report["auc_valid_frames"] / n, wrist_pose_source=wrist_source,
                      metric_binding=("predeclared" if run.get("metric_spec_id") == spec["spec_id"]
                                      else "rescored" if run.get("metric_spec_id") else "posthoc"),
                      recorded_metric_spec_id=run.get("metric_spec_id"),
                      maximum_errors=maxima, source=source,
                      input_files={p.name: sha256(p) for p in directory.glob("*") if p.is_file()})
        frames.update(tick=grid, time_s=self.reference["time_s"])
        return report, frames


def code_hashes():
    return {name: sha256(Path(__file__).parent / name) for name in
            ("metrics.py", "specification.py", "scoring.py", "recording.py", "aggregate.py")}


def score_run(run_path, spec_path, output, *, task_path=None, seeds=None):
    scorer = Scorer(spec_path, task_path)
    run, error = scorer.run_metadata(run_path)
    seeds = run.get("seeds", []) if seeds is None else list(seeds)
    validate_seeds(seeds)
    output = Path(output).resolve()
    if output.is_relative_to(Path(run_path).resolve()) or output.is_relative_to(scorer.task_path) or output.is_relative_to(scorer.path):
        raise ValueError("Scores must be outside their inputs")
    output.mkdir(parents=True, exist_ok=False)
    reports = []
    for seed in seeds:
        report, frames = scorer.episode(run_path, seed, run=run, run_error=error)
        target = output / f"seed-{seed}"
        target.mkdir()
        write_json(target / "metrics.json", report)
        np.savez_compressed(target / "frame_metrics.npz", **frames)
        reports.append(report)
    write_json(output / "score_manifest.json", {"format": "h2r-scores-v1", "spec_id": scorer.spec["spec_id"],
               "task_id": scorer.spec["task_id"], "run_path": str(Path(run_path).resolve()),
               "seeds": seeds, "training_seed": run.get("training_seed"),
               "num_trajectories": len(seeds), "code_hashes": code_hashes(),
               "run_sha256": sha256(Path(run_path) / "run.json") if (Path(run_path) / "run.json").is_file() else None})
    return reports


def main(arguments):
    from ..hydra_cli import run_hydra
    from .layout import resolve_output

    def run(cfg):
        value = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
        if set(value) != {"task", "output", "batch", "name", "physics_hz", "metrics"}:
            raise ValueError("Unknown prepare-metrics configuration field")
        rate = resolve_physics_hz(value["physics_hz"])
        output = resolve_output(value["output"], value["batch"], "inputs/metric-specs", value["name"])
        print(prepare_spec(value["task"], output, value["metrics"], physics_hz=rate))

    run_hydra("prepare-metrics", config_directory() / "evaluation", "prepare_metrics", run, arguments)
