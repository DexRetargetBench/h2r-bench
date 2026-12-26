"""Rollout media of a frozen leaderboard release: one shown seed per cell (selection.py), its video and 3D track.

Output:

    <output>/robots/<robot>/robot.json, robot.bin.gz       the robot asset shared by every track (rollout3d.py)
    <output>/<method>/manifest.json                        every case of the method: selection, files, hashes
    <output>/<method>/<dataset>/<sequence>/
        video.mp4, poster.jpg                              the evaluation video of the shown seed, its first frame
        track.json, track.bin.gz                           the shown seed for the 3D viewer
        media.json                                         this case's manifest record

Videos are the evaluation videos (MuJoCo, human hand and object references on) seen from the camera of the task's
own video, which the task scene records. A seed rejected before its first frame has neither video nor track.
A case whose media.json already holds the same seed of the same run, rendered with the same video settings, is
kept, so an interrupted export resumes.
"""

import hashlib
import json
from multiprocessing import Pool
from pathlib import Path
import shutil
import subprocess

from h2r_io.files import read_json, sha256, write_json
from h2r_io.suite import load_suite
from ..evaluation.layout import bench_source, utc_now
from ..evaluation.release import is_frozen
from ..evaluation.visualization.video_config import resolve_video_config
from .selection import METRIC, RULE, select
from .task_scene import scene_name

FORMAT = "h2r-rollout-media-v1"
MANIFEST = "manifest.json"
CAMERA_KEYS = ("lookat", "distance", "azimuth", "elevation")


def task_scenes(tasks, suite):
    """case_id -> task scene directory, checked against the suite's demos.

    A scene shows the demonstration without a robot, so the cases of one demo share it.
    """
    scenes = {}
    for case in suite.cases:
        directory = Path(tasks) / "scenes" / scene_name(case)
        if (directory / "scene.json").is_file():
            demo_id = read_json(case.task / "task.json")["demo"]["demo_id"]
            if read_json(directory / "scene.json")["demo_id"] != demo_id:
                raise ValueError(f"Task scene {directory} is of another demo than {case.case_id}")
            scenes[case.case_id] = directory
    return scenes


def video_config(scene):
    """The evaluation video settings with the camera of the task's own video."""
    camera = json.loads((Path(scene) / "scene.json").read_text())["camera"]
    return resolve_video_config({"camera": {key: camera[key] for key in CAMERA_KEYS}})


def config_sha256(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def render_video(row, task_path, scene, target):
    """Render the shown seed into target/video.mp4 and poster.jpg; returns the record of the video."""
    from ..evaluation.visualization.video import render_videos

    config = video_config(scene)
    work = target / "render"
    shutil.rmtree(work, ignore_errors=True)
    render_videos(row["run"], config, task_path, [row["seed"]], work)
    produced = work / f"seed-{row['seed']}" / "video.mp4"
    record = {"config_sha256": config_sha256(config)}
    if produced.is_file():
        shutil.move(produced, target / "video.mp4")
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(target / "video.mp4"), "-frames:v", "1",
                        "-q:v", "3", str(target / "poster.jpg")], check=True)
        episode = json.loads((work / "video.json").read_text())["episodes"][f"seed-{row['seed']}"]
        record.update(file="video.mp4", sha256=sha256(target / "video.mp4"), poster="poster.jpg",
                      recorded_frames=len(episode["physical_ticks"]), encoded_frames=episode["encoded_frames"],
                      end_time_s=episode["physical_time_s"][-1], camera=episode["camera"])
    else:
        record.update(file=None)
    shutil.rmtree(work)
    return record


def export_case(job):
    """The media of one cell; returns its record (also written to media.json)."""
    from .rollout3d import export_track

    row, task_path, scene, target, robot_identity = job
    target = Path(target)
    record_path = target / "media.json"
    if record_path.is_file():
        previous = json.loads(record_path.read_text())
        same = (previous["seed"], previous["run_sha256"], previous["video"]["config_sha256"])
        if same == (row["seed"], row["run_sha256"], config_sha256(video_config(Path(scene)))):
            return previous
    target.mkdir(parents=True, exist_ok=True)
    record = {key: value for key, value in row.items() if key != "run"}
    record["video"] = render_video(row, task_path, Path(scene), target)
    if record["video"]["file"]:
        track = export_track(row["run"], row["seed"], task_path, scene, target, robot_identity)
        record["track"] = {"file": "track.json", "data": "track.bin.gz", "sha256": sha256(target / "track.json"),
                           "data_sha256": sha256(target / "track.bin.gz"), "frames": track["frames"],
                           "max_error_mm": track["max_error_mm"], "end": track["end"],
                           "shown_at_joint_limit": track["shown_at_joint_limit"],
                           "physical_sha256": track["source"]["physical_sha256"]}
    else:  # a seed rejected before its first frame has nothing to show
        record["track"] = None
    write_json(record_path, record)
    return record


def export_leaderboard_media(release, suite_path, tasks, output, *, methods=(), mode="sim", workers=4):
    """Select the shown seeds of a frozen release and write their media and one manifest per method."""
    from .rollout3d import export_robot

    if not is_frozen(release):
        raise ValueError(f"Release is not frozen: {release}")
    path, spec, rows = select(release, methods=methods, mode=mode)
    if not rows:
        raise ValueError("No filled cell of the release matches")
    suite = load_suite(suite_path)
    if suite.suite_id != spec["suite"]["suite_id"]:
        raise ValueError("The suite is not the release's suite")
    cases = {case.case_id: case for case in suite.cases}
    scenes = task_scenes(tasks, suite)
    missing = sorted({row["case_id"] for row in rows} - set(scenes))
    if missing:
        raise ValueError(f"No task scene of {len(missing)} cases (export-task-media first): {missing[:3]}")
    output = Path(output).resolve()
    robot = spec["robot_name"]
    identity, line = export_robot(rows[0]["run"], cases[rows[0]["case_id"]].task, output / "robots" / robot)
    print(line, flush=True)
    jobs = []
    for row in rows:
        case = cases[row["case_id"]]
        row.update(dataset=case.dataset, sequence=case.profile, directory=f"{case.dataset}/{case.profile}")
        jobs.append((row, str(case.task), str(scenes[row["case_id"]]),
                     str(output / row["method"] / case.dataset / case.profile), identity))
    references = resolve_video_config()["references"]
    records = []
    with Pool(min(workers, len(jobs))) as pool:
        for record in pool.imap(export_case, jobs):
            records.append(record)
            video = record["video"]
            print(f"{record['method']} {record['directory']}: seed {record['seed']}, "
                  f"AUC10-All {record[METRIC][str(record['seed'])] or 0:.1f}; "
                  + (f"{video['recorded_frames']} frames, track error {record['track']['max_error_mm']} mm"
                     if video["file"] else "no recorded frame"), flush=True)
    for method in sorted({record["method"] for record in records}):
        write_json(output / method / MANIFEST, {
            "format": FORMAT, "created_at": utc_now().isoformat(), "bench": bench_source(),
            "release": spec["name"], "suite": {"name": spec["suite"]["name"], "suite_id": spec["suite"]["suite_id"]},
            "method": method, "evaluation_mode": mode, "robot": {"name": robot, "identity": identity},
            "selection": {"rule": RULE, "metric": METRIC},
            # The colours of the videos' reference layers, which the 3D viewer gives the same layers.
            "references": {key: references[key]["rgba"] for key in ("object", "human_hand")},
            "cases": [record for record in records if record["method"] == method]})
    return output


def video_psnr(a, b):
    """Mean PSNR (dB) between two videos of the same size, frame by frame."""
    result = subprocess.run(["ffmpeg", "-nostdin", "-v", "info", "-i", str(a), "-i", str(b), "-lavfi", "psnr",
                             "-f", "null", "-"], capture_output=True, text=True, check=True)
    line = [line for line in result.stderr.splitlines() if "PSNR" in line and "average:" in line][-1]
    value = line.split("average:")[1].split()[0]
    return float("inf") if value == "inf" else float(value)


def _check_track(job):
    from .rollout3d import export_track

    record, run, task_path, scene, submitted, work, identity = job
    export_track(run, record["seed"], task_path, scene, work, identity)
    return all((Path(work) / name).read_bytes() == (Path(submitted) / name).read_bytes()
               for name in ("track.json", "track.bin.gz"))


def check_leaderboard_media(release, suite_path, tasks, submitted, *, samples=3, min_psnr=35.0, workers=4):
    """Check submitted media against the release they claim to show; returns the list of problems.

    The selection, the source rollouts and the video settings are compared by hash; every 3D track is exported
    again and must be identical; `samples` videos (chosen from the release name, so the choice is repeatable)
    are rendered again and must reach a mean PSNR of min_psnr against the submitted ones.
    """
    import random
    import tempfile

    from .rollout3d import robot_geoms, robot_identity, display_scene
    from ..evaluation.recording import Recording

    path, spec, rows = select(release)
    suite = load_suite(suite_path)
    if suite.suite_id != spec["suite"]["suite_id"]:
        raise ValueError("The suite is not the release's suite")
    cases = {case.case_id: case for case in suite.cases}
    scenes = task_scenes(tasks, suite)
    submitted = Path(submitted).resolve()
    problems, tracks, videos = [], [], []
    for method in sorted({row["method"] for row in rows}):
        manifest_path = submitted / method / MANIFEST
        if not manifest_path.is_file():
            problems.append(f"{method}: no {MANIFEST}")
            continue
        manifest = json.loads(manifest_path.read_text())
        if (manifest["release"], manifest["suite"]["suite_id"]) != (spec["name"], spec["suite"]["suite_id"]):
            problems.append(f"{method}: the manifest is of another release or suite")
        records = {record["case_id"]: record for record in manifest["cases"]}
        for row in (row for row in rows if row["method"] == method):
            case, record = cases[row["case_id"]], records.get(row["case_id"])
            label = f"{method} {case.dataset}/{case.profile}"
            if record is None:
                problems.append(f"{label}: missing")
                continue
            if (record["seed"], record["run_sha256"]) != (row["seed"], row["run_sha256"]):
                problems.append(f"{label}: shows seed {record['seed']}, the rule gives {row['seed']} (or another run)")
                continue
            directory = submitted / method / record["directory"]
            if record["video"]["config_sha256"] != config_sha256(video_config(scenes[row["case_id"]])):
                problems.append(f"{label}: video settings differ from the bench's")
            physical = Path(row["run"]) / f"seed-{row['seed']}" / "physical.npz"
            if record["video"]["file"]:
                if sha256(directory / "video.mp4") != record["video"]["sha256"]:
                    problems.append(f"{label}: video.mp4 differs from its manifest record")
                if record["track"]["physical_sha256"] != sha256(physical):
                    problems.append(f"{label}: the track is of another recording")
                videos.append((label, row, case, directory))
                tracks.append((label, record, row["run"], str(case.task), str(scenes[row["case_id"]]),
                               str(directory)))
            elif physical.is_file() and len(Recording(row["run"], case.task).load_seed(row["seed"])[0]["tick"]):
                problems.append(f"{label}: no video of a seed with recorded frames")
    if tracks:
        model_source = Recording(tracks[0][2], tracks[0][3])
        model = display_scene(model_source).model
        identity = robot_identity(model, *robot_geoms(model, model_source.task))
        with tempfile.TemporaryDirectory() as work, Pool(min(workers, len(tracks))) as pool:
            jobs = [(record, run, task, scene, directory, f"{work}/{i}", identity)
                    for i, (_, record, run, task, scene, directory) in enumerate(tracks)]
            for (label, *_), same in zip(tracks, pool.imap(_check_track, jobs)):
                if not same:
                    problems.append(f"{label}: the 3D track differs from one exported again")
    for label, row, case, directory in random.Random(spec["name"]).sample(videos, min(samples, len(videos))):
        with tempfile.TemporaryDirectory() as work:
            render_video(row, str(case.task), scenes[row["case_id"]], Path(work))
            psnr = video_psnr(Path(work) / "video.mp4", directory / "video.mp4")
        print(f"{label}: rendered again, PSNR {psnr:.1f} dB", flush=True)
        if psnr < min_psnr:
            problems.append(f"{label}: the video differs from one rendered again ({psnr:.1f} dB < {min_psnr} dB)")
    return problems
