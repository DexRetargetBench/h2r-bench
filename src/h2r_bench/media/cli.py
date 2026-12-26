"""Commands export-task-media and export-leaderboard-media."""

import argparse
from multiprocessing import Pool
import os
from pathlib import Path


def _task_scene(job):
    from h2r_io.suite import load_suite
    from .task_scene import export_task_scene, scene_name

    suite_path, case_id, output, framing, size = job
    suite = load_suite(suite_path)
    case = next(case for case in suite.cases if case.case_id == case_id)
    meta = export_task_scene(case, suite, Path(output) / "scenes" / scene_name(case), framing, size)
    return (f"{scene_name(case)}: {meta['length']} frames, camera at {meta['camera']['distance']:.2f} m "
            f"(evaluation {meta['studio']['distance']:.2f} m)")


def _web3d_scene(job):
    from .web3d import export_scene

    directory, out = job
    return export_scene(Path(directory), Path(out))


def export_task_media(suite_path, output, *, cases=(), datasets=(), framing="close", size=None, workers=8):
    """Task scenes (output/scenes) and their 3D copies for the project page (output/web3d)."""
    from h2r_io.suite import load_suite
    from .task_scene import scene_name
    from .web3d import STYLE, export_mano

    suite = load_suite(suite_path)
    scenes = {}  # One per demo: the cases of several robots show the same scene.
    for case in suite.cases:
        if (not cases or case.case_id in cases) and (not datasets or case.dataset in datasets):
            scenes.setdefault(scene_name(case), case)
    chosen = list(scenes.values())
    if not chosen:
        raise ValueError("No matching suite case")
    output = Path(output).resolve()
    web3d = output / "web3d"
    web3d.mkdir(parents=True, exist_ok=True)
    with Pool(min(workers, len(chosen))) as pool:
        for line in pool.imap(_task_scene, [(str(Path(suite_path).resolve()), case.case_id, str(output), framing, size)
                                            for case in chosen]):
            print(line, flush=True)
        # The hand stencil is shared by every scene in the output, not only those exported now.
        every = sorted(p for p in (output / "scenes").iterdir() if (p / "scene.npz").is_file())
        print(export_mano(web3d, every, STYLE["hand_subdivision"]), flush=True)
        names = {scene_name(case) for case in chosen}
        for line in pool.imap(_web3d_scene, [(str(p), str(web3d)) for p in every if p.name in names]):
            print(line, flush=True)


def size_argument(text):
    width, height = (int(value) for value in text.split("x"))
    return [width, height]


def main(command, arguments):
    os.environ.setdefault("MUJOCO_GL", "egl")
    # Each worker runs NumPy's own threads too; keep them few when many workers run at once.
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    parser = argparse.ArgumentParser(prog=f"h2r-bench {command}")
    if command == "export-task-media":
        parser.description = ("Export the display scenes of a suite's tasks (scenes/) and their copies for the "
                              "project page's 3D viewer (web3d/)")
        parser.add_argument("--suite", type=Path, required=True)
        parser.add_argument("--output", type=Path, required=True)
        parser.add_argument("--case", action="append", default=[], help="case_id; repeatable")
        parser.add_argument("--dataset", action="append", default=[], help="Only these datasets; repeatable")
        parser.add_argument("--framing", choices=("close", "evaluation"), default="close",
                            help="close: as near as the action allows; evaluation: the evaluation videos' camera")
        parser.add_argument("--size", type=size_argument, metavar="WxH",
                            help="Frame size instead of the evaluation videos' 1280x720; refits the close camera")
        parser.add_argument("--workers", type=int, default=8)
        args = parser.parse_args(arguments)
        export_task_media(args.suite, args.output, cases=args.case, datasets=args.dataset, framing=args.framing,
                          size=args.size, workers=args.workers)
    elif command == "export-leaderboard-media":
        parser.description = ("Select the shown seed of every cell of a frozen leaderboard release and export its "
                              "rollout media for the project page")
        parser.add_argument("--release", type=Path, required=True, help="Frozen release directory")
        parser.add_argument("--suite", type=Path, required=True, help="The release's suite")
        parser.add_argument("--tasks", type=Path, required=True, help="Output of export-task-media for this suite")
        parser.add_argument("--output", type=Path, required=True)
        parser.add_argument("--method", action="append", default=[], help="Only these methods; repeatable")
        parser.add_argument("--mode", default="sim")
        parser.add_argument("--workers", type=int, default=4, help="Videos rendered at the same time")
        parser.add_argument("--check", action="store_true",
                            help="Check the media in --output against the release instead of writing them")
        parser.add_argument("--samples", type=int, default=3, help="With --check: videos rendered again")
        parser.add_argument("--min-psnr", type=float, default=35.0, help="With --check: least mean PSNR in dB")
        args = parser.parse_args(arguments)
        from .leaderboard_media import check_leaderboard_media, export_leaderboard_media

        if args.check:
            problems = check_leaderboard_media(args.release, args.suite, args.tasks, args.output,
                                               samples=args.samples, min_psnr=args.min_psnr, workers=args.workers)
            print("\n".join(problems) if problems else "All media match the release.")
            raise SystemExit(1 if problems else 0)
        export_leaderboard_media(args.release, args.suite, args.tasks, args.output, methods=args.method,
                                 mode=args.mode, workers=args.workers)
    else:
        raise ValueError(f"Unknown command {command}")
