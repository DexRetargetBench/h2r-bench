"""Small command-line entry points for implemented benchmark operations."""

import argparse
from pathlib import Path
import sys

from .evaluation.conditions import BATCH_MODES, DEFAULT_MODES


def evaluation_output(parser, directory):
    destination = parser.add_mutually_exclusive_group(required=True)
    destination.add_argument("--output", type=Path, help="Explicit output directory")
    destination.add_argument("--batch", type=Path, help="Existing evaluation batch directory")
    parser.add_argument("--name", help="Output name within the batch (default: Pacific timestamp)")
    parser.set_defaults(output_directory=directory)


# Commands that parse their own arguments (Hydra or a dedicated parser): command -> module with main().
DELEGATED = {
    "download-data": "data.download",
    "export-hand-motions": "preprocess.hand_motion.export",
    "render-evaluation-video": "evaluation.visualization.video_cli",
    "evaluate-server": "evaluation.cli",
    "prepare-metrics": "evaluation.scoring",
    "prepare-robot": "robots.model",
    "prepare-suite": "suite",
    "time-stage": "evaluation.resources",
}
# The same, for modules whose main() serves several commands and takes the command name first.
DELEGATED_BY_NAME = {
    "preprocess-human-demo": "preprocess.cli", "view-human-demo": "preprocess.cli",
    "download-arctic-rgb": "preprocess.visualization.arctic_rgb",
    "prepare-arctic-rgb": "preprocess.visualization.arctic_rgb",
    "view-arctic-rgb": "preprocess.visualization.arctic_rgb",
}


def main():
    from importlib import import_module

    command = sys.argv[1] if len(sys.argv) > 1 else None
    if command in DELEGATED:
        return import_module(f"{__package__}.{DELEGATED[command]}").main(sys.argv[2:])
    if command in DELEGATED_BY_NAME:
        return import_module(f"{__package__}.{DELEGATED_BY_NAME[command]}").main(command, sys.argv[2:])
    parser = argparse.ArgumentParser(prog="h2r-bench")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("export-hand-motions", help="Export all available source hand motions without objects or robots")
    commands.add_parser("render-evaluation-video", help="Render saved physical states with diagnostic or textured presentation visuals")
    batch = commands.add_parser("create-evaluation-batch", help="Create a timestamped evaluation directory and empty set manifest")
    batch.add_argument("--label", default="evaluation")
    batch.add_argument("--root", type=Path, default=Path("runs/evaluation"))
    declare = commands.add_parser("declare-evaluation",
                                  help="Declare evaluation modes and their resolved conditions before running")
    declare.add_argument("--batch", type=Path, required=True)
    declare.add_argument("--method", required=True, help="Controller binding identity, e.g. ConTrack-H2R")
    declare.add_argument("--suite", type=Path, help="Declare every case of this suite; replaces --case/--task/--spec/--run-prefix")
    declare.add_argument("--case", help="case_id shared by paired methods")
    declare.add_argument("--task", type=Path, help="Task directory (relative to the batch or absolute)")
    declare.add_argument("--spec", type=Path, help="Metric spec directory (relative to the batch or absolute)")
    declare.add_argument("--run-prefix", help="Rollouts are named <prefix>-<mode>")
    declare.add_argument("--backend", choices=("mujoco", "mjwarp"), required=True)
    declare.add_argument("--modes", nargs="+", choices=BATCH_MODES, default=DEFAULT_MODES,
                         help="Evaluation modes (default: %(default)s)")
    declare.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    declare.add_argument("--method-sim-trajectories", type=int, default=10,
                         help="Trajectories of the method's own-simulator rollout (method-sim): 1 for a "
                              "deterministic simulator")
    declare.add_argument("--training-seed", type=int)
    declare.add_argument("--training-backend")
    declare.add_argument("--group-prefix", help="Groups are <prefix>-<mode>; default: the mode")
    declare.add_argument("--variant", help="Deployment variant reported as its own comparison group")
    declare.add_argument("--checkpoint-environment-steps", type=int)
    declare.add_argument("--build-record", help="The case's time-stage record; with --suite, a path containing {case_id}")
    declare.add_argument("--shared-build-record",
                         help="A time-stage record of a build serving several cases (time-stage --cases); "
                              "must list each declared case")
    declare.add_argument("--override", action="append", default=[], metavar="KEY=VALUE",
                         help="Evaluation condition override, the same as given to evaluate-server "
                              "(dr.*, physics_hz, initialization.*, disturbance.*); repeat as needed")
    listing = commands.add_parser("list-suite", help="Print the cases of a suite in distribution order: case_id, task directory")
    listing.add_argument("suite", type=Path)
    loader = commands.add_parser("export-loader", help="Copy the h2r_io loader into a method repository")
    loader.add_argument("destination", type=Path, help="Directory that receives h2r_io/")
    loader_check = commands.add_parser("check-loader", help="Check a vendored h2r_io copy against this checkout")
    loader_check.add_argument("directory", type=Path, help="The vendored h2r_io directory")
    commands.add_parser("prepare-metrics", help="Hydra: freeze a common metric protocol and surface samples")
    score = commands.add_parser("score-evaluation", help="Score actual rollout positions on the common grid")
    score.add_argument("--run", type=Path, required=True)
    score.add_argument("--spec", type=Path, required=True)
    evaluation_output(score, "reports")
    score.add_argument("--task", type=Path)
    score.add_argument("--seeds", type=int, nargs="+", help="Expected seeds, including missing episodes")
    rollout = commands.add_parser("import-method-rollout",
                                  help="Import a method's own-simulator rollout as a self-reported method-sim run")
    rollout.add_argument("--package", type=Path, required=True, help="An h2r-method-rollout-v1 directory")
    rollout.add_argument("--task", type=Path, required=True)
    rollout.add_argument("--spec", type=Path, required=True, help="Metric spec the run is scored with")
    evaluation_output(rollout, "rollouts")
    summary = commands.add_parser("summarize-evaluations", help="Summarize a declared task/method/seed set")
    summary.add_argument("--evaluation-set", type=Path, help="Evaluation set or v2 summary.json snapshot; defaults to the batch's evaluation_set.json")
    evaluation_output(summary, "reports")
    compare = commands.add_parser("compare-evaluations", help="Compare saved episode scores across batches")
    compare.add_argument("--evaluation-set", type=Path, required=True,
                         help="Evaluation set or saved report containing comparison.selections")
    evaluation_output(compare, "reports")
    release = commands.add_parser("create-release",
                                  help="Create a release: a fixed target grid of curated results, filled cell by cell")
    release.add_argument("--root", type=Path, default=Path("runs/results"))
    release.add_argument("--name", required=True, help="Release directory name, e.g. paper-v1")
    release.add_argument("--title", help="Display title (default: the name)")
    release.add_argument("--efficiency-metric", choices=("synthesis_time_ratio", "training_iterations"),
                         help="Efficiency column in the release dashboard (default: synthesis_time_ratio)")
    release.add_argument("--from", dest="source", type=Path,
                         help="Start a new draft from this release: same target grid and current selections")
    release.add_argument("--suite", type=Path, help="Suite whose cases are the release's rows")
    release.add_argument("--method", action="append", default=[], help="Method identity; repeat, in display order")
    release.add_argument("--modes", nargs="+", choices=BATCH_MODES, default=DEFAULT_MODES,
                         help="Evaluation modes (default: %(default)s)")
    release.add_argument("--mode-methods", action="append", default=[], metavar="MODE=METHOD[,METHOD...]",
                         help="Target only these methods in a mode, e.g. sim-dr=my-method; repeat per mode")
    release.add_argument("--training-seeds", type=int, nargs="+", default=[42])
    release.add_argument("--seeds", type=int, nargs="+", default=list(range(10)), help="Evaluation seeds of every cell")
    release.add_argument("--backend", choices=("mujoco", "mjwarp"), default="mujoco")
    release.add_argument("--override", action="append", default=[], metavar="KEY=VALUE",
                         help="Evaluation condition override, the same as given to declare-evaluation")
    add = commands.add_parser("add-to-release", help="Fill release cells from one scored report")
    add.add_argument("release", type=Path)
    add.add_argument("--report", type=Path, required=True, help="Report directory or its summary.json")
    add.add_argument("--groups", nargs="+", help="Only these report group IDs (default: every matching group)")
    add.add_argument("--replace", action="store_true", help="Replace cells that already hold a result")
    add.add_argument("--reason", help="Why filled cells are replaced; required with --replace")
    add.add_argument("--efficiency", action="store_true",
                     help="Select the results as the cells' efficiency checkpoints (training_iterations releases): "
                          "the Efficiency column counts their training iterations, other metrics keep the cells' results")
    show = commands.add_parser("show-release", help="Print a release's filled / target cells per method and mode")
    show.add_argument("release", type=Path)
    freeze = commands.add_parser("freeze-release", help="Write the release's frozen report; it then refuses changes")
    freeze.add_argument("release", type=Path)
    freeze.add_argument("--allow-incomplete", action="store_true", help="Freeze with empty target cells")
    results = commands.add_parser("view-evaluation-results", help="Browse saved evaluation reports in a local HTML panel")
    results.add_argument("--root", type=Path, default=Path("runs/evaluation"))
    results.add_argument("--releases", type=Path, default=Path("runs/results"),
                         help="Directory of releases; ignored when absent")
    results.add_argument("--release", help="Release shown by default (default: the newest release)")
    results.add_argument("--host", default="127.0.0.1")
    results.add_argument("--port", type=int, default=11119)
    results.add_argument("--view-config", type=Path, default=Path("conf/evaluation/results_view.yaml"),
                         help="Optional method display names and order; ignored when the file is absent")
    commands.add_parser("prepare-robot", help="Hydra: prepare a packaged robot restricted to the hands a task needs")
    robot_view = commands.add_parser("view-robot", help="Viser: drag the joints of a robot package")
    source = robot_view.add_mutually_exclusive_group(required=True)
    source.add_argument("--package", type=Path, help="Robot package or task directory")
    source.add_argument("--suite-version", help="Suite version whose robot is prepared temporarily")
    robot_view.add_argument("--robot", help="Robot of --suite-version (default: the prepare-robot default)")
    robot_view.add_argument("--hands", nargs="+", choices=("left", "right"),
                            help="Hands of a temporarily prepared robot (default: both)")
    robot_view.add_argument("--host", default="127.0.0.1")
    robot_view.add_argument("--port", type=int, default=11112)
    commands.add_parser("prepare-suite", help="Hydra: generate the ordered task list of a suite version")
    freeze = commands.add_parser("freeze-suite-version",
                                 help="Release a suite version: write its release.json from its generated formal suite")
    freeze.add_argument("version", help="Suite version directory under suites/")
    freeze.add_argument("suite", type=Path, help="The formal suite generated from that version")
    commands.add_parser("time-stage", help="Run one method build command (prepare/train) and append its wall-clock record")
    task = commands.add_parser("prepare-task", help="Assemble one demo and one robot package into a standalone task")
    task.add_argument("--demo", type=Path, required=True, help="Demo package directory")
    task.add_argument("--robot", type=Path, required=True, help="Robot package with the hands of the demo")
    task.add_argument("--output", type=Path, required=True, help="New task directory")
    commands.add_parser("evaluate-server", help="Hydra: standard sim/sim-dr evaluation; sim2sim is experimental")
    view = commands.add_parser("view-evaluation", help="Viser: replay saved physical evaluation states")
    view.add_argument("--run", type=Path, required=True)
    view.add_argument("--task", type=Path, help="Override the recorded task path for this machine")
    view.add_argument("--seed", type=int, help="Initially selected seed; all recorded seeds remain selectable")
    view.add_argument("--host", default="127.0.0.1")
    view.add_argument("--port", type=int, default=11111)
    commands.add_parser("preprocess-human-demo", help="Hydra: prepare a fixed demonstration and physical scene")
    commands.add_parser("view-human-demo", help="Hydra: view a prepared bundle and its physical parameters")
    commands.add_parser("download-data",
                        help="Download raw dataset sources and preprocessed demo packages for training")
    commands.add_parser("download-arctic-rgb", help="Download one official original RGB sequence")
    commands.add_parser("prepare-arctic-rgb", help="Prepare source-aligned RGB videos from original images")
    commands.add_parser("view-arctic-rgb", help="Browser: inspect RGB cameras, source frames and time")
    args = parser.parse_args()
    if hasattr(args, "output_directory"):
        from .evaluation.layout import resolve_output
        try:
            args.output = resolve_output(args.output, args.batch, args.output_directory, args.name)
        except (ValueError, OSError) as error:
            parser.error(str(error))
    if args.command == "declare-evaluation":
        from .evaluation.declaration import declare, declare_suite
        single = (args.case, args.task, args.spec, args.run_prefix)
        if (args.suite is None) == any(value is None for value in single) or (args.suite and any(single)):
            parser.error("declare-evaluation takes either --suite, or all of --case, --task, --spec and --run-prefix")
        options = dict(method=args.method, backend=args.backend, modes=args.modes, seeds=args.seeds,
                       method_sim_trajectories=args.method_sim_trajectories,
                       training_seed=args.training_seed, training_backend=args.training_backend,
                       group_prefix=args.group_prefix, variant=args.variant, overrides=args.override,
                       checkpoint_environment_steps=args.checkpoint_environment_steps, build_record=args.build_record,
                       shared_build_record=args.shared_build_record)
        if args.suite:
            entries = declare_suite(args.batch, args.suite, **options)
        else:
            entries = declare(args.batch, case_id=args.case, task=args.task, spec=args.spec,
                              run_prefix=args.run_prefix, **options)
        print("\n".join(entry["run"] for entry in entries))
    elif args.command == "freeze-suite-version":
        from .suite import freeze_suite_version
        path, report = freeze_suite_version(args.version, args.suite)
        print(path)
        for version, counts in report.items():
            print(f"{version}: tasks {counts['shared_tasks']} shared, {counts['new_tasks']} new; "
                  f"robot packages {counts['shared_robots']} shared, {counts['new_robots']} new")
    elif args.command == "list-suite":
        import h2r_io
        for case in h2r_io.load_suite(args.suite).cases:
            print(f"{case.case_id}\t{case.task}")
    elif args.command == "export-loader":
        from .loader import export_loader
        print(export_loader(args.destination))
    elif args.command == "check-loader":
        from .loader import check_loader
        changed = check_loader(args.directory)
        if changed:
            parser.exit(1, "Loader copy differs from this checkout: " + ", ".join(changed) + "\n")
        print("Loader copy matches this checkout")
    elif args.command == "create-evaluation-batch":
        from .evaluation.layout import create_batch
        print(create_batch(args.label, args.root))
    elif args.command == "create-release":
        from .evaluation import release as releases
        if args.source is not None:
            if args.suite is not None or args.method or args.override or args.mode_methods or args.efficiency_metric:
                parser.error("create-release --from takes only --name and --title")
            print(releases.derive_release(args.source, args.name, title=args.title))
        else:
            if args.suite is None or not args.method:
                parser.error("create-release needs --suite and at least one --method, or --from")
            mode_methods = {}
            for item in args.mode_methods:
                mode, separator, names = item.partition("=")
                if not separator or mode in mode_methods:
                    parser.error("--mode-methods takes MODE=METHOD[,METHOD...] once per mode")
                mode_methods[mode] = [name for name in names.split(",") if name]
            print(releases.create_release(args.root, args.name, suite=args.suite, methods=args.method,
                                          modes=args.modes, training_seeds=args.training_seeds, seeds=args.seeds,
                                          backend=args.backend, overrides=args.override, title=args.title,
                                          mode_methods=mode_methods, efficiency_metric=args.efficiency_metric))
    elif args.command == "add-to-release":
        from .evaluation.release import add_to_release, status_lines
        added, skipped, rejected = add_to_release(args.release, args.report, groups=args.groups,
                                                  replace=args.replace, reason=args.reason, efficiency=args.efficiency)
        print(f"Added {len(added)} {'efficiency checkpoints' if args.efficiency else 'cells'}")
        for title, items in (("Skipped", skipped), ("Rejected", rejected)):
            if items:
                print(f"{title} ({len(items)}):", *(f"  {item}" for item in items), sep="\n")
        print("\n".join(status_lines(args.release)))
        if not added:
            parser.exit(1, "No cells were added\n")
    elif args.command == "show-release":
        from .evaluation.release import status_lines
        print("\n".join(status_lines(args.release)))
    elif args.command == "freeze-release":
        from .evaluation.release import freeze_release
        print(freeze_release(args.release, allow_incomplete=args.allow_incomplete))
    elif args.command == "view-evaluation-results":
        from .evaluation.visualization.results_server import serve
        serve(args.root, host=args.host, port=args.port, view_config=args.view_config,
              releases=args.releases, release=args.release)
    elif args.command == "score-evaluation":
        from .evaluation.scoring import score_run
        score_run(args.run, args.spec, args.output, task_path=args.task, seeds=args.seeds)
        print(args.output)
    elif args.command == "import-method-rollout":
        from .evaluation.method_rollout import import_method_rollout
        print(import_method_rollout(args.package, args.task, args.spec, args.output))
    elif args.command == "compare-evaluations":
        from .evaluation.comparison import compare_evaluations
        print(compare_evaluations(args.evaluation_set, args.output))
    elif args.command == "summarize-evaluations":
        from .evaluation.aggregate import summarize_set
        if args.evaluation_set is None:
            if args.batch is None:
                parser.error("--evaluation-set is required with --output")
            args.evaluation_set = args.batch / "evaluation_set.json"
        print(summarize_set(args.evaluation_set, args.output))
    elif args.command == "view-evaluation":
        from .evaluation.visualization.viser import serve
        serve(args.run, args.task, seed=args.seed, host=args.host, port=args.port)
    elif args.command == "view-robot":
        if args.package is not None and (args.robot is not None or args.hands is not None):
            parser.error("--robot and --hands apply only to a robot prepared from --suite-version")
        from .config import suite_version_directory
        from .robots.viewer import serve
        if args.suite_version is not None:
            try:
                suite_version_directory(args.suite_version)
            except ValueError as error:
                parser.error(str(error).replace("suite_version=<version>", "--suite-version"))
        serve(args.package, suite_version=args.suite_version, robot=args.robot, hands=args.hands,
              host=args.host, port=args.port)
    elif args.command == "prepare-task":
        from .evaluation.task import prepare_task
        print(prepare_task(args.demo, args.robot, args.output))


if __name__ == "__main__":
    main()
