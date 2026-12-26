"""The `h2r-bench` command line."""

import argparse
from pathlib import Path
import sys

from .evaluation.conditions import BACKENDS, BATCH_MODES, DEFAULT_MODES


def evaluation_output(parser, directory):
    destination = parser.add_mutually_exclusive_group(required=True)
    destination.add_argument("--output", type=Path, help="Explicit output directory")
    destination.add_argument("--batch", type=Path, help="Existing evaluation batch directory")
    parser.add_argument("--name", help="Output name within the batch (default: UTC timestamp)")
    parser.set_defaults(output_directory=directory)


# Every command in the order `h2r-bench --help` lists it: (group, [(command, help, module)]).
# A module means the command parses its own arguments (Hydra or a dedicated parser) through that module's main();
# modules in BY_NAME also receive the command name. Commands without a module are defined in main().
COMMANDS = [
    ("Data and demos", [
        ("download-data", "Download the official raw data of TACO, OakInk2 and DexterHand", "data.download"),
        ("preprocess-human-demo", "Build a sealed demo package from a raw recording", "preprocess.cli"),
        ("view-human-demo", "View a demo package and its physical parameters in the browser", "preprocess.cli"),
        ("download-arctic-rgb", "Download one official ARCTIC RGB sequence", "preprocess.visualization.arctic_rgb"),
        ("prepare-arctic-rgb", "Prepare source-aligned ARCTIC RGB videos", "preprocess.visualization.arctic_rgb"),
        ("view-arctic-rgb", "Inspect ARCTIC RGB cameras, source frames and time", "preprocess.visualization.arctic_rgb"),
    ]),
    ("Robots, tasks and suites", [
        ("prepare-robot", "Prepare the package of one robot of a suite version", "robots.model"),
        ("view-robot", "Drag the joints of a robot package in the browser", None),
        ("view-hand-correspondence", "Show the MANO wrist and fingertip correspondence on a robot in the browser", None),
        ("prepare-task", "Assemble one demo and one robot package into a standalone task", None),
        ("prepare-suite", "Build every demo, robot and task of a suite version", "suite"),
        ("list-suite", "Print the cases of a suite in order: case_id, task directory", None),
        ("check-suite", "Compare a built suite with the release record of its suite version", None),
        ("freeze-suite-version", "Release a suite version: write its release.json from its official suite", None),
    ]),
    ("Evaluation", [
        ("create-evaluation-batch", "Create a time-stamped evaluation batch", None),
        ("prepare-metrics", "Freeze the scoring specification of a task", "evaluation.scoring"),
        ("declare-evaluation", "Declare methods, cases, modes and seeds before running", None),
        ("evaluate-server", "Run the physics server a method controller connects to", "evaluation.cli"),
        ("evaluate-suite", "Evaluate a method on every case of a suite: declare, run cases in parallel, summarize",
         None),
        ("import-method-rollout", "Import a method's own-simulator rollout as a method-sim run", None),
        ("time-stage", "Time one build command of a method (prepare or train)", "evaluation.resources"),
        ("cut-build-record", "Write the build record of a run that stops at one of its milestones", None),
    ]),
    ("Scoring and reports", [
        ("score-evaluation", "Score one rollout per seed", None),
        ("summarize-evaluations", "Summarize a declared evaluation set into a report", None),
        ("compare-evaluations", "Reproduce a saved cross-batch comparison", None),
    ]),
    ("Results and viewers", [
        ("create-release", "Create a result release: a fixed target table filled cell by cell", None),
        ("add-to-release", "Fill release cells from one report", None),
        ("show-release", "Print a release's filled and target cells", None),
        ("freeze-release", "Freeze a release", None),
        ("export-leaderboard", "Export a frozen release as project page leaderboard data (JSON)", None),
        ("pack-submission", "Pack a frozen release and its rollouts into one leaderboard submission file", None),
        ("check-submission", "Unpack a submission, check it against a suite and re-score it", None),
        ("check-artifacts", "Check a submission's deployment artifact archive against its build records", None),
        ("view-evaluation-results", "Browse reports and releases in a local dashboard", None),
        ("view-evaluation", "Replay a rollout in the browser", None),
        ("render-evaluation-video", "Render videos of a recorded rollout", "evaluation.visualization.video_cli"),
    ]),
    ("Project page media", [
        ("export-task-media", "Export the display scenes of a suite's tasks and their 3D copies for the project page",
         "media.cli"),
        ("export-leaderboard-media", "Export the shown rollout of every cell of a frozen leaderboard release",
         "media.cli"),
    ]),
]
BY_NAME = {"preprocess.cli", "preprocess.visualization.arctic_rgb", "media.cli"}
# Errors a user can act on are printed as one line. Only these exact types: subclasses such as JSON decode
# errors and errors from bugs keep their traceback.
USER_ERRORS = (ValueError, FileExistsError, FileNotFoundError, NotADirectoryError)


def command_listing():
    width = max(len(name) for _, commands in COMMANDS for name, _, _ in commands)
    lines = []
    for group, commands in COMMANDS:
        lines += ["", f"{group}:", *(f"  {name:<{width}}  {text}" for name, text, _ in commands)]
    return "\n".join(lines[1:])


def main():
    from importlib import import_module

    modules = {name: module for _, commands in COMMANDS for name, _, module in commands}
    descriptions = {name: text for _, commands in COMMANDS for name, text, _ in commands}
    command = sys.argv[1] if len(sys.argv) > 1 else None
    if modules.get(command):
        module = import_module(f"{__package__}.{modules[command]}")
        return module.main(command, sys.argv[2:]) if modules[command] in BY_NAME else module.main(sys.argv[2:])
    parser = argparse.ArgumentParser(
        prog="h2r-bench", usage="h2r-bench <command> [options]",
        description="DexRetargetBench: common tasks and physical evaluation for human-to-robot retargeting.",
        epilog=command_listing() + "\n\nRun h2r-bench <command> --help for the options of a command.",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True, metavar="<command>", prog="h2r-bench",
                                     help=argparse.SUPPRESS)
    parsers = {name: commands.add_parser(name, description=descriptions[name]) for name in modules}
    batch = parsers["create-evaluation-batch"]
    batch.add_argument("--label", default="evaluation")
    batch.add_argument("--root", type=Path, default=Path("runs/evaluation"))
    declare = parsers["declare-evaluation"]
    declare.add_argument("--batch", type=Path, required=True)
    declare.add_argument("--method", required=True, help="Controller binding identity, e.g. my-method")
    declare.add_argument("--suite", type=Path, help="Declare every case of this suite; replaces --case/--task/--spec/--run-prefix")
    declare.add_argument("--robot", help="With --suite: only the cases of this robot")
    declare.add_argument("--case", help="case_id shared by paired methods")
    declare.add_argument("--task", type=Path, help="Task directory (relative to the batch or absolute)")
    declare.add_argument("--spec", type=Path, help="Metric spec directory (relative to the batch or absolute)")
    declare.add_argument("--run-prefix", help="Rollouts are named <prefix>-<mode>")
    declare.add_argument("--backend", choices=BACKENDS, required=True)
    declare.add_argument("--modes", nargs="+", choices=BATCH_MODES, default=DEFAULT_MODES,
                         help="Evaluation modes (default: %(default)s)")
    declare.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    declare.add_argument("--method-sim-trajectories", type=int, default=10,
                         help="Trajectories of the method's own-simulator rollout (method-sim): 1 for a "
                              "deterministic simulator")
    suite_run = parsers["evaluate-suite"]
    suite_run.add_argument("--batch", type=Path, required=True, help="Existing evaluation batch directory")
    suite_run.add_argument("--suite", type=Path, required=True)
    suite_run.add_argument("--method", required=True, help="Controller binding identity, e.g. my-method")
    suite_run.add_argument("--backend", choices=BACKENDS, default="mujoco")
    suite_run.add_argument("--mode", choices=("sim", "sim-dr"), default="sim")
    suite_run.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    for declaring in (declare, suite_run):  # what both commands declare
        declaring.add_argument("--timing", action="store_true",
                               help="Time online control separately on the first seed of each physical run")
        declaring.add_argument("--training-seed", type=int)
        declaring.add_argument("--training-backend")
        declaring.add_argument("--group-prefix", help="Groups are <prefix>-<mode>; default: the mode")
        declaring.add_argument("--variant", help="Deployment variant reported as its own comparison group")
        declaring.add_argument("--checkpoint-environment-steps", type=int)
        declaring.add_argument("--build-record",
                               help="The case's time-stage record; for a suite, a path containing {case_id}")
        declaring.add_argument("--shared-build-record",
                               help="A time-stage record of a build serving several cases (time-stage --cases); "
                                    "must list each declared case")
        declaring.add_argument("--override", action="append", default=[], metavar="KEY=VALUE",
                               help="Evaluation condition override, the same as given to evaluate-server "
                                    "(dr.*, physics_hz, initialization.*, disturbance.*, termination.*); repeat as "
                                    "needed")
    suite_run.add_argument("--server-option", action="append", default=[], metavar="KEY=VALUE",
                           help="Other evaluate-server setting, not part of the condition (e.g. timeout_s=300)")
    suite_run.add_argument("--jobs", type=int, default=1, help="Cases run at the same time")
    suite_run.add_argument("--workers", type=int, help="CPU threads of each server (default: UniSim chooses)")
    suite_run.add_argument("--socket-dir", type=Path,
                           help="Directory of the servers' sockets (default: a new one under the temp directory)")
    suite_run.add_argument("--controller-command",
                           help="Shell command run for each case once its socket is ready; {socket}, {case_id}, "
                                "{method} and {task} are replaced. Without it, a controller serves --socket-dir")
    suite_run.add_argument("--case-timeout-s", type=float,
                           help="End a case (its server and controller command) that takes longer than this")
    suite_run.add_argument("--resume", action="store_true",
                           help="Do not declare: run the declared cases of the batch that have no finished rollout "
                                "(a rollout whose server did not finish is removed and run again)")
    suite_run.add_argument("--no-summary", action="store_true", help="Do not summarize the batch at the end")
    suite_run.add_argument("--robot", help="Evaluate only the cases of this robot of the suite")
    suite_run.add_argument("--case", action="append", help="Evaluate only this case_id; repeat as needed")
    suite_run.add_argument("--cases-file", type=Path, help="Evaluate only the case_ids listed in this file")
    listing = parsers["list-suite"]
    listing.add_argument("suite", type=Path)
    listing.add_argument("--robot", help="Only the cases of this robot")
    score = parsers["score-evaluation"]
    score.add_argument("--run", type=Path, required=True)
    score.add_argument("--spec", type=Path, required=True)
    evaluation_output(score, "reports")
    score.add_argument("--task", type=Path)
    score.add_argument("--seeds", type=int, nargs="+", help="Expected seeds, including missing episodes")
    rollout = parsers["import-method-rollout"]
    rollout.add_argument("--package", type=Path, required=True, help="An h2r-method-rollout-v1 directory")
    rollout.add_argument("--task", type=Path, required=True)
    rollout.add_argument("--spec", type=Path, required=True, help="Metric spec the run is scored with")
    rollout.add_argument("--override", action="append", default=[], metavar="KEY=VALUE",
                         help="Evaluation condition override, the same as given to declare-evaluation "
                              "(physics_hz, initialization.*, termination.* apply to method-sim); repeat as needed")
    evaluation_output(rollout, "rollouts")
    summary = parsers["summarize-evaluations"]
    summary.add_argument("--evaluation-set", type=Path, help="Evaluation set or a report's summary.json; defaults to the batch's evaluation_set.json")
    summary.add_argument("--split-suite", type=Path,
                         help="Suite with a train/test split: report each declared group as train-<group> and "
                              "test-<group>; every case must be in it with the same task")
    evaluation_output(summary, "reports")
    compare = parsers["compare-evaluations"]
    compare.add_argument("--evaluation-set", type=Path, required=True,
                         help="Evaluation set or saved report containing comparison.selections")
    evaluation_output(compare, "reports")
    release = parsers["create-release"]
    # Grid options default to None so that --from can refuse them; create_release supplies the defaults.
    release.add_argument("--root", type=Path, help="Directory of releases (default: runs/results)")
    release.add_argument("--name", required=True, help="Release directory name")
    release.add_argument("--title", help="Display title (default: the name)")
    release.add_argument("--from", dest="source", type=Path,
                         help="Start a new draft next to this release: same target grid and current selections; "
                              "--method then adds columns")
    release.add_argument("--suite", type=Path, help="Suite whose cases are the release's rows")
    release.add_argument("--robot", help="The release's robot; required when the suite has several")
    release.add_argument("--method", action="append", default=[], help="Method identity; repeat, in display order")
    release.add_argument("--modes", nargs="+", choices=BATCH_MODES,
                         help=f"Evaluation modes (default: {' '.join(DEFAULT_MODES)})")
    release.add_argument("--mode-methods", action="append", default=[], metavar="MODE=METHOD[,METHOD...]",
                         help="Target only these methods in a mode, e.g. sim-dr=my-method; repeat per mode")
    release.add_argument("--training-seeds", nargs="+", metavar="SEED",
                         help="Training seeds of every cell, or none for methods without training (default: 42)")
    release.add_argument("--seeds", type=int, nargs="+", help="Evaluation seeds of every cell (default: 0-9)")
    release.add_argument("--backend", choices=BACKENDS, help="Evaluation backend (default: mujoco)")
    release.add_argument("--override", action="append", default=[], metavar="KEY=VALUE",
                         help="Evaluation condition override, the same as given to declare-evaluation")
    add = parsers["add-to-release"]
    add.add_argument("release", type=Path)
    add.add_argument("--report", type=Path, required=True, help="Report directory or its summary.json")
    add.add_argument("--groups", nargs="+", help="Only these report group IDs (default: every matching group)")
    add.add_argument("--replace", action="store_true", help="Replace cells that already hold a result")
    add.add_argument("--reason", help="Why filled cells are replaced; required with --replace")
    show = parsers["show-release"]
    show.add_argument("release", type=Path)
    freeze = parsers["freeze-release"]
    freeze.add_argument("release", type=Path)
    freeze.add_argument("--allow-incomplete", action="store_true", help="Freeze with empty target cells")
    board = parsers["export-leaderboard"]
    board.add_argument("release", type=Path)
    board.add_argument("--output", type=Path, required=True, help="JSON file to write; an existing file is refused")
    board.add_argument("--allow-incomplete", action="store_true",
                       help="Export entries missing cases too, marked unranked")
    pack = parsers["pack-submission"]
    pack.add_argument("release", type=Path, help="A frozen release")
    pack.add_argument("--output", type=Path, required=True, help="Package file to write (.tar.gz)")
    checked = parsers["check-submission"]
    checked.add_argument("package", help="Package file, or hf://datasets/<owner>/<repo>[@<revision>]/<file>")
    checked.add_argument("--suite", type=Path, required=True, help="The released suite the submission was evaluated on")
    checked.add_argument("--output", type=Path, required=True,
                         help="Directory to unpack into; the check and its re-scored report go to <output>/check")
    checked.add_argument("--replay", action="store_true",
                         help="Also re-run every MuJoCo rollout from its recorded controller requests (CPU, minutes per case)")
    checked.add_argument("--workers", type=int, default=4, help="Rollouts replayed at a time (default: 4)")
    deployed = parsers["check-artifacts"]
    deployed.add_argument("artifacts", help="Artifact archive (tar), or hf://datasets/<owner>/<repo>[@<revision>]/<file>")
    deployed.add_argument("--submission", required=True, help="The submission package the artifacts belong to, as a "
                          "file or hf:// path")
    deployed.add_argument("--output", type=Path, required=True,
                          help="Directory for the package's metadata and the check (artifacts.json)")
    deployed.add_argument("--submission-sha256", help="Expected sha256 of the submission package")
    deployed.add_argument("--artifacts-sha256", help="Expected sha256 of the artifact archive")
    cut = parsers["cut-build-record"]
    cut.add_argument("--record", type=Path, required=True, help="time-stage record whose training reported milestones")
    cut.add_argument("--stop-at", required=True, metavar="MILESTONE", help="Where training stops; its time counts")
    cut.add_argument("--artifact", required=True, metavar="MILESTONE",
                     help="Milestone whose artifact is delivered, reported no later than --stop-at")
    cut.add_argument("--output", type=Path, required=True, help="New record, declared with --build-record")
    results = parsers["view-evaluation-results"]
    results.add_argument("--root", type=Path, default=Path("runs/evaluation"))
    results.add_argument("--releases", type=Path, default=Path("runs/results"),
                         help="Directory of releases; ignored when absent")
    results.add_argument("--release", help="Release shown by default (default: the newest release)")
    results.add_argument("--host", default="127.0.0.1")
    results.add_argument("--port", type=int, default=11119)
    results.add_argument("--view-config", type=Path,
                         help="Optional method display names and order (default: conf/evaluation/results_view.yaml "
                              "of this checkout); ignored when the file is absent")
    for name, port in (("view-robot", 11112), ("view-hand-correspondence", 11113)):
        robot_view = parsers[name]
        source = robot_view.add_mutually_exclusive_group(required=True)
        source.add_argument("--package", type=Path, help="Robot package or task directory")
        source.add_argument("--suite-version", help="Suite version whose robot is prepared temporarily")
        robot_view.add_argument("--robot", help="Robot of --suite-version (default: the prepare-robot default)")
        robot_view.add_argument("--hands", nargs="+", choices=("left", "right"),
                                help="Hands of a temporarily prepared robot (default: both)")
        robot_view.add_argument("--host", default="127.0.0.1")
        robot_view.add_argument("--port", type=int, default=port)
    parsers["view-hand-correspondence"].add_argument(
        "--mano-root", type=Path, help="Directory with MANO_LEFT.pkl and MANO_RIGHT.pkl (default: $H2R_MANO_ROOT)")
    check = parsers["check-suite"]
    check.add_argument("suite", type=Path, help="A suite directory built with prepare-suite")
    freeze = parsers["freeze-suite-version"]
    freeze.add_argument("version", help="Suite version directory under suites/")
    freeze.add_argument("suite", type=Path, help="The formal suite generated from that version")
    task = parsers["prepare-task"]
    task.add_argument("--demo", type=Path, required=True, help="Demo package directory")
    task.add_argument("--robot", type=Path, required=True, help="Robot package with the hands of the demo")
    task.add_argument("--output", type=Path, required=True, help="New task directory")
    view = parsers["view-evaluation"]
    view.add_argument("--run", type=Path, required=True)
    view.add_argument("--task", type=Path, help="Override the recorded task path for this machine")
    view.add_argument("--seed", type=int, help="Initially selected seed; all recorded seeds remain selectable")
    view.add_argument("--host", default="127.0.0.1")
    view.add_argument("--port", type=int, default=11111)
    args = parser.parse_args()
    if hasattr(args, "output_directory"):
        from .evaluation.layout import resolve_output
        try:
            args.output = resolve_output(args.output, args.batch, args.output_directory, args.name)
        except (ValueError, OSError) as error:
            parser.error(str(error))
    try:
        if args.command == "cut-build-record":
            from .evaluation.resources import cut_build_record
            entry = cut_build_record(args.record, args.output, stop_at=args.stop_at, artifact=args.artifact)
            print(f"{args.output}: train {entry['wall_s']:.1f} s of {entry['cut']['run_wall_s']:.1f} s")
        elif args.command == "declare-evaluation":
            from .evaluation.declaration import declare, declare_suite
            single = (args.case, args.task, args.spec, args.run_prefix)
            if (args.suite is None) == any(value is None for value in single) or (args.suite and any(single)):
                parser.error("declare-evaluation takes either --suite, or all of --case, --task, --spec and --run-prefix")
            if args.robot and args.suite is None:
                parser.error("--robot selects cases of a --suite")
            options = dict(method=args.method, backend=args.backend, modes=args.modes, seeds=args.seeds,
                           method_sim_trajectories=args.method_sim_trajectories,
                           training_seed=args.training_seed, training_backend=args.training_backend,
                           group_prefix=args.group_prefix, variant=args.variant, overrides=args.override,
                           checkpoint_environment_steps=args.checkpoint_environment_steps, build_record=args.build_record,
                           timing=args.timing, shared_build_record=args.shared_build_record)
            if args.suite:
                entries = declare_suite(args.batch, args.suite, robot=args.robot, **options)
            else:
                entries = declare(args.batch, case_id=args.case, task=args.task, spec=args.spec,
                                  run_prefix=args.run_prefix, **options)
            print("\n".join(entry["run"] for entry in entries))
        elif args.command == "check-suite":
            from .suite import check_suite
            report = check_suite(args.suite)
            for label in ("different", "unknown"):
                for case in report[label]:
                    print(f"{label}: {case}")
            print(f"{len(report['matching'])} of {report['official_cases']} cases of suite {report['version']} match "
                  f"the release record" + (" (identical to the official suite)" if report["identical"] else ""))
            if report["bit_identical"] is not None:
                print(f"{len(report['bit_identical'])} cases are identical to the maintainers' build bit for bit "
                      f"(information only: processors differ in the last digits)")
            if report["different"] or report["unknown"]:
                parser.exit(1, "The suite differs from the released version\n")
            if report["same_split"] is False:
                parser.exit(1, "The suite's train/test split differs from the release record\n")
            for key, what in (("same_code", "code"), ("same_libraries", "library versions")):
                if report[key] is False:
                    parser.exit(1, f"The suite was built with other {what} than the release; build it from the "
                                   f"tag suite/{report['version']} in the locked environment\n")
        elif args.command == "freeze-suite-version":
            from .suite import freeze_suite_version
            path, report = freeze_suite_version(args.version, args.suite)
            print(path)
            for version, counts in report.items():
                print(f"{version}: tasks {counts['shared_tasks']} shared, {counts['new_tasks']} new; "
                      f"robot packages {counts['shared_robots']} shared, {counts['new_robots']} new"
                      + (f"; {counts['changed_tasks']} shared tasks have different files"
                         if counts.get("changed_tasks") else ""))
        elif args.command == "evaluate-suite":
            from .evaluation.suite_run import evaluate_suite
            if args.jobs < 1:
                parser.error("--jobs takes a positive integer")
            case_ids = list(args.case or [])
            if args.cases_file:
                case_ids += args.cases_file.read_text().split()
            report = evaluate_suite(args.batch, args.suite, case_ids=case_ids or None, robot=args.robot,
                                    method=args.method, backend=args.backend, mode=args.mode,
                                    seeds=args.seeds, training_seed=args.training_seed,
                                    training_backend=args.training_backend, overrides=args.override,
                                    server_options=args.server_option, jobs=args.jobs, workers=args.workers,
                                    socket_dir=args.socket_dir, controller_command=args.controller_command,
                                    case_timeout_s=args.case_timeout_s, resume=args.resume,
                                    summarize=not args.no_summary, group_prefix=args.group_prefix,
                                    variant=args.variant, build_record=args.build_record,
                                    timing=args.timing, shared_build_record=args.shared_build_record,
                                    checkpoint_environment_steps=args.checkpoint_environment_steps)
            if report is not None:
                print(report)
        elif args.command == "list-suite":
            from .evaluation.declaration import suite_cases
            for case in suite_cases(args.suite, robot=args.robot):
                print(f"{case.case_id}\t{case.task}")
        elif args.command == "create-evaluation-batch":
            from .evaluation.layout import create_batch
            print(create_batch(args.label, args.root))
        elif args.command == "create-release":
            from .evaluation import release as releases
            grid = {"root": args.root, "modes": args.modes, "training_seeds": args.training_seeds, "seeds": args.seeds,
                    "backend": args.backend, "robot": args.robot}
            if args.source is not None:
                given = [k for k, v in grid.items() if v is not None] + [k for k in ("suite", "override",
                                                                                 "mode_methods") if getattr(args, k)]
                if given:
                    parser.error("create-release --from takes only --name, --title and added --method; the grid comes "
                                 f"from the source release (got --{', --'.join(k.replace('_', '-') for k in given)})")
                print(releases.derive_release(args.source, args.name, title=args.title, methods=args.method))
            else:
                if args.suite is None or not args.method:
                    parser.error("create-release needs --suite and at least one --method, or --from")
                mode_methods = {}
                for item in args.mode_methods:
                    mode, separator, names = item.partition("=")
                    if not separator or mode in mode_methods:
                        parser.error("--mode-methods takes MODE=METHOD[,METHOD...] once per mode")
                    mode_methods[mode] = [name for name in names.split(",") if name]
                if args.training_seeds is not None:
                    try:
                        grid["training_seeds"] = [None if s == "none" else int(s) for s in args.training_seeds]
                    except ValueError:
                        parser.error("--training-seeds takes integers, or none for methods without training")
                root = grid.pop("root") or Path("runs/results")
                print(releases.create_release(root, args.name, suite=args.suite, methods=args.method,
                                              overrides=args.override, title=args.title, mode_methods=mode_methods,
                                              **{k: v for k, v in grid.items() if v is not None}))
        elif args.command == "add-to-release":
            from .evaluation.release import add_to_release, status_lines
            added, skipped, rejected = add_to_release(args.release, args.report, groups=args.groups,
                                                      replace=args.replace, reason=args.reason)
            print(f"Added {len(added)} cells")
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
        elif args.command == "export-leaderboard":
            import json

            from .evaluation.leaderboard import export_leaderboard
            if args.output.exists():
                parser.error(f"{args.output} exists")
            data = export_leaderboard(args.release, allow_incomplete=args.allow_incomplete)
            args.output.write_text(json.dumps(data, indent=1, allow_nan=False) + "\n")
            print(args.output)
        elif args.command == "pack-submission":
            from .evaluation.submission import pack_submission
            manifest = pack_submission(args.release, args.output)
            print(f"{args.output}: {len(manifest['files'])} files, {args.output.stat().st_size / 2**20:.0f} MiB")
        elif args.command == "check-submission":
            from .evaluation.submission import check_submission
            results = check_submission(args.package, args.suite, args.output, replay=args.replay,
                                       workers=args.workers)
            width = max(len(r["check"]) for r in results)
            for r in results:
                print(f"{r['status'].upper():4}  {r['check']:{width}}  {r['detail']}")
            if any(r["status"] == "fail" for r in results):
                parser.exit(1, "The submission failed a check\n")
        elif args.command == "check-artifacts":
            from .evaluation.artifacts import check_artifacts
            results = check_artifacts(args.artifacts, args.submission, args.output,
                                      submission_sha256=args.submission_sha256, artifacts_sha256=args.artifacts_sha256)
            width = max(len(r["check"]) for r in results)
            for r in results:
                print(f"{r['status'].upper():4}  {r['check']:{width}}  {r['detail']}")
            print(args.output / "artifacts.json")
            if any(r["status"] == "fail" for r in results):
                parser.exit(1, "The artifacts failed a check\n")
        elif args.command == "view-evaluation-results":
            from .config import config_directory
            from .evaluation.visualization.results_server import serve
            view_config = args.view_config or config_directory() / "evaluation/results_view.yaml"
            serve(args.root, host=args.host, port=args.port, view_config=view_config,
                  releases=args.releases, release=args.release)
        elif args.command == "score-evaluation":
            from .evaluation.scoring import score_run
            score_run(args.run, args.spec, args.output, task_path=args.task, seeds=args.seeds)
            print(args.output)
        elif args.command == "import-method-rollout":
            from .evaluation.method_rollout import import_method_rollout
            print(import_method_rollout(args.package, args.task, args.spec, args.output, overrides=args.override))
        elif args.command == "compare-evaluations":
            from .evaluation.comparison import compare_evaluations
            print(compare_evaluations(args.evaluation_set, args.output))
        elif args.command == "summarize-evaluations":
            from .evaluation.aggregate import summarize_set
            if args.evaluation_set is None:
                if args.batch is None:
                    parser.error("--evaluation-set is required with --output")
                args.evaluation_set = args.batch / "evaluation_set.json"
            print(summarize_set(args.evaluation_set, args.output, split_suite=args.split_suite))
        elif args.command == "view-evaluation":
            from .evaluation.visualization.viser import serve
            serve(args.run, args.task, seed=args.seed, host=args.host, port=args.port)
        elif args.command in ("view-robot", "view-hand-correspondence"):
            if args.package is not None and (args.robot is not None or args.hands is not None):
                parser.error("--robot and --hands apply only to a robot prepared from --suite-version")
            from .config import suite_version_directory
            if args.suite_version is not None:
                try:
                    suite_version_directory(args.suite_version)
                except ValueError as error:
                    parser.error(str(error).replace("suite_version=<version>", "--suite-version"))
            options = dict(suite_version=args.suite_version, robot=args.robot, hands=args.hands, host=args.host,
                           port=args.port)
            if args.command == "view-robot":
                from .robots.viewer import serve
                serve(args.package, **options)
            else:
                from .robots.correspondence_viewer import serve
                serve(args.package, mano_root=args.mano_root, **options)
        elif args.command == "prepare-task":
            from .evaluation.task import prepare_task
            print(prepare_task(args.demo, args.robot, args.output))

    except USER_ERRORS as error:
        if type(error) not in USER_ERRORS:
            raise
        parser.exit(1, f"h2r-bench {args.command}: error: {error}\n")

if __name__ == "__main__":
    main()
