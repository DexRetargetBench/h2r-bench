"""Generate a suite: the ordered task list that every method receives (docs/formats.md)."""

from concurrent.futures import FIRST_EXCEPTION, ProcessPoolExecutor, wait
from importlib.metadata import PackageNotFoundError, version as installed
import multiprocessing
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from omegaconf import OmegaConf

import h2r_io
from h2r_io.files import content_hash, read_json, sha256, write_json
from h2r_io.suite import seal_suite

from .config import (RELEASE, config_directory, hydra_overrides, suite_version_directory, suite_version_sha256,
                     suite_versions, suites_directory)
from .console import stdout_to_stderr
from .evaluation.layout import utc_now

DEFAULT_WORKERS = 8  # Preprocessing processes when not configured, at most the CPU count; each may use several cores.
LIBRARIES = ("numpy", "scipy", "torch", "smplx", "trimesh", "pillow", "mujoco", "coacd")  # They compute the packages.


def _share(source: Path, destination: Path) -> Path:
    """Place a sealed package inside the suite without a second copy on disk where the filesystem allows."""
    if destination.exists():
        return destination
    for path in sorted(source.rglob("*")):
        target = destination / path.relative_to(source)
        if path.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(path, target)
        except OSError:  # Another filesystem: fall back to a copy.
            shutil.copy2(path, target)
    return destination


def _provenance(suite: dict, version: str) -> dict:
    """How the suite was generated; recorded for readers, not part of the suite identity."""
    directory = suite_version_directory(version)
    package = Path(__file__).parent

    def git(*arguments):
        """Output of a git command, or None where git cannot read the checkout."""
        result = subprocess.run(["git", "-C", str(package), *arguments], capture_output=True, text=True)
        return result.stdout.strip() if result.returncode == 0 else None

    # Only this checkout's own repository describes the sources, not one that merely contains them.
    top = git("rev-parse", "--show-toplevel")
    checkout = top is not None and Path(top).resolve() == package.parents[1].resolve()
    # "Dirty" refers to what generates a suite: the package sources, the tool configuration and the version.
    sources = (package, config_directory(), directory, suites_directory() / "_meshes")
    status = git("status", "--porcelain", "--", *map(str, sources)) if checkout else None
    return {"suite": suite, "suite_version": version, "suite_version_sha256": suite_version_sha256(version),
            "sequences_sha256": {dataset: sha256(directory / "preprocess" / dataset / "sequences.yaml")
                                 for dataset in suite["datasets"]},
            "bench_commit": (git("rev-parse", "HEAD") or None) if checkout else None,
            "bench_dirty": None if status is None else bool(status),
            "code_sha256": code_sha256(), "libraries": libraries()}


def code_sha256() -> str:
    """Hash of the Python sources of h2r_bench and h2r_io: the code a suite was built with, whatever the commit."""
    files = {}
    for package in (Path(__file__).parent, Path(h2r_io.__file__).parent):
        files.update({f"{package.name}/{path.relative_to(package).as_posix()}": sha256(path)
                      for path in sorted(package.rglob("*.py"))})
    return content_hash(files)


def libraries() -> dict:
    """Installed version of each library that computes the packages (None: not installed)."""
    def find(name):
        try:
            return installed(name)
        except PackageNotFoundError:
            return None
    return {name: find(name) for name in LIBRARIES}


def content(suite) -> dict[str, str]:
    """Per case, one hash over every sealed file of its task, demo and robot.

    Ids name recipes; this tells builds apart. It is equal only for builds that are identical bit for bit,
    which builds on different processors are not.
    """
    hashes = {}
    for case in suite.cases:
        task = read_json(case.task / "task.json")
        files = {name: read_json(case.task / task[name]["path"] / f"{name}.json")["files"] for name in ("demo", "robot")}
        hashes[case.case_id] = content_hash({**files, "scene": task["scene_sha256"], "compiled": task["compiled_sha256"]})
    return hashes


SPLIT_SETTING = "split.yaml"  # suites/<version>/suite/: the version's test objects, if it has a split
SPLIT = "split.json"  # In a built suite: train or test per case
SPLIT_FORMAT = "h2r-suite-split-v1"


def scored_objects(case) -> set[str]:
    """Source ids of the objects a case scores, from its demo's scene record."""
    task = read_json(case.task / "task.json")
    scene = read_json(case.task / task["demo"]["path"] / "scene.json")
    return {scene["parts"][part]["source_id"] for part in scene["scoring_parts"]} - {None}


def version_split(version: str, suite) -> dict | None:
    """The train/test split of `suite`'s cases by the version's test objects, or None without a split.

    A case is a test case when one of its scored objects is a test object; every test object must occur.
    """
    path = suite_version_directory(version) / "suite" / SPLIT_SETTING
    if not path.is_file():
        return None
    setting = OmegaConf.to_container(OmegaConf.load(path))
    test = setting.get("test_objects") if isinstance(setting, dict) and set(setting) == {"test_objects"} else None
    if (not isinstance(test, list) or not test or not all(isinstance(item, str) for item in test)
            or len(set(test)) != len(test)):
        raise ValueError(f"{path}: expected only test_objects, a list of distinct object source ids")
    cases, used = {}, set()
    for case in suite.cases:
        found = scored_objects(case) & set(test)
        used |= found
        cases[case.case_id] = "test" if found else "train"
    if set(test) - used:
        raise ValueError(f"{path}: test objects that no case scores: {sorted(set(test) - used)[:5]}")
    return {"format": SPLIT_FORMAT, "test_objects": sorted(test), "cases": cases}


def suite_split(suite) -> dict | None:
    """The split recorded in a built suite (`h2r_io.Suite`), or None when it has none."""
    path = suite.path / SPLIT
    if not path.is_file():
        return None
    split = read_json(path)
    if (split.get("format") != SPLIT_FORMAT or set(split.get("cases", {})) != {case.case_id for case in suite.cases}
            or not set(split["cases"].values()) <= {"train", "test"}):
        raise ValueError(f"{path} is not a split of the suite's cases")
    return split


def _write_split(path: Path, split: dict | None) -> None:
    """Record the version's split in a suite directory, or remove a stale one."""
    if split is None:
        (path / SPLIT).unlink(missing_ok=True)
        return
    staged = path / f".{SPLIT}.tmp"
    write_json(staged, split)
    staged.replace(path / SPLIT)


def _existing(output_root: Path, name: str, staged: Path) -> Path | None:
    """The suite directory under `output_root` that already holds the staged suite, file for file, if any."""
    suite = h2r_io.load_suite(staged)
    for path in sorted(output_root.glob(f"*-{name}")):
        manifest = path / "suite.json"
        if (path != staged and manifest.is_file() and read_json(manifest).get("suite_id") == suite.suite_id
                and content(h2r_io.load_suite(path)) == content(suite)):
            return path
    return None


def _refresh_provenance(path: Path, provenance: dict) -> None:
    """Record how an existing suite was generated again (for example from a now clean checkout).

    The provenance is not part of `suite_id`; `created_at` stays the first generation, which names the directory.
    """
    manifest = read_json(path / "suite.json")
    provenance = {**provenance, "created_at": manifest["provenance"].get("created_at", provenance["created_at"])}
    if manifest["provenance"] != provenance:
        staged = path / ".suite.json.tmp"
        write_json(staged, {**manifest, "provenance": provenance})
        staged.replace(path / "suite.json")


def _demo(sequence: tuple) -> Path:
    """Compose the configuration of one sequence (version, dataset, profile, overrides) and preprocess it."""
    from .preprocess import config
    from .preprocess.pipeline import preprocess_human_demo

    version, dataset, profile, overrides = sequence
    return preprocess_human_demo(OmegaConf.to_container(config.profile_config(version, dataset, profile, overrides),
                                                        resolve=True))


def _task(job: tuple) -> Path:
    """Assemble one task (demo, robot, output) from the suite's shared packages."""
    from .evaluation.task import prepare_task

    return prepare_task(*job, embed=False)


def _run(function, items: list, workers: int, report) -> list:
    """`function` of every item, in up to `workers` processes; the results follow the input order.

    The items are independent: each package lands atomically at its own path (demos at a recipe-addressed
    one, with shared CoACD results locked per mesh), so finishing order cannot change any package.
    """
    if workers == 1 or len(items) == 1:
        results = []
        for item in items:
            results.append(function(item))
            report(item)
        return results
    # Spawned workers start clean instead of inheriting the parent's thread pools.
    with ProcessPoolExecutor(min(workers, len(items)), mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = [pool.submit(function, item) for item in items]
        for item, future in zip(items, futures):
            future.add_done_callback(lambda done, item=item: done.cancelled() or done.exception() or report(item))
        try:
            done, _ = wait(futures, return_when=FIRST_EXCEPTION)
            for future in done:
                future.result()  # Raise the first failure without waiting for the remaining items.
            return [future.result() for future in futures]
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise


def prepare_suite(config: dict) -> Path:
    """Preprocess every selected sequence, pair it with each robot and seal the ordered task list.

    Order: datasets as configured, sequences as listed in each dataset's `included`, its segment list
    (`segments`) or the explicit list, robots as configured. Any sequence that fails preprocessing or admission fails the suite.
    Sequences are configured and preprocessed, and then tasks assembled, in up to `workers` processes (null:
    the CPU count, at most 8); each robot is prepared once per set of hands.
    """
    from .preprocess.config import SEGMENT_LIST, segment_records, sequence_groups
    from .robots.model import compose_config as robot_config, prepare_robot

    if (set(config) != {"suite_version", "suite", "output_root", "work_root", "overrides", "workers"}
            or not {"name", "robots", "datasets"} <= set(config["suite"]) <= {"name", "title", "robots", "datasets"}):
        raise ValueError("prepare-suite accepts suite_version, suite {name, title (optional), robots, datasets}, "
                         "output_root, work_root, overrides and workers")
    version = config["suite_version"]
    suite_version_directory(version)
    workers = config["workers"]
    if workers is None:
        workers = min(DEFAULT_WORKERS, os.cpu_count() or 1)
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer or null")
    suite = config["suite"]
    output_root, work = Path(config["output_root"]).resolve(), Path(config["work_root"]).resolve()
    if not suite["robots"] or not suite["datasets"]:
        raise ValueError("A suite needs at least one robot and one dataset")
    output_root.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{suite['name']}-", dir=output_root))
    try:
        sequences = []
        for dataset, selection in suite["datasets"].items():
            profiles = selection
            if selection == "included":
                profiles = sequence_groups(version, dataset)["included"]
            elif selection == SEGMENT_LIST:  # every included segment of the dataset's segment list
                profiles = [name for name, record in segment_records(version, dataset).items()
                            if record["status"] == "included"]
                if not profiles:
                    raise ValueError(f"{version} has no included segments of {dataset}; author its segment list "
                                     f"(preprocess/{dataset}/{SEGMENT_LIST}/) first")
            sequences.extend((dataset, profile) for profile in profiles)
        overrides = [f"output_root={work}", *config["overrides"]]
        demos = _run(_demo, [(version, dataset, profile, overrides) for dataset, profile in sequences], workers,
                     lambda item: print(f"{item[1]}/{item[2]}: demo ready", file=sys.stderr, flush=True))
        robots, jobs = {}, []
        for (dataset, profile), demo in zip(sequences, demos):
            hands = tuple(h2r_io.load_demo(demo).hand_sides)
            shared_demo = _share(demo, staging / "demos" / dataset / profile)
            for name in suite["robots"]:
                if (name, hands) not in robots:
                    robot = prepare_robot({"suite_version": version, "hands": list(hands),
                                           "output_root": str(work / "robots"),
                                           "robot": OmegaConf.to_container(
                                               robot_config(version, [f"robot={name}"]).robot, resolve=True)})
                    robots[name, hands] = _share(robot, staging / "robots" / robot.parent.name)
                jobs.append((shared_demo, robots[name, hands], staging / "tasks" / dataset / profile / name))
        _run(_task, jobs, workers,
             lambda job: print(job[2].relative_to(staging / "tasks").as_posix(), file=sys.stderr, flush=True))
        tasks = [job[2].relative_to(staging).as_posix() for job in jobs]
        created = utc_now()
        manifest = seal_suite(staging, suite["name"], tasks,
                              {**_provenance(suite, version), "created_at": created.isoformat(timespec="seconds")})
        # The split is not part of suite_id: it is recorded beside the task list, from the version directory.
        split = version_split(version, h2r_io.load_suite(staging))
        final = _existing(output_root, suite["name"], staging)
        if final:  # The same files were generated before: keep the first directory.
            shutil.rmtree(staging)
            _refresh_provenance(final, manifest["provenance"])
            h2r_io.load_suite(final)
        else:
            # Named by when it was first generated (UTC) so a listing sorts by age.
            final = output_root / f"{created:%y%m%d-%H%M}-{suite['name']}"
            if final.exists():
                raise FileExistsError(f"{final} holds a different suite generated in the same minute; run again")
            staging.rename(final)
        _write_split(final, split)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return final


RELEASE_FORMAT = "h2r-suite-release-v1"


def released_versions() -> dict[str, dict]:
    """The release record of every frozen suite version."""
    return {version: read_json(suite_version_directory(version) / RELEASE) for version in suite_versions()
            if (suite_version_directory(version) / RELEASE).is_file()}


def released_version(suite_id: str, cases: dict[str, str]) -> str:
    """The released suite version of a result release, given its suite and its `cases` (case_id: task_id).

    The suite must be the whole official suite of the version, and the cases all tasks of one of its robots:
    results are listed per robot, and a table that leaves out cases would pass as complete.
    """
    versions = {version: record for version, record in released_versions().items() if record["suite_id"] == suite_id}
    if not versions:
        raise ValueError(f"Suite {suite_id[:12]} is not a released suite version (evaluate on the whole official "
                         "suite; a suite built for one robot or some datasets has another id)")
    version = min(versions)
    official = versions[version]["cases"]
    different = sorted(case for case, task in cases.items() if official.get(case) != task)
    if different:
        raise ValueError(f"{len(different)} cases are not tasks of suite version {version} (e.g. {different[0]})")
    def robot(case):  # case_id: <dataset>/<sequence>/<robot>
        return "/".join(case.split("/")[2:])

    robots = {robot(case) for case in cases}
    if len(robots) != 1:
        raise ValueError(f"A result release holds one robot, not {', '.join(sorted(robots)) or 'none'}")
    missing = sorted(case for case in official if case not in cases and robot(case) in robots)
    if missing:
        raise ValueError(f"{len(missing)} cases of suite version {version} are left out (e.g. {missing[0]})")
    return version


def overlap(release: dict, others: dict[str, dict]) -> dict[str, dict]:
    """Which tasks and robot packages a release shares with each other release; a record, not a gate."""
    tasks, robots = set(release["cases"].values()), set(release["robots"].values())
    report = {}
    for version, other in sorted(others.items()):
        shared_tasks, shared_robots = tasks & set(other["cases"].values()), robots & set(other["robots"].values())
        report[version] = {"shared_tasks": len(shared_tasks), "new_tasks": len(tasks - shared_tasks),
                           "shared_robots": len(shared_robots), "new_robots": len(robots - shared_robots)}
        if "content" in release and "content" in other:  # A shared task whose files differ between the releases.
            mine = {release["cases"][case]: digest for case, digest in release["content"].items()}
            theirs = {other["cases"][case]: digest for case, digest in other["content"].items()}
            report[version]["changed_tasks"] = sum(mine[task] != theirs[task] for task in shared_tasks)
    return report


def check_suite(suite_path: Path) -> dict:
    """Compare a locally built suite with the release record of its suite version, case by case.

    A suite built from part of a version (e.g. without some datasets) is checked on the cases it holds.
    """
    suite = h2r_io.load_suite(suite_path)
    version = suite.provenance.get("suite_version")
    record = suite_version_directory(version) / RELEASE
    if not record.is_file():
        raise ValueError(f"Suite version {version} is not released: {record} does not exist")
    release = read_json(record)
    official = release["cases"]
    built = {case.case_id: case.task_id for case in suite.cases}
    # Ids name recipes, so they match on any machine. The code and the libraries are compared beside them;
    # `bit_identical` is information only: builds on different processors differ in their last digits.
    recorded = {key: release.get(key) for key in ("code_sha256", "libraries", "content")}
    files = content(suite) if recorded["content"] else {}
    return {"version": version, "official_cases": len(official),
            "matching": sorted(case for case, task in built.items() if official.get(case) == task),
            "different": sorted(case for case, task in built.items() if case in official and official[case] != task),
            "unknown": sorted(case for case in built if case not in official),
            "missing": sorted(case for case in official if case not in built),
            "identical": suite.suite_id == release["suite_id"],
            "same_split": (None if "split_sha256" not in release else
                           (split := suite_split(suite)) is not None and content_hash(split) == release["split_sha256"]),
            "same_code": recorded["code_sha256"] and suite.provenance.get("code_sha256") == recorded["code_sha256"],
            "same_libraries": recorded["libraries"] and suite.provenance.get("libraries") == recorded["libraries"],
            "bit_identical": (sorted(case for case in files if recorded["content"].get(case) == files[case])
                              if recorded["content"] else None)}


def freeze_suite_version(version: str, suite_path: Path) -> tuple[Path, dict]:
    """Freeze a suite version on the formal suite generated from it: write its release.json.

    The suite must come from this version's current directory content (its provenance records the hash),
    from committed sources, and carry the name of the version's suite/default.yaml. Returns the record's
    path and its overlap with every other released version.
    """
    directory = suite_version_directory(version)
    if (directory / RELEASE).exists():
        raise FileExistsError(f"Suite version {version} is already released; a released directory does not change")
    suite = h2r_io.load_suite(suite_path)
    provenance = suite.provenance
    name = OmegaConf.load(directory / "suite" / "default.yaml").name
    if provenance.get("suite_version") != version or suite.name != name:
        raise ValueError(f"{suite.path.name} is not the formal suite {name!r} of version {version}")
    digest = suite_version_sha256(version)
    if provenance.get("suite_version_sha256") != digest:
        raise ValueError(f"suites/{version} changed after {suite.path.name} was generated; generate it again")
    if provenance.get("bench_dirty") is not False or not provenance.get("bench_commit"):
        raise ValueError(f"{suite.path.name} was generated from uncommitted sources; commit and generate it again")
    robots = {}
    for case in suite.cases:
        robot = case.load().robot
        robots[f"{robot.name}-{'-'.join(robot.hands)}"] = robot.robot_id
    release = {"format": RELEASE_FORMAT, "suite_version": version, "name": suite.name, "suite_id": suite.suite_id,
               "cases": {case.case_id: case.task_id for case in suite.cases},
               "robots": dict(sorted(robots.items())), "suite_version_sha256": digest,
               "bench_commit": provenance["bench_commit"], "code_sha256": provenance["code_sha256"],
               "libraries": provenance["libraries"], "content": content(suite),
               "released_on": utc_now().date().isoformat()}
    split = suite_split(suite)
    if split != version_split(version, suite):
        raise ValueError(f"The split of {suite.path.name} does not match suites/{version}; generate it again")
    if split is not None:
        release["split_sha256"] = content_hash(split)
    others = released_versions()
    write_json(directory / RELEASE, release)
    return directory / RELEASE, overlap(release, others)


USAGE = ("Usage: h2r-bench prepare-suite suite_version=<version> [suite=<name>] [overrides]; "
         "add --cfg job [--resolve] to print the composed configuration instead of running")


def main(arguments: list[str]) -> None:
    from hydra import compose, initialize_config_dir

    if {"-h", "--help"} & set(arguments):
        print(USAGE)
        return
    # `--cfg job [--resolve]` prints the configuration without building anything.
    inspect, resolve = "--cfg" in arguments, "--resolve" in arguments
    arguments = [a for i, a in enumerate(arguments)
                 if a not in ("--cfg", "--resolve") and not (i and arguments[i - 1] == "--cfg")]
    try:
        arguments = hydra_overrides(arguments)
    except ValueError as error:
        raise SystemExit(f"{error}\n{USAGE}") from None
    # Compose first and leave Hydra's context: preprocessing and robots compose their own configurations.
    with initialize_config_dir(config_dir=str(config_directory()), version_base="1.3"):
        composed = compose(config_name="prepare_suite", overrides=arguments)
    if inspect:
        print(OmegaConf.to_yaml(composed, resolve=resolve), end="")
        return
    with stdout_to_stderr():  # Library output; stdout holds only the suite directory.
        path = prepare_suite(OmegaConf.to_container(composed, resolve=True))
    print(path)
