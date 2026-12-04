"""Command entry points for demonstration preprocessing and viewing."""

import logging
import sys

from omegaconf import DictConfig, OmegaConf

from ..config import config_directory, suite_version_directory
from . import datasets

SELECTION = ("suite_version", "dataset", "profile", "batch")
USAGE = ("Usage: preprocess-human-demo suite_version=<version> dataset=<name> profile=<name> [overrides], "
         "or suite_version=<version> dataset=<name> batch=true for every included sequence; "
         "add --cfg job [--resolve] to print the composed configuration instead of running")


def selected_profiles(arguments: list[str]) -> tuple[str, str, list[str], list[str]]:
    """Split the version/dataset/profile selection from ordinary configuration overrides."""
    from .config import sequence_groups

    options = dict(a.split("=", 1) for a in arguments if a.split("=", 1)[0] in SELECTION)
    overrides = [a for a in arguments if a.split("=", 1)[0] not in SELECTION]
    dataset, profile, batch = options.get("dataset"), options.get("profile"), options.get("batch", "false")
    if dataset not in datasets.NAMES or batch not in ("true", "false") or (batch == "true") == (profile is not None):
        raise SystemExit(USAGE)
    if any(a.lstrip("+").startswith(("subject=", "sequence=")) for a in overrides):
        raise SystemExit("The profile fixes its source sequence; select another one with profile=<name>")
    version = options.get("suite_version")
    try:
        suite_version_directory(version)
    except ValueError as error:
        raise SystemExit(f"{error}\n{USAGE}") from None
    groups = sequence_groups(version, dataset)
    if batch == "true":
        if not groups["included"]:
            raise SystemExit(f"No included sequences for {dataset}")
        return version, dataset, list(groups["included"]), overrides
    category = next((name for name, profiles in groups.items() if profile in (profiles or [])), None)
    # OakInk2's `source` profile exports an unlisted sequence without physics, for inspection.
    if category != "included" and not (dataset == "oakink2" and profile == "source"):
        raise SystemExit(f"Sequence is not listed in {version}/preprocess/{dataset}/sequences.yaml: {profile}"
                         if category is None else f"Sequence not currently included ({category}): {profile}")
    return version, dataset, [profile], overrides


def preprocess(arguments: list[str]) -> None:
    from ..console import stdout_to_stderr
    from .config import profile_config
    from .pipeline import preprocess_human_demo

    logging.basicConfig(level=logging.INFO, format="[%(asctime)s][%(name)s][%(levelname)s] - %(message)s")
    # `--cfg job [--resolve]` inspects the configuration without reading any source data.
    inspect, resolve = "--cfg" in arguments, "--resolve" in arguments
    arguments = [a for i, a in enumerate(arguments)
                 if a not in ("--cfg", "--resolve") and not (i and arguments[i - 1] == "--cfg")]
    version, dataset, profiles, overrides = selected_profiles(arguments)
    for profile in profiles:
        # Each profile is composed independently; no state leaks between sequences.
        config = profile_config(version, dataset, profile, overrides)
        if inspect:
            print(OmegaConf.to_yaml(config, resolve=resolve), end="---\n" if profile != profiles[-1] else "")
        else:
            with stdout_to_stderr():  # Library output; stdout holds only the demo directories.
                path = preprocess_human_demo(OmegaConf.to_container(config, resolve=True))
            print(path, flush=True)


def view(arguments: list[str]) -> None:
    import hydra

    @hydra.main(config_path=str(config_directory()), config_name="view_human_demo", version_base="1.3")
    def run(cfg: DictConfig):
        from .visualization.viser import serve
        serve(OmegaConf.to_container(cfg, resolve=True))

    original = sys.argv
    try:
        sys.argv = [original[0], *arguments]
        run()
    finally:
        sys.argv = original


def main(command: str, arguments: list[str]) -> None:
    (preprocess if command == "preprocess-human-demo" else view)(list(arguments))
