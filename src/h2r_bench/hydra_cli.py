"""Run a Hydra task function as an `h2r-bench` subcommand."""

import sys

import hydra


def run_hydra(command, config_directory, config_name, function, arguments):
    """Call `function(cfg)` with the configuration `config_name` and the command-line `arguments`.

    Hydra reads its command line from sys.argv, which is replaced for the call. `--help` names the subcommand.
    """
    main = hydra.main(config_path=str(config_directory), config_name=config_name, version_base="1.3")(function)
    previous = sys.argv
    try:
        # Hydra takes overrides as one block, so this one goes right after the user's last override.
        at = max((i + 1 for i, a in enumerate(arguments) if "=" in a and not a.startswith("-")), default=0)
        app = f"hydra.help.app_name='h2r-bench {command}'"
        sys.argv = [previous[0], *arguments[:at], app, *arguments[at:]]
        main()
    finally:
        sys.argv = previous
