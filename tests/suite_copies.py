"""Temporary copies of a suite version for tests that need a configuration no released version has."""

from contextlib import contextmanager
import shutil

from omegaconf import OmegaConf
import pytest

VERSION = "v0.1"


@contextmanager
def by_task_suites(root):
    """Suite versions in which VERSION packages its virtual wrist by task (hand_selection: by_task).

    No robot of a supported suite version is packaged by task; tests of single-hand packages use this
    copy of VERSION under `root`, with the real shared meshes.
    """
    import h2r_bench.config
    import h2r_bench.robots.model

    shutil.copytree(h2r_bench.config.suites_directory() / VERSION, root / VERSION)
    (root / "_meshes").symlink_to(h2r_bench.config.suites_directory() / "_meshes")
    path = root / VERSION / "robot" / "vw_free_sharpa_wave.yaml"
    path.write_text(path.read_text().replace("\nhand_selection: all", "\nhand_selection: by_task", 1))
    assert OmegaConf.load(path).hand_selection == "by_task"
    with pytest.MonkeyPatch.context() as patch:
        for module in (h2r_bench.config, h2r_bench.robots.model):
            patch.setattr(module, "suites_directory", lambda: root)
        yield root
