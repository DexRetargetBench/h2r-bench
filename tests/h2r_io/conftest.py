"""Fixtures for the loader tests."""

import pytest

import h2r_io.suite

from synthetic import write_demo, write_robot, write_task


@pytest.fixture
def suite(tmp_path):
    """Two tasks sharing one robot package, in the layout that prepare-suite produces."""
    root = tmp_path / "suite"
    write_robot(root / "robots/toy_hand-left-right")
    tasks = []
    for profile in ("clip_b", "clip_a"):
        write_demo(root / f"demos/synthetic/{profile}", profile=profile)
        tasks.append(f"tasks/synthetic/{profile}/toy_hand")
        write_task(root / tasks[-1], f"../../../../demos/synthetic/{profile}", "../../../../robots/toy_hand-left-right")
    h2r_io.suite.seal_suite(root, "toy", tasks, provenance={"note": "synthetic"})
    return root
