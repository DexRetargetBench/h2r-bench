import json
from pathlib import Path

import h2r_io

ROOT = Path(__file__).resolve().parents[1]


def test_example_demo_is_a_sealed_ready_package():
    demo = h2r_io.load_demo(ROOT / "examples/demos/taco/seq_20230930_121")
    assert (demo.reference["dataset"], demo.reference["profile"]) == ("taco", "seq_20230930_121")
    assert json.loads((demo.path / "readiness.json").read_text())["ready"] is True
