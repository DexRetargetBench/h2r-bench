from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import sys

import pytest

from h2r_bench.cli import main
from h2r_bench.evaluation import layout


def test_batch_uses_utc_and_preserves_same_second_runs(tmp_path, monkeypatch):
    class Clock(datetime):
        @classmethod
        def now(cls, tz):
            return datetime(2026, 7, 15, 4, 30, 25, tzinfo=timezone.utc).astimezone(tz)

    monkeypatch.setattr(layout, "datetime", Clock)
    with ThreadPoolExecutor(max_workers=4) as pool:
        batches = list(pool.map(lambda _: layout.create_batch("box-dev", tmp_path), range(4)))
    prefix = "20260715-043025-box-dev"
    assert sorted(p.name for p in batches) == [prefix, *(f"{prefix}-{i:02d}" for i in range(2, 5))]
    assert all(json.loads((b / "evaluation_set.json").read_text())["created_at"].endswith("+00:00") for b in batches)


def test_output_selection_rejects_ambiguous_or_escaping_paths(tmp_path):
    batch = layout.create_batch(root=tmp_path)
    for name in ("../outside", "/absolute", "nested/name", ""):
        with pytest.raises(ValueError, match="Directory names"):
            layout.resolve_output(None, batch, "rollouts", name)
    with pytest.raises(ValueError, match="output alone"):
        layout.resolve_output(tmp_path / "explicit", batch, "reports")
    with pytest.raises(ValueError, match="existing batch"):
        layout.resolve_output(None, None, "reports")
    with pytest.raises(ValueError, match="evaluation batch"):
        layout.resolve_output(None, tmp_path, "reports")
    original = layout.resolve_output(None, batch, "reports")
    original.mkdir()
    assert layout.resolve_output(None, batch, "reports") != original


def test_cli_routes_batch_outputs_without_loading_a_simulator(tmp_path, monkeypatch):
    from h2r_bench.evaluation import server

    batch = layout.create_batch(root=tmp_path)
    outputs = []
    monkeypatch.setattr(server, "serve", lambda *args, **kwargs: outputs.append(args[3]) or {
        "status": "finished", "seeds": [11], "episodes": {"seed-11": {"reason": "target_end"}}})
    monkeypatch.setattr(sys, "argv", ["h2r-bench", "evaluate-server", "task=task", "seeds=[11]", "socket=eval.sock",
                                      f"batch={batch}", "name=example"])
    main()
    assert outputs == [batch / "rollouts" / "example"]
