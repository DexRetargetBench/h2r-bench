import json
import sys

import pytest

from h2r_bench import cli
from h2r_bench.hydra_cli import run_hydra


def test_user_errors_print_one_line_and_decode_errors_keep_their_traceback(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["h2r-bench", "list-suite", str(tmp_path / "missing")])
    with pytest.raises(SystemExit) as exit:
        cli.main()
    assert exit.value.code == 1 and "h2r-bench list-suite: error:" in capsys.readouterr().err
    (tmp_path / "release").mkdir()
    (tmp_path / "release/release.json").write_text("{")
    monkeypatch.setattr(sys, "argv", ["h2r-bench", "show-release", str(tmp_path / "release")])
    with pytest.raises(json.JSONDecodeError):
        cli.main()


def test_hydra_options_may_follow_the_overrides(tmp_path, monkeypatch, capsys):
    (tmp_path / "entry.yaml").write_text("value: 1\n")
    seen = []
    monkeypatch.chdir(tmp_path)
    run_hydra("demo", tmp_path, "entry", lambda cfg: seen.append(cfg.value),
              ["value=2", "hydra.run.dir=.", "hydra.output_subdir=null"])
    assert seen == [2]
    capsys.readouterr()
    run_hydra("demo", tmp_path, "entry", lambda cfg: seen.append(cfg.value), ["value=3", "--cfg", "job"])
    assert seen == [2] and "value: 3" in capsys.readouterr().out
