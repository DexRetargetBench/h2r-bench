"""Backend settings must be explicit, validated and reproducibly identified."""

from omegaconf import OmegaConf
import pytest

from h2r_bench.evaluation.backends import backend_config


@pytest.fixture
def configs(tmp_path, monkeypatch):
    source = backend_config.config_directory() / "evaluation/backends"
    target = tmp_path / "evaluation/backends"
    target.mkdir(parents=True)
    (target / "motrix.yaml").write_bytes((source / "motrix.yaml").read_bytes())
    monkeypatch.setattr(backend_config, "config_directory", lambda: tmp_path)
    return target


def test_resolved_identity_ignores_yaml_comments_but_tracks_settings(configs):
    path = configs / "motrix.yaml"
    before = backend_config.load_backend_config("motrix")
    path.write_text(path.read_text() + "\n# No change to physics.\n")
    commented = backend_config.load_backend_config("motrix")
    assert before["sha256"] == commented["sha256"]
    assert before["source_sha256"] != commented["source_sha256"]
    path.write_text("solver: PGS\n")
    same = backend_config.load_backend_config("motrix")
    assert same["sha256"] == before["sha256"]


@pytest.mark.parametrize("config", [
    {},
    {"solver": "PGS", "timestep": .01},
    {"solver": "Newton"},
])
def test_rejects_missing_unknown_or_unsupported_settings(configs, config):
    OmegaConf.save(OmegaConf.create(config), configs / "motrix.yaml")
    with pytest.raises(ValueError):
        backend_config.load_backend_config("motrix")
