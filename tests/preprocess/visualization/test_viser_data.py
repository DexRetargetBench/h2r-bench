from types import SimpleNamespace

from omegaconf import OmegaConf
import pytest

from h2r_io.files import sha256
from h2r_bench.preprocess.visualization.text import english_display, LEGACY_NOTES
from h2r_bench.preprocess.visualization.viser import configuration_markdown


def test_display_translates_legacy_notes_without_changing_saved_file(tmp_path):
    scene = {"gravity_m_s2": [0, 0, -9.81], "table": {"height_m": 1.02}}
    original = {"scene": scene, "evidence": {"notes": list(LEGACY_NOTES)}}
    path = tmp_path / "resolved_config.yaml"
    OmegaConf.save(OmegaConf.create(original), path)
    checksum = sha256(path)
    text = configuration_markdown(SimpleNamespace(path=tmp_path))
    rendered = OmegaConf.to_container(OmegaConf.create(text.split("```yaml\n")[1].split("\n```")[0]))
    assert rendered["scene"] == scene
    assert rendered["evidence"]["notes"] == list(LEGACY_NOTES.values())
    assert sha256(path) == checksum
    with pytest.raises(ValueError, match="English translation"):
        english_display({"evidence": {"note": "尚未翻译的说明"}})
