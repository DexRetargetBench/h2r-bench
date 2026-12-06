import re
import shutil

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
import pytest
import yaml

from h2r_bench.config import suite_version_directory
from h2r_bench.preprocess import config, pipeline
from h2r_bench.preprocess.cli import main
from h2r_bench.preprocess.config import check_keys, configuration_history, flatten, preprocess_directory
from h2r_bench.preprocess.scene import validate_settings
from h2r_io.files import sha256

VERSION = "v0.2"  # Tests name one suite version explicitly.

DATASETS = ("arctic", "oakink2", "hot3d", "taco", "dexterhand")
ARCTIC = "+arctic/sequences@_global_=s01-box_use_01"
OAKINK2 = "+oakink2/sequences@_global_=scene_01__A005++seq__529d7c756240d5a9d5b3__2023-04-24-18-30-05__st06"
# Set per sequence: where the table and any authored supports are. Every other scene setting is shared.
SEQUENCE_GEOMETRY = ("table.center_xy_m", "table.size_xy_m", "table.height_m", "supports")


def categories(dataset):
    return OmegaConf.to_container(OmegaConf.load(preprocess_directory(VERSION) / dataset / "sequences.yaml"))


def resolved(*overrides):
    return OmegaConf.to_container(config.compose_config(VERSION, overrides), resolve=True)


@pytest.mark.parametrize("dataset", DATASETS)
def test_included_sequences_are_valid_and_use_the_common_scene_physics(dataset):
    """No dataset or sequence overrides scene_defaults.yaml; an override needs the owner's explicit request."""
    def shared(scene):
        return {k: v for k, v in flatten(scene).items() if not k.startswith(SEQUENCE_GEOMETRY)}

    with initialize_config_dir(config_dir=str(preprocess_directory(VERSION)), version_base="1.3"):
        common = shared(OmegaConf.to_container(compose(config_name="scene_defaults").scene, resolve=True))
    for profile in categories(dataset)["included"]:
        cfg = resolved(f"+{dataset}/sequences@_global_={profile}")
        assert shared(cfg["scene"]) == common, profile
        check_keys(cfg)
        validate_settings(cfg["scene"])


def test_shared_physics_defaults_keep_their_source(tmp_path, monkeypatch):
    root = tmp_path / VERSION
    shutil.copytree(suite_version_directory(VERSION), root)
    monkeypatch.setattr(config, "preprocess_directory", lambda version: root / "preprocess")
    path = root / "physics/mujoco.yaml"
    defaults = OmegaConf.load(path)
    defaults.iterations = 37
    OmegaConf.save(defaults, path)
    history = configuration_history(resolved(ARCTIC))
    assert history["fields"]["scene.iterations"] == [
        {"layer": "physics_default", "file": "../physics/mujoco.yaml", "value": 37}]
    assert {"file": "../physics/mujoco.yaml", "sha256": sha256(path)} in history["config_files"]


def test_runtime_override_is_traced_after_its_authored_layers():
    cfg = resolved("+arctic/sequences@_global_=s06-laptop_use_01_retake", "hinge.friction=0")
    history = configuration_history(cfg)["fields"]["hinge.friction"]
    assert [(item["layer"], item["value"]) for item in history] == [
        ("dataset_default", 0.), ("sequence", .15), ("runtime_override", 0)]


@pytest.mark.parametrize("override,match", [
    *((f"++{path}=3.0", f"Unknown configuration field: {re.escape(path)}$") for path in (
        "scene.contact.frictoin", "physical.bodise", "physical.bodies.o02_0032_00001.mess_kg",
        "physical.joints.tongs_hinge.stiffnes", "physical.validation.max_fk_rotaion_deg",
        "collision_overrides.target.thresold")),
    ('reference_only="false"', "reference_only must be a boolean"),
])
def test_unknown_fields_and_string_booleans_are_rejected(override, match):
    with pytest.raises(ValueError, match=match):
        check_keys(resolved(OAKINK2, override))


@pytest.mark.parametrize("scales", [None, {"target": 0}, {"target": float("nan")}, {"target": True},
                                    {"target": "1.15"}, {"": 1}])
def test_object_scales_reject_invalid_values(scales):
    cfg = resolved(ARCTIC)
    cfg["object_scales"] = scales
    with pytest.raises(ValueError, match="object_scales"):
        check_keys(cfg)


def test_object_provenance_must_match_loaded_object_defaults():
    cfg = resolved("+hot3d/sequences@_global_=P0001_9b6feab7_seg017")
    cfg["object_profile"] = "unused_or_wrong_object"
    for check in (check_keys, configuration_history):
        with pytest.raises(ValueError, match="object_profile must match"):
            check(cfg)


def test_cli_accepts_only_one_listed_included_profile(monkeypatch):
    monkeypatch.setattr(pipeline, "preprocess_human_demo", lambda _: pytest.fail("Unexpected preprocessing"))
    for dataset in DATASETS:
        for category, profiles in categories(dataset).items():
            for profile in profiles if category != "included" else []:
                with pytest.raises(SystemExit, match=rf"not currently included \({category}\)"):
                    main("preprocess-human-demo", [f"suite_version={VERSION}", f"dataset={dataset}", f"profile={profile}"])
    included = categories("taco")["included"][0]
    for arguments, match in [
        (["profile=seq_unlisted"], "not listed"),
        ([f"profile={included}", "sequence=other"], "fixes its source sequence"),
        ([f"profile={included}", "batch=true"], "Usage"),
        (['batch="false"'], "Usage"),
        (["batch=1"], "Usage"),
        ([], "Usage"),
    ]:
        with pytest.raises(SystemExit, match=match):
            main("preprocess-human-demo", [f"suite_version={VERSION}", "dataset=taco", *arguments])
    # The suite version is always named; there is no default.
    for arguments, match in [([], "No suite version given"), (["suite_version=v9.9"], "Unknown suite version 'v9.9'")]:
        with pytest.raises(SystemExit, match=rf"{match}.*Available: .*{re.escape(VERSION)}"):
            main("preprocess-human-demo", [*arguments, "dataset=taco", f"profile={included}"])


def test_batch_runs_every_included_profile_and_cfg_only_prints_it(monkeypatch, capsys):
    seen = []
    monkeypatch.setattr(pipeline, "preprocess_human_demo", lambda cfg: seen.append(cfg["profile"]))
    included = categories("taco")["included"]
    main("preprocess-human-demo", [f"suite_version={VERSION}", "dataset=taco", "batch=true"])
    assert seen == included
    capsys.readouterr()
    main("preprocess-human-demo", [f"suite_version={VERSION}", "dataset=taco", "batch=true", "--cfg", "job"])
    assert [doc["profile"] for doc in yaml.safe_load_all(capsys.readouterr().out)] == included
    assert seen == included


@pytest.mark.parametrize("dataset", DATASETS)
def test_sequence_lists_cover_every_profile_and_object_file(dataset):
    root = preprocess_directory(VERSION) / dataset
    listed = [profile for entries in categories(dataset).values() for profile in entries]
    assert len(listed) == len(set(listed))
    used = set()
    for path in (root / "sequences").rglob("*.yaml"):
        profile = path.relative_to(root / "sequences").with_suffix("").as_posix()
        assert profile in listed or (dataset, profile) == ("oakink2", "source")
        for entry in OmegaConf.to_container(OmegaConf.load(path)).get("defaults", []):
            names = entry.get(f"/{dataset}/objects@_global_", []) if isinstance(entry, dict) else []
            used.update(names if isinstance(names, list) else [names])
    assert used == {p.stem for p in (root / "objects").glob("*.yaml")}
