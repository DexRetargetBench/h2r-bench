"""Shared YAML defaults and strict validation of video settings."""

import math
from pathlib import Path

from omegaconf import OmegaConf
from omegaconf.errors import OmegaConfBaseException

from ...config import config_directory


def resolve_video_config(value=None):
    value = {} if value is None else value
    if not isinstance(value, dict):
        raise ValueError("video configuration must be a mapping")
    directory = config_directory() / "evaluation/video"
    defaults = OmegaConf.load(directory / "default.yaml")
    groups = OmegaConf.to_container(defaults.pop("defaults"))
    default_name = next(item["appearance"] for item in groups if isinstance(item, dict) and "appearance" in item)
    appearance = value.get("appearance", {})
    name = appearance.get("name", default_name) if isinstance(appearance, dict) else None
    if name not in ("diagnostic", "presentation"):
        raise ValueError("Invalid video.appearance.name")
    # The same two YAML files are composed by Hydra for both command-line entries.
    defaults.appearance = OmegaConf.load(directory / f"appearance/{name}.yaml")
    OmegaConf.set_struct(defaults, True)
    try:
        result = OmegaConf.to_container(OmegaConf.merge(defaults, value), resolve=True)
    except OmegaConfBaseException as error:
        raise ValueError(f"Invalid video configuration: {error}") from error
    _validate(result)
    for mapping, key in ((result["appearance"], "asset_root"), (result["references"]["robot_hand"], "path")):
        if mapping[key] is not None:
            mapping[key] = str(Path(mapping[key]).expanduser().resolve())
    return result


def validate_appearance_choice(video):
    """The name only records the Hydra group selected on the command line."""
    from hydra.core.hydra_config import HydraConfig

    selected = HydraConfig.get().runtime.choices["video/appearance"]
    if (not OmegaConf.is_dict(video) or not OmegaConf.is_dict(video.get("appearance"))
            or video.appearance.get("name") != selected):
        raise ValueError("Select video/appearance=diagnostic|presentation; "
                         "video.appearance.name records the selected group")


def validate_robot_reference(config, task):
    """Check an explicitly enabled reference before physics or video output starts."""
    robot = config["references"]["robot_hand"]
    if robot["enabled"]:
        from .robot_reference import RobotReference

        RobotReference(robot["path"], task, robot["sides"])


def _validate(value):
    def number(x, name, minimum=None):
        if (type(x) not in (int, float) or not math.isfinite(x)
                or (minimum is not None and x < minimum)):
            raise ValueError(f"Invalid video.{name}")

    def color(x, name, size):
        if not isinstance(x, list) or len(x) != size:
            raise ValueError(f"video.{name} must have {size} values")
        for channel in x:
            number(channel, name, 0)
            if channel > 1:
                raise ValueError(f"video.{name} must be in [0, 1]")

    if type(value["enabled"]) is not bool:
        raise ValueError("video.enabled must be boolean")
    for key in ("width", "height"):
        if type(value[key]) is not int or value[key] < 2 or value[key] % 2:
            raise ValueError(f"video.{key} must be a positive even integer")
    number(value["terminal_hold_s"], "terminal_hold_s", 0)
    camera = value["camera"]
    if not isinstance(camera, dict):
        raise ValueError("video.camera must be a mapping")
    for key in ("elevation", "azimuth"):
        number(camera[key], f"camera.{key}")
    if camera["distance"] is not None:
        number(camera["distance"], "camera.distance", 1e-6)
    if camera["lookat"] is not None:
        if not isinstance(camera["lookat"], list) or len(camera["lookat"]) != 3:
            raise ValueError("video.camera.lookat must be null or xyz")
        for x in camera["lookat"]:
            number(x, "camera.lookat")
    references = value["references"]
    if not isinstance(references, dict):
        raise ValueError("video.references must be a mapping")
    for name, layer in references.items():
        if not isinstance(layer, dict) or type(layer["enabled"]) is not bool:
            raise ValueError(f"Invalid video.references.{name}")
        color(layer["rgba"], f"references.{name}.rgba", 4)
        if name != "object":
            sides = layer["sides"]
            if name == "human_hand" and sides is None:
                continue
            if (not isinstance(sides, list) or not sides or any(s not in ("left", "right") for s in sides)
                    or len(sides) != len(set(sides))):
                raise ValueError(f"Invalid video.references.{name}.sides")
    appearance = value["appearance"]
    if appearance["texture"] not in ("off", "original"):
        raise ValueError("video.appearance.texture must be 'off' or 'original'; quote 'off' in YAML")
    for path in (appearance["asset_root"], references["robot_hand"]["path"]):
        if path is not None and (not isinstance(path, str) or not path.strip()):
            raise ValueError("video resource paths must be nonempty strings or null")
    color(appearance["background_rgb"], "appearance.background_rgb", 3)
    if not isinstance(appearance["headlight"], dict):
        raise ValueError("video.appearance.headlight must be a mapping")
    for name, rgb in appearance["headlight"].items():
        color(rgb, f"appearance.headlight.{name}", 3)
