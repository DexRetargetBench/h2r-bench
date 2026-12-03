"""Load runtime settings for native engines; MuJoCo/MJWarp use the sealed MJCF."""

import hashlib

from omegaconf import OmegaConf

from h2r_io.files import content_hash
from ...config import config_directory


def _fields(value, expected, label):
    if not isinstance(value, dict) or set(value) != set(expected):
        raise ValueError(f"{label} requires exactly these fields: {sorted(expected)}")


def _validate(simulator, config):
    if simulator == "motrix":
        _fields(config, {"solver"}, "motrix")
        if config["solver"] != "PGS":
            raise ValueError("Motrix evaluation currently supports solver: PGS")
        return

    raise ValueError(f"No native backend configuration for {simulator!r}")


def load_backend_config(simulator):
    """Return resolved settings plus source and content hashes for the run audit."""
    if simulator not in {"motrix"}:
        raise ValueError(f"No native backend configuration for {simulator!r}")
    relative = f"evaluation/backends/{simulator}.yaml"
    source = (config_directory() / relative).read_bytes()
    config = OmegaConf.to_container(OmegaConf.create(source.decode("utf-8")),
                                   resolve=True, throw_on_missing=True)
    _validate(simulator, config)
    return {"source": f"conf/{relative}", "source_sha256": hashlib.sha256(source).hexdigest(),
            "parameters": config, "sha256": content_hash({"simulator": simulator, "parameters": config})}
