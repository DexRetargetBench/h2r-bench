"""Nominal rigid-body physics, always about COM in the part's local frame."""

import numpy as np


def vector(value, size: int, label: str) -> np.ndarray:
    result = np.asarray(value, dtype=float)
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError(f"{label} must contain {size} finite numbers")
    return result


def validate_inertia(part: dict) -> None:
    mass = part["mass_kg"]
    inertia = np.asarray(part["inertia_kg_m2"], dtype=float)
    vector(part["com_m"], 3, "COM")
    if not np.isfinite(mass) or mass <= 0:
        raise ValueError("Body mass must be positive and finite")
    if (inertia.shape != (3, 3) or not np.isfinite(inertia).all()
            or not np.allclose(inertia, inertia.T, rtol=0, atol=1e-12)):
        raise ValueError("Inertia must be a finite symmetric 3x3 tensor about COM")
    principal = np.linalg.eigvalsh(inertia)
    if principal[0] <= 0 or principal[2] > principal[0] + principal[1] + 1e-12:
        raise ValueError("Inertia must be positive definite and physically realizable")


def complete_part(mesh, source: dict, density: float, mode: str = "source",
                  mass_scale: float = 1.0, *, geometry_scale: float = 1.0) -> dict:
    """Preserve known inertials; estimate missing values only from a valid solid.

    Adapted from physics-retarget-bench/postprocess_human_demo/object_physics.py.
    Convex collision pieces must never be passed as the material geometry.
    The mesh is already scaled. Source COM and inertia refer to unscaled geometry;
    transform them at fixed mass before inferring any missing values from the mesh.
    """
    if mode not in {"source", "density"}:
        raise ValueError("Object physics mode must be source or density")
    if not np.isfinite(density) or density <= 0 or not np.isfinite(mass_scale) or mass_scale <= 0:
        raise ValueError("Density and mass_scale must be positive and finite")
    if not np.isfinite(geometry_scale) or geometry_scale <= 0:
        raise ValueError("geometry_scale must be positive and finite")
    result = dict(source) if mode == "source" else {}
    for field, factor in (("com_m", geometry_scale), ("inertia_kg_m2", geometry_scale**2)):
        if result.get(field) is not None:
            result[field] = (np.asarray(result[field], dtype=float) * factor).tolist()
    fields = ("mass_kg", "com_m", "inertia_kg_m2")
    origins = {key: source.get("provenance", "external_asset") for key in fields if result.get(key) is not None}
    if any(result.get(key) is None for key in fields):
        import trimesh

        solid = mesh.copy()
        solid.process()
        # Preserve inward cavity surfaces; do not flip disconnected shells independently.
        if solid.is_watertight and not solid.is_winding_consistent:
            components = trimesh.graph.connected_components(solid.face_adjacency, nodes=np.arange(len(solid.faces)))
            if len(components) == 1:
                trimesh.repair.fix_winding(solid)
        if solid.is_watertight and solid.is_winding_consistent and solid.volume < 0:
            solid.invert()
        if not solid.is_volume or not np.isfinite(solid.volume) or solid.volume <= 0:
            raise ValueError("Missing inertia requires a closed, oriented positive-volume material mesh")
        center = solid.center_mass
        if result.get("com_m") is not None and not np.allclose(result["com_m"], center, atol=1e-8):
            raise ValueError("Uniform-density inference contradicts the supplied COM")
        if result.get("inertia_kg_m2") is not None and result.get("com_m") is None:
            raise ValueError("Existing inertia requires an explicit COM")
        mass = result.get("mass_kg")
        unit_inertia = solid.moment_inertia / solid.volume
        if mass is None and result.get("inertia_kg_m2") is not None:
            inertia = np.asarray(result["inertia_kg_m2"])
            mass = float(np.sum(inertia * unit_inertia) / np.sum(unit_inertia**2))
            if not np.allclose(inertia, unit_inertia * mass, rtol=1e-5, atol=1e-15):
                raise ValueError("Supplied inertia does not describe uniform material density")
        mass = density * solid.volume if mass is None else mass
        computed = {"mass_kg": float(mass), "com_m": center.tolist(),
                    "inertia_kg_m2": (unit_inertia * mass).tolist()}
        for key in fields:
            if result.get(key) is None:
                result[key] = computed[key]
                origins[key] = "derived_from_material_mesh"
        result["density_kg_m3"] = float(mass / solid.volume)
    else:
        result["density_kg_m3"] = None  # An imported tensor does not identify material density.
    result["mass_kg"] = float(result["mass_kg"] * mass_scale)
    result["inertia_kg_m2"] = (np.asarray(result["inertia_kg_m2"]) * mass_scale).tolist()
    if result["density_kg_m3"] is not None:
        result["density_kg_m3"] *= mass_scale
    result["origins"] = origins
    result["mass_scale"] = mass_scale
    result["geometry_scale"] = geometry_scale
    validate_inertia(result)
    return result


def resolve_joint(source: dict, settings: dict, q: np.ndarray) -> dict:
    result = {"armature": 0.0, **source}
    for key, value in settings.items():
        if value is not None:
            result[key] = value
    limits = vector(result["limits_rad"], 2, "joint limits")
    if limits[0] >= limits[1]:
        raise ValueError("Joint lower limit must be smaller than upper limit")
    bad = np.flatnonzero((q < limits[0] - 1e-7) | (q > limits[1] + 1e-7))
    if len(bad):
        raise ValueError(f"Source frame {bad[0]} violates joint limits: {q[bad[0]]}, {limits}")
    for key in ("friction", "damping", "armature", "stiffness"):
        value = result.get(key, 0.0) if key == "stiffness" else result[key]
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"Joint {key} must be finite and nonnegative")
    if result.get("stiffness", 0.0) > 0 and "springref_rad" not in result:
        raise ValueError("A passive joint spring requires an explicit springref_rad")
    if "springref_rad" in result and not np.isfinite(result["springref_rad"]):
        raise ValueError("Joint springref_rad must be finite")
    result["limits_rad"] = limits.tolist()
    return result
