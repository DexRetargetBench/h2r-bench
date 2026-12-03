"""Common initial-frame collision rejection and named diagnostic evidence."""


class InitialCollisionError(ValueError):
    def __init__(self, threshold_m, collisions):
        self.diagnostics = {"threshold_m": float(threshold_m), "collisions": collisions}
        pairs = "; ".join(
            f"{c['body_a']} [{c['geom_a']}] <-> {c['body_b']} [{c['geom_b']}]: "
            f"{c['penetration_m'] * 1000:.3f} mm" for c in collisions)
        super().__init__(f"Initial-frame collision exceeds {threshold_m * 1000:g} mm: {pairs}")


def check_initial_collisions(model, data, threshold_m):
    """Check every enabled contact, retaining the deepest point of each geom pair."""
    pairs = {}
    for contact in data.contact:
        if contact.dist >= -threshold_m:
            continue
        a, b = sorted((int(contact.geom1), int(contact.geom2)))
        depth = float(-contact.dist)
        if (a, b) in pairs and pairs[a, b]["penetration_m"] >= depth:
            continue
        pairs[a, b] = {
            "body_a": model.body(int(model.geom_bodyid[a])).name or f"body-{model.geom_bodyid[a]}",
            "geom_a": model.geom(a).name or f"geom-{a}",
            "body_b": model.body(int(model.geom_bodyid[b])).name or f"body-{model.geom_bodyid[b]}",
            "geom_b": model.geom(b).name or f"geom-{b}",
            "penetration_m": depth, "position_m": contact.pos.tolist(),
        }
    if pairs:
        raise InitialCollisionError(threshold_m, sorted(pairs.values(), key=lambda c: -c["penetration_m"]))
