"""Bind source quality, smoothing and geometry reports to a portable reference."""

import numpy as np

from h2r_io.files import sha256, write_json
from .quality import detect, detect_output, events, resample_quality
from .smoothing import smooth

VERSION = "h2r-processing-v1"  # One processing contract for every dataset.
FILES = ("source_reference.json", "source_reference.npz", "quality.json", "quality.npz",
         "support.json", "collisions.json", "collisions.npz", "readiness.json")


def process(reference, native, config):
    objects = reference["object_geometry"]["part_order"]
    audit = config["quality"]["source_audit"]
    quality, report = detect(native, objects, audit)
    processed, dependencies, smoothing = smooth(native, objects, quality, config["smoothing"])
    after_data, after = detect(processed, objects, {**audit, "reviews": []})
    quality["processed_state"] = after_data["source_state"]
    quality["processed_reason"] = after_data["source_reason"]
    report.update(smoothing=smoothing, processed_events=after["events"], events=events(quality, report["channels"]))
    return processed, quality, dependencies, report


def write_reports(path, source_ref, raw, reference, output, quality, dependencies, report,
                  support, collisions, scene, config):
    """Write the source reference and the quality, support, collision and readiness reports."""
    provenance = resample_quality(quality, output["source_time_s"], dependencies)
    source_objects = source_ref["object_geometry"]["part_order"]
    for fixed in scene.get("structure", {}).get("fixed_bodies", {}).values():
        j = source_objects.index(fixed["source_id"])
        columns = slice(2*j, 2*j+2)
        for key in ("output_state", "output_reason", "output_source_ranges"):
            provenance[key][:, columns] = provenance[key][fixed["freeze_frame_idx"], columns].copy()
    quality.update({"source_dependency_state": provenance["output_state"],
                    "source_dependency_reason": provenance["output_reason"],
                    "source_interval_events": provenance["output_interval_reason"],
                    "source_dependency_ranges": provenance["output_source_ranges"],
                    "smoothing_source_ranges": dependencies})
    objects = [reference["object_geometry"]["source_ids"][n] for n in reference["object_geometry"]["part_order"]]
    output_quality, output_report = detect_output(output, objects, config["quality"],
                                                 scene["parameter_sources"]["fields"])
    quality.update(output_quality)
    output_report.update(source_audit=report, smoothing=report["smoothing"])
    np.savez_compressed(path / "source_reference.npz", **raw)
    write_json(path / "source_reference.json", {**source_ref,
        "array_sha256": sha256(path / "source_reference.npz"), "scope": "unfiltered native parameters; coordinates as declared in this file"})
    np.savez_compressed(path / "quality.npz", **quality)
    output_report["array_sha256"] = sha256(path / "quality.npz")
    write_json(path / "quality.json", output_report)
    write_json(path / "support.json", support)
    collision_report, collision_arrays = collisions
    np.savez_compressed(path / "collisions.npz", **collision_arrays)
    collision_report["array_sha256"] = sha256(path / "collisions.npz")
    collision_report.setdefault("inputs", {}).update(reference_sha256=sha256(path / "reference.npz"),
                                                     quality_sha256=sha256(path / "quality.npz"))
    write_json(path / "collisions.json", collision_report)
    reasons, warnings = [], []
    structure = scene.get("structure")
    admission = config["quality"]["admission"]
    if structure is None:
        reasons.append("source_reference_only")
    else:
        scored = {structure["bodies"][n]["source_id"] for n in structure["scoring_parts"]}
        scored_entities = {f"object:{o}" for o in scored}
        required = np.zeros_like(quality["pose_reliable"])
        required[0] = True  # All exported objects initialize the task.
        for j, name in enumerate(output_report["entity_ids"]):
            if name in scored_entities:
                required[:, j] = True
        for layer in ("pose", "velocity"):
            bad = required & ~quality[f"{layer}_reliable"]
            destination = reasons if admission[f"require_reliable_{layer}"] else warnings
            destination.extend(f"unreliable_required_{layer}:{name}" for j, name in enumerate(output_report["entity_ids"])
                               if bad[:, j].any())
        if admission["source_warnings_block"] and (quality["source_state"].any() or quality["source_edge_reason"].any()):
            reasons.append("source_audit_warning")
        changed = any(not c["within_budget"] or c["failed_frames"] for c in report["smoothing"]["channels"])
        if changed:
            (reasons if config["smoothing"]["validation"]["changes_block_admission"] else warnings).append("smoothing_change_budget")
        if support["unresolved"]:
            reasons.append("unresolved_support")
        if config["support"]["rest_checks_enabled"] and any(not r["passed"] for r in support.get("rest_checks", [])):
            reasons.append("unstable_authored_rest_state")
        if not scene["validation"]["passed"] or any(not r["passed"] for r in scene["output_fk"].values()):
            reasons.append("output_scene_validation")
        if config["collision_check"]["enabled"] and not collision_report["passed"]:
            reasons.append("output_collisions")
        if structure["joints"] and report["smoothing"]["parameters"]["enabled"]:
            reasons.append("hinge_smoothing_requires_explicit_unfiltered_profile")
    readiness = {"format": VERSION, "ready": not reasons, "reasons": reasons, "warnings": warnings,
                 "parameters": admission,
                 "checks_enabled": {"collisions": config["collision_check"]["enabled"],
                                    "rest_stability": config["support"]["rest_checks_enabled"]},
                 "scope": "final reference and MuJoCo asset admission; not task success or insertion feasibility"}
    write_json(path / "readiness.json", readiness)
    return readiness
