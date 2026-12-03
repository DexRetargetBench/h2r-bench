"""Full source inventory, independent of physical task eligibility."""

import argparse
from pathlib import Path

from h2r_io.files import write_json
from .assets import mesh_path
from .dataset import read_sequence


def inspect_source(path):
    root = path.parent.parent
    key = path.stem.replace("++", "/")
    row = {"seq_key": key}
    try:
        reference, arrays = read_sequence(root, key)
        objects = reference["object_geometry"]["part_order"]
        meshes = {obj: str(mesh_path(root, obj)) for obj in objects}
        programs = reference["program"].get("program_info", {})
        task_objects = sorted({obj for entry in programs.values() for obj in entry.get("obj_list", [])})
        row.update(status="source_valid", frames=reference["source_frame_count"],
                   first_frame=int(arrays["source_frame"][0]), last_frame=int(arrays["source_frame"][-1]),
                   source_duration_s=reference["duration_s"], objects=objects, meshes=meshes,
                   task_objects=task_objects, context_objects=sorted(set(objects) - set(task_objects)),
                   physical_type="not_inferred_from_affordance_or_task_text",
                   task=reference["program"].get("task_target"), inputs=reference["inputs"],
                   physical_status="requires_explicit_profile")
    except (ValueError, KeyError, OSError, TypeError) as error:
        row.update(status="unsupported", reason=str(error))
    return row


def inventory(root, workers=1):
    from concurrent.futures import ProcessPoolExecutor
    if workers < 1:
        raise ValueError("workers must be positive")
    paths = sorted((Path(root) / "anno_preview").glob("*.pkl"))
    if not paths:
        raise ValueError("No OakInk2 annotation files found")
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for index, row in enumerate(pool.map(inspect_source, paths)):
            rows.append(row)
            if (index + 1) % 25 == 0:
                print(f"Checked {index + 1}/{len(paths)}", flush=True)
    return {"format": "h2r-oakink2-inventory-v1", "count": len(rows), "sequences": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    result = inventory(args.root, args.workers)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, result)


if __name__ == "__main__":
    main()
