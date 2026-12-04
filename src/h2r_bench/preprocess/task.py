"""Task-owned participating hands, independent of source-hand availability."""


def validate_task(task):
    if not isinstance(task, dict) or set(task) != {"hand_sides"}:
        raise ValueError("task must contain hand_sides")
    sides = task["hand_sides"]
    if (not isinstance(sides, list) or not sides
            or any(side not in ("left", "right") for side in sides)
            or len(set(sides)) != len(sides)):
        raise ValueError("task.hand_sides must contain unique left/right values")
