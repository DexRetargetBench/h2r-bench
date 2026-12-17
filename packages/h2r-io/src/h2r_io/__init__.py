"""Read-only access to h2r-bench demos, robots, tasks and suites, and the evaluation wire protocol.

Depends only on NumPy and the standard library (Python >= 3.10), so a method installs it from a tag
(packages/h2r-io/README.md) without h2r-bench. The formats are specified in docs/formats.md.
"""

from . import client
from .demo import Demo, Hand, InteractionObject, Joint, load_demo
from .robot import Robot, command_delays, joint_layout, joint_roles, load_robot
from .suite import Case, Suite, load_suite
from .task import Task, export_task, load_task

__version__ = "0.3.0"
__all__ = ["Case", "Demo", "Hand", "InteractionObject", "Joint", "Robot", "Suite", "Task",
           "client", "command_delays", "export_task", "joint_layout", "joint_roles", "load_demo", "load_robot",
           "load_suite", "load_task"]
