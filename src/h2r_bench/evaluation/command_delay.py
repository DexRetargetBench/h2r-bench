"""Robot command dead time, after action delivery and before the position servos."""

import h2r_io
import numpy as np


class CommandDelay:
    """A circular history of targets for the delayed (world, q column) pairs."""

    def __init__(self, initial, ticks):
        self.indices = np.nonzero(ticks)
        self.ticks = ticks[self.indices]
        self.columns = np.arange(len(self.ticks))
        self.history = np.tile(initial[self.indices], (self.ticks.max(), 1))
        self.cursor = 0

    @classmethod
    def from_task(cls, task, initial, delays):
        """Map each world's per-hand delays to q columns. Base, body and pose targets pass through."""
        layout = h2r_io.joint_layout(task["semantics"])
        ticks = np.zeros(initial.shape, dtype=int)
        for world, groups in enumerate(delays):
            for side, values in groups.items():
                hand = task["semantics"]["hands"][side]
                for group, delay in values.items():
                    for joint in hand[group]["joints"]:
                        ticks[world, layout[joint][0]] = delay["ticks"]
        return cls(initial, ticks) if ticks.any() else None

    def step(self, targets):
        """Read before overwriting so the longest delay uses the oldest row."""
        rows = (self.cursor - self.ticks) % len(self.history)
        result = targets.copy()
        result[self.indices] = self.history[rows, self.columns]
        self.history[self.cursor] = targets[self.indices]
        self.cursor = (self.cursor + 1) % len(self.history)
        return result
