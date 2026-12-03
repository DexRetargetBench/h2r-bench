"""The reference a position-controlled base follows: the method's target, reached within velocity and
acceleration limits, as a chassis controller would. The base servo tracks this reference."""

import h2r_io
import numpy as np


class BaseProfile:
    """Per world and base joint, a reference position and velocity moved towards the target every physics step.

    The reference speeds up or slows down by at most `max_acceleration * dt` per step, never exceeds
    `max_velocity`, and brakes so that it stops at the target: its desired speed is the one from which it
    can still stop there, sqrt(2 a |error|), and at most |error| / dt.
    """

    def __init__(self, columns, initial, max_velocity, max_acceleration, dt):
        self.columns = list(columns)
        self.position = np.array(initial, dtype=float)[:, self.columns]  # starts at rest where it was placed
        self.velocity = np.zeros_like(self.position)
        self.max_velocity = np.asarray(max_velocity, dtype=float)
        self.max_acceleration = np.asarray(max_acceleration, dtype=float)
        self.dt = dt

    @classmethod
    def from_task(cls, task, initial, dt):
        """The task's base profile, or None for a robot without base limits; `initial` is in the q layout."""
        base = task["semantics"]["joint_groups"].get("base", {})
        if "max_velocity" not in base:
            return None
        layout = h2r_io.joint_layout(task["semantics"])
        return cls([layout[joint][0].start for joint in base["joints"]], initial,
                   base["max_velocity"], base["max_acceleration"], dt)

    def step(self, targets):
        """Advance one physics step towards `targets` (worlds × joints); returns targets with the base replaced."""
        error = np.asarray(targets, dtype=float)[:, self.columns] - self.position
        speed = np.minimum.reduce([self.max_velocity * np.ones_like(error),
                                   np.sqrt(2 * self.max_acceleration * np.abs(error)),
                                   np.abs(error) / self.dt])
        change = np.clip(np.sign(error) * speed - self.velocity,
                         -self.max_acceleration * self.dt, self.max_acceleration * self.dt)
        self.velocity += change
        self.position += self.velocity * self.dt
        shaped = np.array(targets, dtype=float)
        shaped[:, self.columns] = self.position
        return shaped
