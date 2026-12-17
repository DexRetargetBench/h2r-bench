"""Delivery on the physics clock, independent for every world and column."""

import numpy as np

from h2r_bench.evaluation.command_delay import CommandDelay


def test_staggered_steps_and_wraparound():
    ticks = np.array([[27, 0, 27], [0, 3, 1]])
    initial = np.arange(6, dtype=float).reshape(2, 3)
    delay = CommandDelay(initial, ticks)
    for tick in range(65):
        # Two transitions exercise both initial hold and replacement after the buffer wraps.
        targets = initial + (tick >= 2) + (tick >= 33)
        expected = initial + (tick >= 2 + ticks) + (tick >= 33 + ticks)
        np.testing.assert_array_equal(delay.step(targets), expected)


def test_zero_delays_bypass_history_and_fingers_follow_the_q_layout():
    task = {"semantics": {"joint_names": ["base", "pose", "finger"], "joint_units": ["m", "pose_wxyz", "rad"],
                          "hands": {"left": {"arm": {"joints": ["pose"]}, "fingers": {"joints": ["finger"]}}}}}
    initial = np.zeros((1, 9))
    delays = [{"left": {"arm": {"ticks": 0}, "fingers": {"ticks": 0}}}]
    assert CommandDelay.from_task(task, initial, delays) is None
    delays[0]["left"]["fingers"]["ticks"] = 1
    delay = CommandDelay.from_task(task, initial, delays)
    np.testing.assert_array_equal(delay.step(np.ones_like(initial)), [[1] * 8 + [0]])
