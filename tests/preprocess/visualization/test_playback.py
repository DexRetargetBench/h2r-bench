import threading
from types import SimpleNamespace

import numpy as np
import pytest

from h2r_bench.preprocess.visualization import viser


@pytest.fixture
def playback(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(viser.time, 'monotonic', lambda: now[0])
    viewer = viser.DemoViewer.__new__(viser.DemoViewer)
    viewer.lock = threading.RLock()
    viewer.bundle = SimpleNamespace(arrays={'time_s': np.arange(301) / 30},
                                    reference={'reference_hz': 30})
    viewer.frames = 301
    viewer.frame = SimpleNamespace(value=0)
    viewer.play = SimpleNamespace(value=True)
    viewer.loop = SimpleNamespace(value=True)
    viewer.speed = SimpleNamespace(value=1.0)
    viewer.reset_playback_clock()
    return viewer, now


def test_polling_and_render_delays_do_not_slow_playback(playback):
    viewer, now = playback
    viewer.loop.value = False
    for elapsed in np.arange(1, 101) / 100:
        now[0] = elapsed
        viewer.tick()
    assert viewer.frame.value == 30
    now[0] = 3.71  # A stalled renderer must catch up to physical time.
    viewer.tick()
    assert viewer.frame.value == 111
    now[0] = 10.0
    viewer.tick()
    assert viewer.frame.value == 300
    assert viewer.play.value is False


def test_loop_keeps_last_frame_and_catches_up_across_cycles(playback):
    viewer, now = playback
    period = 301 / 30
    now[0] = 10.0
    viewer.tick()
    assert viewer.frame.value == 300
    assert viewer.play.value is True
    now[0] = 10.02
    viewer.tick()
    assert viewer.frame.value == 300
    now[0] = period
    viewer.tick()
    assert viewer.frame.value == 0
    now[0] = period * 5 + .7
    viewer.tick()
    assert viewer.frame.value == 21
    assert viewer.play.value is True
