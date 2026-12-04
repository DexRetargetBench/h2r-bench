"""Keep a command's standard output for its result line."""

from contextlib import contextmanager
import ctypes
import os
import sys


def _flush():
    sys.stdout.flush()
    ctypes.CDLL(None).fflush(None)  # C and C++ libraries buffer their own stdout.


@contextmanager
def stdout_to_stderr():
    """Send everything written to file descriptor 1 inside the block to stderr.

    Works at the descriptor level, so it covers Python, C and C++ libraries, and worker processes started
    inside the block inherit it. The command prints its result after the block, to the real stdout.
    """
    _flush()
    saved = os.dup(1)
    try:
        os.dup2(2, 1)
        yield
    finally:
        _flush()
        os.dup2(saved, 1)
        os.close(saved)
