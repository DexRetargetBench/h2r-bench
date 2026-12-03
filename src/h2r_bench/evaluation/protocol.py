"""The wire protocol as the server uses it; h2r_io.client is the implementation shared with controllers."""

from h2r_io.client import PROTOCOL, encode, receive, send  # noqa: F401 (re-exported for the server)


def fields(value, expected):
    if not isinstance(value, dict) or set(value) != set(expected):
        raise ValueError(f"Expected fields: {sorted(expected)}")
