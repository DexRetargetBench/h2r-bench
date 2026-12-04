"""The wire protocol as the server uses it; h2r_io.client is the implementation shared with controllers."""

from h2r_io.client import PROTOCOL, encode, receive, send  # noqa: F401 (re-exported for the server)


def fields(value, expected, name):
    """Require `value`, the message field `name`, to be an object with exactly the `expected` keys."""
    if not isinstance(value, dict):
        raise ValueError(f"Expected fields: {name} must be an object with {sorted(expected)}, "
                         f"got {type(value).__name__}")
    missing, extra = sorted(set(expected) - set(value)), sorted(set(value) - set(expected))
    if missing or extra:
        problems = [*([f"missing {missing}"] if missing else []), *([f"unexpected {extra}"] if extra else [])]
        raise ValueError(f"Expected fields: {name} has {', '.join(problems)}")
