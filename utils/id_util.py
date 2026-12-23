from ulid import ULID


def get_id() -> str:
    """Generate a unique raw ULID string."""
    return str(ULID())


def new_session_id() -> str:
    """Generate a canonical prefixed session ID (`sess_<ulid>`)."""
    return f"sess_{get_id().lower()}"


def new_request_id() -> str:
    """Generate a canonical prefixed request ID (`req_<ulid>`)."""
    return f"req_{get_id().lower()}"
