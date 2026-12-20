"""Configuration from the environment and the terminal: environment
variables and the Jupyter token prompt.

Owns os.environ and getpass; other modules call these functions. It also
reads the token line from stdin when stdin is not a terminal.
"""

import getpass
import os
import sys


def env_flag(name: str) -> bool:
    return os.environ.get(name) == "1"


def env_int(name: str):
    value = os.environ.get(name)
    return int(value) if value else None


def env_float(name: str):
    value = os.environ.get(name)
    return float(value) if value else None


def env_str(name: str):
    return os.environ.get(name)


def resolve_token() -> str:
    token = env_str("JUPYTER_TOKEN")
    if token:
        return token
    if sys.stdin.isatty():
        token = getpass.getpass("Jupyter token: ")
    else:
        token = sys.stdin.readline().rstrip("\r\n")
        _release_stdin()
    if not token:
        raise SystemExit("a token is required (set JUPYTER_TOKEN or enter one)")
    return token


def _release_stdin() -> None:
    """Point fd 0 at /dev/null so a server does not keep the caller's pipe."""
    null_fd = os.open(os.devnull, os.O_RDONLY)
    try:
        os.dup2(null_fd, 0)
    finally:
        os.close(null_fd)
