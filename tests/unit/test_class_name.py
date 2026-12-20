"""The terminal session class is `HubTerminal`; the old class name is gone.

The public API exports `HubTerminal` (with `JupyterServer`, which stays:
it is a client of a Jupyter Server). No tracked file names the old class.
"""

import pathlib
import subprocess

import pytest

import hubterm
from hubterm import server, terminal

pytestmark = pytest.mark.unit

ROOT = pathlib.Path(__file__).resolve().parents[2]
OLD_CLASS = "Jupyter" + "Terminal"
SKIPPED_FOLDERS = {".git", "__pycache__", ".pytest_cache", ".ruff_cache", ".venv", "node_modules"}


def _git_names(*args):
    """Names from git ls-files, or None outside a git work tree."""
    try:
        inside = subprocess.run(
            ["git", "rev-parse", "--is-inside-work-tree"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
            timeout=8,
        )
        if inside.returncode == 0 and inside.stdout.strip() == "true":
            listing = subprocess.run(
                ["git", "ls-files", *args, "-z"],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=True,
                timeout=8,
            )
            return [name for name in listing.stdout.split("\0") if name]
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        pass
    return None


def _skipped(path):
    parts = path.relative_to(ROOT).parts
    return bool(SKIPPED_FOLDERS & set(parts)) or any(p.endswith(".egg-info") for p in parts)


def _walk():
    return [path for path in ROOT.rglob("*") if path.is_file() and not _skipped(path)]


def _tracked():
    names = _git_names()
    if names is None:
        return _walk()
    return [ROOT / name for name in names if (ROOT / name).is_file()]


def test_the_public_api_exports_hub_terminal():
    assert hubterm.HubTerminal is terminal.HubTerminal
    assert "HubTerminal" in hubterm.__all__
    assert "JupyterServer" in hubterm.__all__


def test_the_old_class_name_is_not_exported():
    assert not hasattr(hubterm, OLD_CLASS)
    assert not hasattr(terminal, OLD_CLASS)
    assert OLD_CLASS not in hubterm.__all__


def test_open_terminal_is_annotated_with_hub_terminal():
    assert server.JupyterServer.open_terminal.__annotations__["return"] is terminal.HubTerminal


def test_the_old_class_name_appears_in_no_tracked_file():
    found = []
    for path in _tracked():
        data = path.read_bytes()
        if b"\0" in data:
            continue
        name = path.relative_to(ROOT).as_posix()
        for number, line in enumerate(data.decode("utf-8", "replace").splitlines(), 1):
            if OLD_CLASS in line:
                found.append(f"{name}:{number}")
    assert not found, "old class name found at: " + ", ".join(found)
