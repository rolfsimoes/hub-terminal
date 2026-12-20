"""The old private project name must not appear in any repository file."""

import pathlib
import subprocess

import pytest

pytestmark = pytest.mark.unit

ROOT = pathlib.Path(__file__).resolve().parents[2]
PATTERNS = ("jupyter" + "-" + "terminal", "jupyter" + "_" + "terminal")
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


def _files():
    names = _git_names("--cached", "--others", "--exclude-standard")
    if names is None:
        return _walk()
    return [ROOT / name for name in names if (ROOT / name).is_file()]


def test_old_project_name_appears_nowhere():
    found = []
    for path in _files():
        data = path.read_bytes()
        if b"\0" in data:
            continue
        text = data.decode("utf-8", errors="replace")
        for number, line in enumerate(text.splitlines(), 1):
            lowered = line.lower()
            if any(pattern in lowered for pattern in PATTERNS):
                found.append(f"{path.relative_to(ROOT)}:{number}")
    assert not found, "old project name found at: " + ", ".join(found)
