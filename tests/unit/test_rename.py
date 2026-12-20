"""The project is hub-terminal, imported as hubterm, with a single ``hubterm`` command."""

import importlib
import pathlib
import subprocess
import sys
import tomllib

import pytest

pytestmark = pytest.mark.unit

ROOT = pathlib.Path(__file__).resolve().parents[2]
PYPROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
OLD_PACKAGE = "jupyter" + "_" + "terminal"


def test_distribution_is_named_hub_terminal():
    assert PYPROJECT["project"]["name"] == "hub-terminal"


def test_only_the_hubterm_entry_point_exists():
    assert PYPROJECT["project"]["scripts"] == {"hubterm": "hubterm.cli:main"}


def test_cli_has_no_deprecated_main():
    from hubterm import cli

    assert callable(cli.main)
    assert not hasattr(cli, "main_deprecated")


def test_import_hubterm_works():
    assert importlib.import_module("hubterm")


def test_the_old_package_cannot_be_imported():
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(OLD_PACKAGE)


def test_the_package_directory_is_hubterm_and_the_old_one_is_gone():
    assert (ROOT / "hubterm" / "__init__.py").is_file()
    assert not (ROOT / OLD_PACKAGE).exists()


def test_setuptools_discovers_hubterm_only():
    find = PYPROJECT["tool"]["setuptools"]["packages"]["find"]
    assert find["include"] == ["hubterm*"]


def test_program_name_is_hubterm():
    code = "import sys; sys.argv = ['x', '--help']; from hubterm.cli import main; main()"
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT, timeout=8
    )
    assert result.stdout.startswith("usage: hubterm ")
