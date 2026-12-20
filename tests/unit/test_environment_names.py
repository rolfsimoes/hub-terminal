"""Environment variables: only `config` reads the environment, and every
variable the package reads is named `JUPYTER_*`.

The `JUPYTER_*` variables keep their names; a new variable takes the same
prefix. Constants inside a module (for example a timeout) are not
environment variables.
"""

import ast
import pathlib
import re

import pytest

import hubterm

pytestmark = pytest.mark.unit

PACKAGE_DIR = pathlib.Path(hubterm.__file__).resolve().parent
ROOT = PACKAGE_DIR.parent
READERS = {"env_flag", "env_int", "env_float", "env_str"}
PREFIX = "JUPYTER_"


def _modules():
    return sorted(PACKAGE_DIR.glob("*.py"))


def _environment_names(tree):
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
        if name in READERS and node.args:
            argument = node.args[0]
            if isinstance(argument, ast.Constant) and isinstance(argument.value, str):
                yield argument.value
            else:
                yield None


@pytest.mark.parametrize("path", _modules(), ids=lambda p: p.name)
def test_every_environment_variable_read_is_a_jupyter_name(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for name in _environment_names(tree):
        assert name is not None, f"{path.name}: environment name must be a literal"
        assert name.startswith(PREFIX), f"{path.name}: {name!r} lacks the {PREFIX} prefix"


@pytest.mark.parametrize("path", _modules(), ids=lambda p: p.name)
def test_only_config_touches_the_environment(path):
    if path.name == "config.py":
        return
    text = path.read_text(encoding="utf-8")
    tree = ast.parse(text)
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in ("environ", "getenv", "putenv"):
            pytest.fail(f"{path.name}:{node.lineno} uses os.{node.attr}; call config instead")


def test_the_readme_documents_only_jupyter_variables():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    exported = re.findall(r"^export ([A-Z][A-Z0-9_]*)=", readme, flags=re.MULTILINE)
    assert exported
    assert all(name.startswith(PREFIX) for name in exported), exported
