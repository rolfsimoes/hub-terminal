"""Module ownership: a module owns its elements; using them means calling
the module.

Every external dependency is owned by exactly one module of the package.
The rest of the package calls that module and never imports the external
thing itself. The owner table, the allowed internal imports and the
restricted names are in tests/architecture.toml; tests/prumo checks them
(R01, R02, R03, R06). This file keeps the checks that tests/prumo does not
make. The package name is never hard-coded: it is found from the imported
package, so a rename needs no change here.

Contract required of the package:

- `config`: `env_flag(name)`, `env_int(name)`, `env_float(name)`,
  `env_str(name)`, `resolve_token()`; owns os.environ and getpass. It is
  the only module besides `local_console` that touches `sys.stdin`, and it
  only reads the token line from it (`readline`, `isatty`).
- `session`: `reconnect(server, name, args, write)` and
  `write_status(write, chunk)`; `args` is duck-typed (only
  `.reconnect_attempts` and `.reconnect_delay`), no argparse.
- `ssh_terminal`: `NEW_TERMINAL_USER`, `_open_ssh_terminal`,
  `_exec_input_lines`, `_parse_exec_output`, `handle_session`, and
  `service(asyncssh, *, args, token, connect, reconnect)`. It does not
  import asyncssh; the listener passes that library in. `service` returns
  an object with `options` (the channel handler and `line_editor=False`,
  nothing else) and `async stop()`. It requires `connect` and `reconnect`.
- `sftp_bridge`: `server_class(asyncssh)` builds the SFTP server class.
  `service(asyncssh, *, args, token)` returns an object with `options`
  (the SFTP factory and `allow_scp=True`, nothing else) and
  `async stop()`. It does not import asyncssh. It requires
  `args.base_url`.
- `ssh_listen`: owns asyncssh. The only public entry point is
  `async listen(args, *, authorized_keys, resolve_token, terminal, scp,
  connect=None, reconnect=None)` (keyword-only after `args`). asyncssh is
  imported lazily inside `listen`, after which `resolve_token()` is called.
  `terminal=True` is enforced by `ssh_terminal.service`, which requires
  `connect` and `reconnect` and supplies the channel handler. `scp=True`
  is enforced by `sftp_bridge.service`, which supplies the SFTP factory.
  `listen` returns a listener with `get_port()`, `close()`,
  `wait_closed()` and `async shutdown()`: stop accepting, then stop every
  service at the same time, bounded by `args.timeout`. Only this module
  calls `asyncssh.listen`. It imports
  `ssh_terminal` only when `terminal` is set and `sftp_bridge` only when
  `scp` is set. Passing both false raises SystemExit. The missing-asyncssh
  message does not name a command.
- `cli`: uses `build_ssl_context` from `hubclient.transport`.
- `cli`: `_start_listener(args)` is the one adapter: authorized keys check,
  then `ssh_listen.listen(...)` with `terminal=args.terminal` and
  `scp=args.enable_scp`. `_start_ssh_server` and `_start_scp_server` call
  that adapter. `ssh-server` defaults to terminal on and SCP off
  (`--enable-scp` turns SCP on). `scp-server` defaults to terminal off
  and SCP on.
"""

import ast
import importlib
import os
import pathlib
import subprocess
import sys
import tomllib

import pytest

import hubterm as package

pytestmark = pytest.mark.unit

PACKAGE = package.__name__
PACKAGE_DIR = pathlib.Path(package.__file__).resolve().parent
TABLE_FILE = pathlib.Path(__file__).resolve().parents[1] / "architecture.toml"

CORE = {"protocol", "websocket", "connection", "terminal", "server"}


def _modules():
    return sorted(p.stem for p in PACKAGE_DIR.glob("*.py"))


def _tree(name):
    """The syntax tree of the file of this package."""
    path = PACKAGE_DIR / f"{name}.py"
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _internals(name):
    """The internal modules of one module, from the [imports] table."""
    table = tomllib.loads(TABLE_FILE.read_text(encoding="utf-8"))
    return set(table["imports"][name])


def test_core_imports_only_core():
    for name in CORE:
        extra = _internals(name) - CORE
        assert not extra, f"core module {name} imports app modules {sorted(extra)}"


def test_init_never_imports_app_modules():
    forbidden = {
        "cli",
        "config",
        "session",
        "ssh_listen",
        "ssh_terminal",
        "sftp_bridge",
        "local_console",
    }
    assert not (_internals("__init__") & forbidden)


def test_local_console_imports_nothing_internal():
    assert not _internals("local_console")


def test_only_cli_imports_the_listener_config_and_session():
    for name in _modules():
        if name == "cli":
            continue
        for restricted in ("ssh_listen", "config"):
            assert restricted not in _internals(name), f"{name} imports {restricted}"
    for name in _modules():
        if name not in ("cli",):
            assert "session" not in _internals(name), f"{name} imports session"


def test_only_the_listener_imports_ssh_services():
    for name in _modules():
        if name == "ssh_listen":
            continue
        for restricted in ("ssh_terminal", "sftp_bridge"):
            assert restricted not in _internals(name), f"{name} imports {restricted}"


def test_ssh_listen_has_a_public_entry_point():
    import inspect

    ssh_listen = importlib.import_module(f"{PACKAGE}.ssh_listen")
    ssh_terminal = importlib.import_module(f"{PACKAGE}.ssh_terminal")
    sftp_bridge = importlib.import_module(f"{PACKAGE}.sftp_bridge")
    assert callable(ssh_listen.listen)
    assert not hasattr(ssh_listen, "listen_scp")
    assert ssh_terminal.NEW_TERMINAL_USER == "new"
    assert callable(sftp_bridge.server_class)
    signature = inspect.signature(ssh_listen.listen)
    parameters = list(signature.parameters.values())
    assert parameters[0].name == "args"
    assert parameters[0].kind == inspect.Parameter.POSITIONAL_OR_KEYWORD
    for parameter in parameters[1:]:
        assert parameter.kind == inspect.Parameter.KEYWORD_ONLY
    assert {parameter.name for parameter in parameters[1:]} == {
        "authorized_keys",
        "resolve_token",
        "terminal",
        "scp",
        "connect",
        "reconnect",
    }
    required = {
        name
        for name, parameter in signature.parameters.items()
        if parameter.kind is inspect.Parameter.KEYWORD_ONLY
        and parameter.default is inspect.Parameter.empty
    }
    assert required == {"authorized_keys", "resolve_token", "terminal", "scp"}


# --- asyncssh is optional: everything but starting the bridge works without it ---

_NO_ASYNCSSH = """
import asyncio, getpass, importlib, sys
sys.modules["asyncssh"] = None
pkg = importlib.import_module({pkg!r})
cli = importlib.import_module({pkg!r} + ".cli")
importlib.import_module({pkg!r} + ".ssh_listen")
getpass.getpass = lambda *a, **k: (_ for _ in ()).throw(AssertionError("prompted"))
args = cli.build_parser().parse_args({argv!r})
try:
    asyncio.run(getattr(cli, {entry!r})(args))
except SystemExit as exit_:
    print("EXIT:" + str(exit_.code))
else:
    print("NO EXIT")
"""


def _run_without_asyncssh(argv, entry="_start_ssh_server"):
    env = {k: v for k, v in os.environ.items() if k != "JUPYTER_TOKEN"}
    env["PYTHONPATH"] = os.pathsep.join(
        [str(PACKAGE_DIR.parent)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
    )
    done = subprocess.run(
        [sys.executable, "-c", _NO_ASYNCSSH.format(pkg=PACKAGE, argv=argv, entry=entry)],
        capture_output=True,
        text=True,
        env=env,
        timeout=8,
        cwd=str(PACKAGE_DIR.parent),
    )
    assert done.returncode == 0, done.stderr
    return done.stdout.strip().splitlines()[-1]


_BASE = ["ssh-server", "--base-url", "https://127.0.0.1:1", "--host-key", "key"]
_SCP_BASE = ["scp-server", "--base-url", "https://127.0.0.1:1", "--host-key", "key"]


def test_without_asyncssh_the_package_imports_and_ssh_server_exits_before_the_prompt():
    out = _run_without_asyncssh(_BASE + ["--authorized-keys", "authorized_keys"])
    # The distribution name in the message follows the project name. It is
    # quoted so that zsh does not glob the brackets when pasted.
    assert out == "EXIT:the SSH listener requires asyncssh: pip install 'hub-terminal[ssh]'"


def test_without_asyncssh_the_authorized_keys_check_comes_first():
    out = _run_without_asyncssh(_BASE)
    assert out.startswith("EXIT:provide --authorized-keys PATH")


def test_without_asyncssh_scp_server_exits_before_the_prompt():
    out = _run_without_asyncssh(
        _SCP_BASE + ["--authorized-keys", "authorized_keys"],
        entry="_start_scp_server",
    )
    assert out == "EXIT:the SSH listener requires asyncssh: pip install 'hub-terminal[ssh]'"


def test_without_asyncssh_scp_authorized_keys_check_comes_first():
    out = _run_without_asyncssh(_SCP_BASE, entry="_start_scp_server")
    assert out.startswith("EXIT:provide --authorized-keys PATH")


# --- shared helpers have one owner: the others call it ---


def _string_constants(name):
    for node in ast.walk(_tree(name)):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            yield node.value


def test_no_module_builds_an_http_request_line():
    """hubclient.http owns serialising an HTTP request head; nothing here does."""
    others = [
        name for name in _modules() if any("HTTP/1.1" in text for text in _string_constants(name))
    ]
    assert others == [], f"{others} build an HTTP request line; call hubclient.http"


def _is_default_transport_call(node):
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name | ast.Attribute)
        and getattr(node.func, "id", getattr(node.func, "attr", None)) == "ConnectionTransport"
    )


def test_no_module_falls_back_to_a_default_transport():
    """hubclient.transport owns choosing the default when no transport is given."""
    others = []
    for name in _modules():
        for node in ast.walk(_tree(name)):
            branches = []
            if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):
                branches = node.values
            elif isinstance(node, ast.IfExp):
                branches = [node.body, node.orelse]
            if any(_is_default_transport_call(branch) for branch in branches):
                others.append(f"{name}:{node.lineno}")
    assert others == [], f"{others} fall back to a default transport; call hubclient.transport"


def _status_error_classes():
    """Modules defining a class named *StatusError/*HandshakeError with its own __init__."""
    found = {}
    for name in _modules():
        for node in ast.walk(_tree(name)):
            if not isinstance(node, ast.ClassDef):
                continue
            if not node.name.endswith(("StatusError", "HandshakeError")):
                continue
            if any(isinstance(n, ast.FunctionDef) and n.name == "__init__" for n in node.body):
                found.setdefault(name, []).append(node.name)
    return found


def test_no_module_defines_a_status_carrying_exception():
    """hubclient.http and hubclient.transport own these exceptions."""
    assert _status_error_classes() == {}


def _sys_stdin_uses(name):
    """Attributes used on `sys.stdin` in one module, through any import alias."""
    tree = _tree(name)
    sys_names, stdin_names = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            sys_names |= {a.asname or a.name for a in node.names if a.name == "sys"}
        elif isinstance(node, ast.ImportFrom) and node.module == "sys" and not node.level:
            stdin_names |= {a.asname or a.name for a in node.names if a.name == "stdin"}
    uses = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Attribute):
            continue
        inner = node.value
        if (
            isinstance(inner, ast.Attribute)
            and inner.attr == "stdin"
            and isinstance(inner.value, ast.Name)
            and inner.value.id in sys_names
        ):
            uses.add(node.attr)
        elif isinstance(inner, ast.Name) and inner.id in stdin_names:
            uses.add(node.attr)
    return uses


def test_config_reads_the_token_line_from_stdin():
    assert "readline" in _sys_stdin_uses("config")


def test_ssh_listen_calls_asyncssh_listen():
    """asyncssh is imported inside `listen`; that function calls `asyncssh.listen`."""
    entry = next(
        node
        for node in ast.walk(_tree("ssh_listen"))
        if isinstance(node, ast.AsyncFunctionDef) and node.name == "listen"
    )
    calls = [
        node
        for node in ast.walk(entry)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "listen"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "asyncssh"
    ]
    assert calls, "ssh_listen.listen does not call asyncssh.listen"
