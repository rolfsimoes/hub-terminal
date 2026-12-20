import argparse
import asyncio
import errno
import getpass
import inspect
import os
import pathlib
import shlex
import subprocess
import sys
from types import SimpleNamespace

import pytest

from hubterm import cli, connection, session, ssh_listen, ssh_terminal

pytestmark = pytest.mark.unit


def test_build_parser_requires_a_subcommand():
    parser = cli.build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args([])


def test_terminal_subcommand_defaults():
    parser = cli.build_parser()
    args = parser.parse_args(["terminal", "--base-url", "https://host.test"])
    assert args.command == "terminal"
    assert args.base_url == "https://host.test"
    assert args.name is None
    assert args.insecure_tls is False
    assert args.timeout == 15.0
    assert args.reconnect is True
    assert args.reconnect_attempts == 10
    assert args.reconnect_delay == 1.0
    assert args.handler is cli.cmd_terminal


def test_terminal_subcommand_no_reconnect_flag():
    parser = cli.build_parser()
    args = parser.parse_args(["terminal", "--base-url", "https://host.test", "--no-reconnect"])
    assert args.reconnect is False


def test_terminal_subcommand_reconnect_tuning_flags():
    parser = cli.build_parser()
    args = parser.parse_args(
        [
            "terminal",
            "--base-url",
            "https://host.test",
            "--reconnect-attempts",
            "3",
            "--reconnect-delay",
            "0.5",
        ]
    )
    assert args.reconnect_attempts == 3
    assert args.reconnect_delay == 0.5


class FakeConsole:
    """Records what would be written to the local terminal during a
    reconnect attempt, without touching a real tty."""

    def __init__(self):
        self.written = []

    def output_stream(self, chunk):
        self.written.append(chunk)


class FakeServer:
    """Fails `open_terminal` a fixed number of times before succeeding
    (or exhausts `fail_times` to simulate a server that never comes
    back)."""

    def __init__(self, fail_times=0):
        self.fail_times = fail_times
        self.calls = 0

    async def open_terminal(self, name):
        self.calls += 1
        if self.calls <= self.fail_times:
            raise RuntimeError("connection refused")
        return f"terminal-for-{name}"


async def test_reconnect_succeeds_after_transient_failures(monkeypatch):
    monkeypatch.setattr(cli.asyncio, "sleep", _no_sleep)
    server = FakeServer(fail_times=2)
    args = argparse.Namespace(reconnect_attempts=5, reconnect_delay=1.0)
    console = FakeConsole()
    result = await session.reconnect(server, "term-1", args, console.output_stream)
    assert result == "terminal-for-term-1"
    assert server.calls == 3
    assert any("reconnecting" in chunk for chunk in console.written)
    assert any("reconnect failed" in chunk for chunk in console.written)


async def test_reconnect_gives_up_after_max_attempts(monkeypatch):
    monkeypatch.setattr(cli.asyncio, "sleep", _no_sleep)
    server = FakeServer(fail_times=99)
    args = argparse.Namespace(reconnect_attempts=3, reconnect_delay=1.0)
    console = FakeConsole()
    result = await session.reconnect(server, "term-1", args, console.output_stream)
    assert result is None
    assert server.calls == 3


async def test_reconnect_accepts_an_async_write_sink(monkeypatch):
    monkeypatch.setattr(cli.asyncio, "sleep", _no_sleep)
    server = FakeServer(fail_times=0)
    args = argparse.Namespace(reconnect_attempts=3, reconnect_delay=1.0)
    written = []

    async def async_write(chunk):
        written.append(chunk)

    result = await session.reconnect(server, "term-1", args, async_write)
    assert result == "terminal-for-term-1"
    assert any("reconnecting" in chunk for chunk in written)


async def _no_sleep(_seconds):
    pass


def test_close_subcommand_requires_name_positional():
    parser = cli.build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["close", "--base-url", "https://host.test"])
    args = parser.parse_args(["close", "--base-url", "https://host.test", "terminal-1"])
    assert args.name == "terminal-1"
    assert args.handler is cli.cmd_close


def test_ssh_server_requires_host_key():
    parser = cli.build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["ssh-server", "--base-url", "https://host.test"])
    args = parser.parse_args(
        ["ssh-server", "--base-url", "https://host.test", "--host-key", "/tmp/key"]
    )
    assert args.host_key == "/tmp/key"
    assert args.listen_host == "127.0.0.1"
    assert args.listen_port == 8022
    assert args.reconnect is True
    assert args.reconnect_attempts == 10
    assert args.reconnect_delay == 1.0
    assert args.handler is cli.cmd_ssh_server


def test_scp_server_requires_host_key_and_skips_reconnect():
    parser = cli.build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["scp-server", "--base-url", "https://host.test"])
    args = parser.parse_args(
        ["scp-server", "--base-url", "https://host.test", "--host-key", "/tmp/key"]
    )
    assert args.host_key == "/tmp/key"
    assert args.listen_host == "127.0.0.1"
    assert args.listen_port == 8022
    assert args.handler is cli.cmd_scp_server
    assert not hasattr(args, "reconnect")
    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "scp-server",
                "--base-url",
                "https://host.test",
                "--host-key",
                "/tmp/key",
                "--no-reconnect",
            ]
        )


def test_ssh_server_has_no_name_options():
    # the SSH user name selects the terminal
    parser = cli.build_parser()
    base = ["ssh-server", "--base-url", "https://host.test", "--host-key", "/tmp/key"]
    for option in (["--name", "1"], ["--name-from-user"]):
        with pytest.raises(SystemExit):
            parser.parse_args(base + option)


class FakeSshServer:
    def __init__(self, error=None):
        self.error = error
        self.calls = []

    async def open_terminal(self, name=None):
        self.calls.append(("open", name))
        return SimpleNamespace(name="7")

    async def open_or_create_terminal(self, name):
        self.calls.append(("open_or_create", name))
        if self.error:
            raise self.error
        return SimpleNamespace(name=name)


async def test_ssh_terminal_is_named_after_the_user():
    server = FakeSshServer()
    terminal = await ssh_terminal._open_ssh_terminal(
        server,
        "proc1",
        exec_request=False,
        name_locks={},
    )
    assert terminal.name == "proc1"
    assert server.calls == [("open_or_create", "proc1")]


async def test_ssh_user_new_gets_a_new_terminal():
    server = FakeSshServer()
    terminal = await ssh_terminal._open_ssh_terminal(
        server, "new", exec_request=False, name_locks={}
    )
    assert terminal.name == "7"
    assert server.calls == [("open", None)]


async def test_ssh_exec_never_uses_the_user_terminal():
    server = FakeSshServer()
    await ssh_terminal._open_ssh_terminal(server, "proc1", exec_request=True, name_locks={})
    assert server.calls == [("open", None)]


async def test_ssh_terminal_error_suggests_user_new():
    server = FakeSshServer(
        error=connection.ConnectionError_("server ignored the requested terminal name"),
    )
    with pytest.raises(connection.ConnectionError_, match="connect as user 'new'"):
        await ssh_terminal._open_ssh_terminal(server, "proc1", exec_request=False, name_locks={})


def test_connection_arguments_default_from_environment(monkeypatch):
    monkeypatch.setenv("JUPYTER_BASE_URL", "https://from-env.test")
    monkeypatch.setenv("JUPYTER_SOCKS_HOST", "proxy.test")
    monkeypatch.setenv("JUPYTER_SOCKS_PORT", "1080")
    monkeypatch.setenv("JUPYTER_INSECURE_TLS", "1")
    parser = cli.build_parser()
    args = parser.parse_args(["list"])
    assert args.base_url == "https://from-env.test"
    assert args.socks_host == "proxy.test"
    assert args.socks_port == 1080
    assert args.insecure_tls is True


def test_explicit_flags_override_environment(monkeypatch):
    monkeypatch.setenv("JUPYTER_BASE_URL", "https://from-env.test")
    parser = cli.build_parser()
    args = parser.parse_args(["list", "--base-url", "https://from-flag.test"])
    assert args.base_url == "https://from-flag.test"


class _FakeStdin:
    def __init__(self, text="", tty=False):
        self._lines = text.splitlines(keepends=True)
        self._tty = tty

    def isatty(self):
        return self._tty

    def readline(self, *_a):
        return self._lines.pop(0) if self._lines else ""


_STDIN_PROBE = """
import os, sys
from hubterm import config
try:
    token = config.resolve_token()
except SystemExit as exit_:
    print("EXIT:" + str(exit_.code))
    token = None
else:
    print("TOKEN-OK" if token == "tok-123" else "TOKEN-WRONG")
null = os.stat(os.devnull)
now = os.fstat(0)
print("FD0-NULL" if os.path.samestat(null, now) else "FD0-OPEN")
"""


def _probe(stdin_bytes, env_token=None):
    env = {k: v for k, v in os.environ.items() if k != "JUPYTER_TOKEN"}
    if env_token is not None:
        env["JUPYTER_TOKEN"] = env_token
    root = str(pathlib.Path(cli.__file__).resolve().parent.parent)
    env["PYTHONPATH"] = os.pathsep.join(
        [root] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
    )
    done = subprocess.run(
        [sys.executable, "-c", _STDIN_PROBE],
        input=stdin_bytes,
        capture_output=True,
        env=env,
        timeout=8,
        cwd=root,
    )
    assert done.returncode == 0, done.stderr
    return done.stdout.decode().split(), done.stderr.decode()


def test_resolve_token_reads_one_line_from_stdin_and_closes_fd0():
    out, err = _probe(b"tok-123\nsecond line\n")
    assert out == ["TOKEN-OK", "FD0-NULL"]
    assert "tok-123" not in err and "second" not in err


def test_resolve_token_reads_a_last_line_without_newline():
    out, _err = _probe(b"tok-123")
    assert out == ["TOKEN-OK", "FD0-NULL"]


@pytest.mark.parametrize("data", [b"", b"\n"])
def test_resolve_token_exits_on_empty_line_or_eof_from_stdin(data):
    out, _err = _probe(data)
    assert out[0].startswith("EXIT:a")
    assert "token is required" in " ".join(out)


def test_resolve_token_prefers_environment_over_stdin():
    out, _err = _probe(b"other\n", env_token="tok-123")
    assert out[0] == "TOKEN-OK"


def test_resolve_token_non_tty_never_prompts(monkeypatch):
    monkeypatch.delenv("JUPYTER_TOKEN", raising=False)
    monkeypatch.setattr(sys, "stdin", _FakeStdin("piped-token\n"))
    monkeypatch.setattr(os, "dup2", lambda *_a: None)
    monkeypatch.setattr(getpass, "getpass", lambda *_a, **_k: pytest.fail("must not prompt"))
    assert cli.resolve_token() == "piped-token"


def test_resolve_token_prefers_environment(monkeypatch):
    monkeypatch.setenv("JUPYTER_TOKEN", "from-env-token")
    monkeypatch.setattr(getpass, "getpass", lambda *_a, **_k: pytest.fail("must not prompt"))
    assert cli.resolve_token() == "from-env-token"


def test_resolve_token_prompts_when_env_missing(monkeypatch):
    monkeypatch.delenv("JUPYTER_TOKEN", raising=False)
    monkeypatch.setattr(sys, "stdin", _FakeStdin(tty=True))
    monkeypatch.setattr(getpass, "getpass", lambda *_a, **_k: "typed-token")
    assert cli.resolve_token() == "typed-token"


def test_resolve_token_rejects_empty_prompt(monkeypatch):
    monkeypatch.delenv("JUPYTER_TOKEN", raising=False)
    monkeypatch.setattr(sys, "stdin", _FakeStdin(tty=True))
    monkeypatch.setattr(getpass, "getpass", lambda *_a, **_k: "")
    with pytest.raises(SystemExit):
        cli.resolve_token()


def test_build_ssl_context_none_when_secure():
    assert cli.build_ssl_context(False) is None


def test_build_ssl_context_disables_verification_when_insecure():
    context = cli.build_ssl_context(True)
    assert context.check_hostname is False
    import ssl

    assert context.verify_mode == ssl.CERT_NONE


async def test_connect_server_requires_base_url():
    import argparse

    args = argparse.Namespace(
        base_url=None,
        socks_host=None,
        socks_port=None,
        insecure_tls=False,
        timeout=15.0,
    )
    with pytest.raises(SystemExit):
        await cli.connect_server(args, "test-token")


def test_resolve_ssh_authorized_keys_requires_a_path():
    parser = cli.build_parser()
    args = parser.parse_args(
        ["ssh-server", "--base-url", "https://host.test", "--host-key", "/tmp/key"]
    )
    with pytest.raises(SystemExit, match="authorized-keys"):
        cli.resolve_ssh_authorized_keys(args)


def test_resolve_ssh_authorized_keys_returns_path_when_given():
    parser = cli.build_parser()
    args = parser.parse_args(
        [
            "ssh-server",
            "--base-url",
            "https://host.test",
            "--host-key",
            "/tmp/key",
            "--authorized-keys",
            "/tmp/authorized_keys",
        ]
    )
    assert cli.resolve_ssh_authorized_keys(args) == "/tmp/authorized_keys"


def test_main_exits_with_token_rejected_status(monkeypatch, capsys):
    async def rejecting_handler(_args):
        raise cli.AuthenticationRejected("GET /api/terminals returned HTTP 403: no")

    monkeypatch.setattr(
        cli,
        "build_parser",
        lambda: SimpleNamespace(parse_args=lambda: SimpleNamespace(handler=rejecting_handler)),
    )
    with pytest.raises(SystemExit) as caught:
        cli.main()
    assert caught.value.code == cli.EXIT_TOKEN_REJECTED == 3
    assert "token rejected" in capsys.readouterr().err


def test_main_does_not_use_token_rejected_status_for_other_failures(monkeypatch):
    async def failing_handler(_args):
        raise connection.ConnectionError_("could not list terminals: timed out")

    monkeypatch.setattr(
        cli,
        "build_parser",
        lambda: SimpleNamespace(parse_args=lambda: SimpleNamespace(handler=failing_handler)),
    )
    with pytest.raises(connection.ConnectionError_):
        cli.main()


EXEC_BEGIN = "__JT_BEGIN_0123__"
EXEC_END = "__JT_END_0123__:"


def _stty_line(lines):
    [stty] = [line for line in lines if line.startswith("stty ")]
    return stty


def test_echoed_exec_wrapper_does_not_start_stdin():
    echoed = f"printf '%s\\n' '{EXEC_BEGIN}'; cmd\r\n"
    assert ssh_terminal._exec_command_started(echoed, EXEC_BEGIN) is False


def test_real_begin_marker_starts_stdin():
    echoed = f"printf '%s\\n' '{EXEC_BEGIN}'; cmd\r\n"
    assert ssh_terminal._exec_command_started(echoed + EXEC_BEGIN + "\n", EXEC_BEGIN) is True


class _StdinChunks:
    def __init__(self, chunks):
        self.chunks = list(chunks)
        self.reads = 0

    async def __call__(self):
        self.reads += 1
        return self.chunks.pop(0)


async def test_exec_stdin_is_not_read_before_the_command_starts():
    ready = asyncio.Event()
    source = _StdinChunks(["abc\n", ""])
    stream = ssh_terminal._exec_stdin_after_ready(ready, source)
    pending = asyncio.ensure_future(anext(stream))
    await asyncio.sleep(0)
    assert source.reads == 0
    assert not pending.done()
    ready.set()
    assert await pending == "abc\n"
    assert await anext(stream) == "\x04"


async def test_exec_stdin_forwards_chunks_then_sends_eot():
    ready = asyncio.Event()
    ready.set()
    source = _StdinChunks(["a\n", "b\n", ""])
    stream = ssh_terminal._exec_stdin_after_ready(ready, source)
    assert [chunk async for chunk in stream] == ["a\n", "b\n", "\x04"]


def test_exec_without_pty_turns_off_echo_and_onlcr():
    lines = ssh_terminal._exec_input_lines("true", EXEC_BEGIN, EXEC_END, pty_requested=False)
    stty = _stty_line(lines)
    assert "-echo" in stty.split()
    assert "-onlcr" in stty.split()


def test_exec_with_pty_keeps_onlcr():
    lines = ssh_terminal._exec_input_lines("true", EXEC_BEGIN, EXEC_END, pty_requested=True)
    stty = _stty_line(lines)
    assert "-echo" in stty.split()
    assert "onlcr" not in stty


@pytest.mark.parametrize("pty_requested", [False, True])
def test_exec_types_stty_then_the_wrapper(pty_requested):
    command = "printf 'a\\nb\\n'; exit 3"
    lines = ssh_terminal._exec_input_lines(
        command, EXEC_BEGIN, EXEC_END, pty_requested=pty_requested
    )
    assert all(line.endswith("\r") for line in lines)
    assert lines[0] == _stty_line(lines)
    wrapper = lines[-1]
    assert f"-lc {shlex.quote(command)}" in wrapper
    assert wrapper.index(EXEC_BEGIN) < wrapper.index("-lc") < wrapper.index(EXEC_END)
    assert "exit" in wrapper.rsplit(EXEC_END, 1)[1]


def _echoed_wrapper(newline):
    # What a PTY shows before the real output: the typed wrapper line,
    # echoed, carrying both marker literals.
    return (
        f"stty -echo{newline}$ ( trap : INT; printf '%s\\n' '{EXEC_BEGIN}'; "
        f"\"${{SHELL:-/bin/sh}}\" -lc 'printf a'; __jt_status=$?; "
        f"printf '\\n%s%d\\n' '{EXEC_END}' \"$__jt_status\" ); exit{newline}"
    )


def test_parse_exec_output_from_a_pty_keeps_crlf():
    output = _echoed_wrapper("\r\n") + f"{EXEC_BEGIN}\r\na\r\nb\r\n\r\n{EXEC_END}3\r\nexit\r\n"
    assert ssh_terminal._parse_exec_output(output, EXEC_BEGIN, EXEC_END) == ("a\r\nb\r\n", 3)


def test_parse_exec_output_without_onlcr_has_no_carriage_returns():
    output = _echoed_wrapper("\n") + f"{EXEC_BEGIN}\na\nb\n\n{EXEC_END}0\nexit\n"
    assert ssh_terminal._parse_exec_output(output, EXEC_BEGIN, EXEC_END) == ("a\nb\n", 0)


def test_parse_exec_output_keeps_a_lone_carriage_return():
    output = f"{EXEC_BEGIN}\na\rb\n\n{EXEC_END}0\n"
    assert ssh_terminal._parse_exec_output(output, EXEC_BEGIN, EXEC_END) == ("a\rb\n", 0)


def test_parse_exec_output_with_empty_body():
    output = f"{EXEC_BEGIN}\n\n{EXEC_END}7\n"
    assert ssh_terminal._parse_exec_output(output, EXEC_BEGIN, EXEC_END) == ("", 7)


@pytest.mark.parametrize(
    "output",
    [
        "",
        f"{EXEC_BEGIN}\na\n",
        f"a\n{EXEC_END}0\n",
        f"{EXEC_END}0\n{EXEC_BEGIN}\na\n",
    ],
)
def test_parse_exec_output_without_both_markers_is_none(output):
    assert ssh_terminal._parse_exec_output(output, EXEC_BEGIN, EXEC_END) is None


@pytest.mark.parametrize(
    "after_end",
    ["", "3", "\n", "\r\n", "x\n", "3x\n", '\' "$__jt_status" ); exit\r\n'],
)
def test_parse_exec_output_without_a_complete_status_line_is_none(after_end):
    # A status is digits ended by `\n` or `\r\n`; anything else is unparsable.
    output = f"{EXEC_BEGIN}\na\n\n{EXEC_END}{after_end}"
    assert ssh_terminal._parse_exec_output(output, EXEC_BEGIN, EXEC_END) is None


def test_parse_exec_output_status_line_may_end_in_crlf():
    output = f"{EXEC_BEGIN}\r\na\r\n\r\n{EXEC_END}42\r\n"
    assert ssh_terminal._parse_exec_output(output, EXEC_BEGIN, EXEC_END) == ("a\r\n", 42)


def test_parse_exec_output_ignores_markers_with_another_token():
    output = f"{EXEC_BEGIN}\nx __JT_END_ffff__:0\n__JT_BEGIN_ffff__\ny\n\n{EXEC_END}5\n"
    assert ssh_terminal._parse_exec_output(output, EXEC_BEGIN, EXEC_END) == (
        "x __JT_END_ffff__:0\n__JT_BEGIN_ffff__\ny\n",
        5,
    )


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_parse_exec_output_of_any_prefix_is_none_until_the_status_line_ends(newline):
    # The output arrives in chunks split anywhere. An exec is done as soon
    # as its output parses, so no prefix may parse to anything else, and
    # parsing succeeds exactly once the real END marker's status line has
    # its newline -- not at the echoed wrapper's marker literals.
    tail = f"{EXEC_END}42{newline}"
    output = (
        _echoed_wrapper(newline)
        + f"{EXEC_BEGIN}{newline}a{newline}b{newline}{newline}{tail}exit{newline}"
    )
    done_at = output.index(tail, output.rindex(EXEC_BEGIN)) + len(tail)
    expected = (f"a{newline}b{newline}", 42)
    for size in range(len(output) + 1):
        parsed = ssh_terminal._parse_exec_output(output[:size], EXEC_BEGIN, EXEC_END)
        assert parsed == (expected if size >= done_at else None), size


async def test_start_ssh_server_passes_reconnect_connect_and_resolve_token(monkeypatch):
    captured = {}

    async def fake_listen(args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        return "acceptor"

    monkeypatch.setattr(ssh_listen, "listen", fake_listen)
    args = cli.build_parser().parse_args(
        [
            "ssh-server",
            "--base-url",
            "https://host.test",
            "--host-key",
            "/tmp/key",
            "--authorized-keys",
            "/tmp/authorized_keys",
        ]
    )
    assert await cli._start_ssh_server(args) == "acceptor"
    assert captured["args"] is args
    assert captured["kwargs"]["reconnect"] is session.reconnect
    assert captured["kwargs"]["connect"] is cli.connect_server
    assert captured["kwargs"]["resolve_token"] is cli.resolve_token
    assert captured["kwargs"]["terminal"] is True
    assert captured["kwargs"]["scp"] is False


async def test_scp_server_uses_the_same_listener_with_scp_only(monkeypatch):
    captured = {}

    async def fake_listen(args, **kwargs):
        captured["kwargs"] = kwargs
        return "acceptor"

    monkeypatch.setattr(ssh_listen, "listen", fake_listen)
    args = cli.build_parser().parse_args(
        [
            "scp-server",
            "--base-url",
            "https://host.test",
            "--host-key",
            "/tmp/key",
            "--authorized-keys",
            "/tmp/authorized_keys",
        ]
    )
    assert await cli._start_scp_server(args) == "acceptor"
    assert captured["kwargs"]["terminal"] is False
    assert captured["kwargs"]["scp"] is True
    assert captured["kwargs"]["connect"] is cli.connect_server
    assert captured["kwargs"]["reconnect"] is session.reconnect


def test_ssh_server_enable_scp_defaults_off():
    parser = cli.build_parser()
    args = parser.parse_args(
        ["ssh-server", "--base-url", "https://host.test", "--host-key", "/tmp/key"]
    )
    assert args.enable_scp is False
    enabled = parser.parse_args(
        [
            "ssh-server",
            "--base-url",
            "https://host.test",
            "--host-key",
            "/tmp/key",
            "--enable-scp",
        ]
    )
    assert enabled.enable_scp is True


async def test_listen_rejects_terminal_and_scp_both_off():
    with pytest.raises(SystemExit, match="SCP"):
        await ssh_listen.listen(
            None,
            authorized_keys=None,
            resolve_token=lambda: "token",
            terminal=False,
            scp=False,
        )


def test_ssh_listen_selects_services_by_keyword():
    signature = inspect.signature(ssh_listen.listen)
    terminal = signature.parameters["terminal"]
    scp = signature.parameters["scp"]
    reconnect = signature.parameters["reconnect"]
    assert terminal.kind is inspect.Parameter.KEYWORD_ONLY
    assert terminal.default is inspect.Parameter.empty
    assert scp.kind is inspect.Parameter.KEYWORD_ONLY
    assert scp.default is inspect.Parameter.empty
    assert reconnect.default is None


# --- ssh-server --check-token ---


def _ssh_args(*extra):
    return cli.build_parser().parse_args(
        [
            "ssh-server",
            "--base-url",
            "https://127.0.0.1:1",
            "--host-key",
            "/tmp/key",
            "--authorized-keys",
            "/tmp/authorized_keys",
            *extra,
        ]
    )


class _CheckServer:
    def __init__(self, error=None):
        self.error = error
        self.listed = 0

    async def list_terminals(self):
        self.listed += 1
        if self.error:
            raise self.error
        return []


def _patch_check(monkeypatch, server):
    calls = {"listen": 0, "connect": 0}

    async def fake_listen(args, **kwargs):
        calls["listen"] += 1
        return "acceptor"

    async def fake_connect(args, token):
        calls["connect"] += 1
        return server

    monkeypatch.setattr(ssh_listen, "listen", fake_listen)
    monkeypatch.setattr(cli, "connect_server", fake_connect)
    monkeypatch.setattr(cli, "resolve_token", lambda: "tok-123")
    return calls


def test_ssh_server_check_token_flag_defaults_off():
    assert _ssh_args().check_token is False
    assert _ssh_args("--check-token").check_token is True


def test_token_unreachable_status_is_four():
    assert cli.EXIT_TOKEN_REJECTED == 3
    assert cli.EXIT_HUB_UNREACHABLE == 4


async def test_check_token_accepted_lists_terminals_then_listens(monkeypatch):
    server = _CheckServer()
    calls = _patch_check(monkeypatch, server)
    assert await cli._start_ssh_server(_ssh_args("--check-token")) == "acceptor"
    assert server.listed == 1
    assert calls["listen"] == 1


async def test_without_check_token_the_server_is_not_contacted(monkeypatch):
    server = _CheckServer()
    calls = _patch_check(monkeypatch, server)
    assert await cli._start_ssh_server(_ssh_args()) == "acceptor"
    assert server.listed == 0
    assert calls["connect"] == 0


async def test_check_token_rejected_does_not_listen(monkeypatch):
    server = _CheckServer(cli.AuthenticationRejected("GET /api/terminals returned HTTP 403"))
    calls = _patch_check(monkeypatch, server)
    with pytest.raises(cli.AuthenticationRejected):
        await cli._start_ssh_server(_ssh_args("--check-token"))
    assert calls["listen"] == 0


def _run_main(monkeypatch, argv):
    monkeypatch.setattr(sys, "argv", ["hubterm", *argv])
    with pytest.raises(SystemExit) as caught:
        cli.main()
    return caught.value.code


_CHECK_ARGV = [
    "ssh-server",
    "--base-url",
    "https://127.0.0.1:1",
    "--host-key",
    "/tmp/key",
    "--authorized-keys",
    "/tmp/authorized_keys",
    "--check-token",
]


def test_main_check_token_rejected_exits_three_and_does_not_listen(monkeypatch, capsys):
    server = _CheckServer(cli.AuthenticationRejected("GET /api/terminals returned HTTP 403"))
    calls = _patch_check(monkeypatch, server)
    assert _run_main(monkeypatch, _CHECK_ARGV) == 3
    assert calls["listen"] == 0
    assert "tok-123" not in capsys.readouterr().err


@pytest.mark.parametrize(
    "error",
    [
        connection.ConnectionError_("could not list terminals: timed out"),
        OSError("network is unreachable"),
        TimeoutError(),
    ],
)
def test_main_check_token_no_answer_exits_four_and_does_not_listen(monkeypatch, capsys, error):
    calls = _patch_check(monkeypatch, _CheckServer(error))
    assert _run_main(monkeypatch, _CHECK_ARGV) == 4
    assert calls["listen"] == 0
    assert "tok-123" not in capsys.readouterr().err


def test_main_check_token_connect_failure_exits_four(monkeypatch, capsys):
    calls = _patch_check(monkeypatch, _CheckServer())

    async def failing_connect(args, token):
        raise connection.ConnectionError_("could not connect: refused")

    monkeypatch.setattr(cli, "connect_server", failing_connect)
    assert _run_main(monkeypatch, _CHECK_ARGV) == 4
    assert calls["listen"] == 0
    assert "did not answer" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("error", "cause"),
    [
        (OSError(errno.EADDRINUSE, "Address already in use"), "Address already in use"),
        (FileNotFoundError(errno.ENOENT, "No such file or directory", "/tmp/key"), "/tmp/key"),
        (
            FileNotFoundError(errno.ENOENT, "No such file or directory", "/tmp/authorized_keys"),
            "/tmp/authorized_keys",
        ),
    ],
)
def test_main_check_token_local_failure_after_check_exits_one(monkeypatch, capsys, error, cause):
    server = _CheckServer()
    _patch_check(monkeypatch, server)

    async def failing_listen(args, **kwargs):
        raise error

    monkeypatch.setattr(ssh_listen, "listen", failing_listen)
    assert _run_main(monkeypatch, _CHECK_ARGV) == 1
    assert server.listed == 1
    err = capsys.readouterr().err
    assert "did not answer" not in err
    assert cause in err
    assert "tok-123" not in err
