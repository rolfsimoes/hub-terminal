"""`ssh-server` exec against a real shell on a real PTY (the fake's
`pty_shell` scenario), whose default termios turn `\\n` into `\\r\\n`."""

import asyncio
import base64
import contextlib
import contextvars
import logging
import secrets
import sys

import pytest

from hubterm import HubTerminal, JupyterServer, cli, ssh_terminal
from hubterm import connection as hub_connection
from tests.support.fake_jupyter import TOKEN

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not sys.platform.startswith("linux"), reason="needs a Linux PTY"),
]


async def run_exec(fake_jupyter, command, *, pty_requested):
    """The exec path of `handle_client` without SSH: type
    `_exec_input_lines` into a new terminal, collect its output until the
    terminal ends, parse it with `_parse_exec_output`."""
    token = secrets.token_hex(16)
    begin, end = f"__JT_BEGIN_{token}__", f"__JT_END_{token}__:"
    lines = ssh_terminal._exec_input_lines(command, begin, end, pty_requested)
    fake_jupyter.reset({"pty_shell": True})
    server = await JupyterServer.connect(
        fake_jupyter.base_url,
        TOKEN,
        ssl_context=fake_jupyter.client_ssl_context,
        timeout=2,
    )
    terminal = await server.open_terminal()
    chunks = []

    async def input_stream():
        for line in lines:
            yield line

    try:
        await terminal.attach(input_stream(), chunks.append)
    finally:
        await terminal.close()
    return ssh_terminal._parse_exec_output("".join(chunks), begin, end)


async def test_exec_without_pty_returns_lines_without_carriage_returns(fake_jupyter):
    result = await run_exec(fake_jupyter, "printf 'a\\nb\\n'", pty_requested=False)
    assert result == ("a\nb\n", 0)


async def test_exec_without_pty_returns_the_exit_status(fake_jupyter):
    result = await run_exec(fake_jupyter, "printf 'a\\n'; exit 3", pty_requested=False)
    assert result == ("a\n", 3)


async def test_exec_without_pty_keeps_a_lone_carriage_return(fake_jupyter):
    result = await run_exec(fake_jupyter, "printf 'a\\rb\\n'", pty_requested=False)
    assert result == ("a\rb\n", 0)


async def test_exec_with_pty_still_ends_lines_in_crlf(fake_jupyter):
    result = await run_exec(fake_jupyter, "printf 'a\\nb\\n'", pty_requested=True)
    assert result == ("a\r\nb\r\n", 0)


async def test_exec_base64_round_trip_of_binary_bytes(fake_jupyter, tmp_path):
    original = secrets.token_bytes(6000) + b"\r\n\n\r" * 64
    path = tmp_path / "blob.bin"
    path.write_bytes(original)
    result = await run_exec(fake_jupyter, f"base64 -w0 {path}", pty_requested=False)
    assert result is not None
    body, status = result
    assert status == 0
    assert base64.b64decode(body, validate=True) == original


@contextlib.asynccontextmanager
async def ssh_bridge(fake_jupyter, tmp_path, monkeypatch, *, reconnect=False):
    """Run the real `ssh-server` listener on 127.0.0.1 against the fake.

    Contract for production: `cli._start_ssh_server(args)` is a coroutine
    that does everything `cmd_ssh_server(args)` does up to and including
    `asyncssh.listen(...)`, and returns the asyncssh `SSHAcceptor` without
    waiting; `cmd_ssh_server` awaits it and then waits forever. The port
    comes from `acceptor.get_port()` (here `--listen-port 0`)."""
    asyncssh = pytest.importorskip("asyncssh")
    for name in ("JUPYTER_SOCKS_HOST", "JUPYTER_SOCKS_PORT", "JUPYTER_SESSION_TIMEOUT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("JUPYTER_TOKEN", TOKEN)
    host_key = tmp_path / "host_key"
    asyncssh.generate_private_key("ssh-ed25519").write_private_key(str(host_key))
    client_key, authorized = client_authorized(asyncssh, tmp_path)
    args = cli.build_parser().parse_args(
        [
            "ssh-server",
            "--base-url",
            fake_jupyter.base_url,
            "--insecure-tls",
            "--timeout",
            "2",
            "--reconnect" if reconnect else "--no-reconnect",
            "--host-key",
            str(host_key),
            "--authorized-keys",
            str(authorized),
            "--listen-host",
            "127.0.0.1",
            "--listen-port",
            "0",
        ]
    )
    acceptor = await cli._start_ssh_server(args)
    token = _CLIENT_KEY.set(str(client_key))
    try:
        yield acceptor.get_port()
    finally:
        _CLIENT_KEY.reset(token)
        acceptor.close()
        await acceptor.wait_closed()


async def test_ssh_exec_end_to_end_without_pty(fake_jupyter, tmp_path, monkeypatch):
    asyncssh = pytest.importorskip("asyncssh")
    fake_jupyter.reset({"pty_shell": True})
    async with ssh_bridge(fake_jupyter, tmp_path, monkeypatch) as port:
        async with ssh_connect(asyncssh, port) as connection:
            result = await connection.run("printf 'a\\nb\\n'; exit 3")
    assert result.stdout == "a\nb\n"
    assert result.exit_status == 3


async def test_ssh_exec_forwards_one_line_of_stdin(fake_jupyter, tmp_path, monkeypatch):
    asyncssh = pytest.importorskip("asyncssh")
    fake_jupyter.reset({"pty_shell": True})
    async with ssh_bridge(fake_jupyter, tmp_path, monkeypatch) as port:
        async with ssh_connect(asyncssh, port) as connection:
            result = await run_with_timeout(
                connection.run("read -r x; echo got=$x", input="abc\n"),
                "exec",
            )
    assert result.exit_status == 0
    assert result.stdout == "got=abc\n"


async def test_ssh_exec_forwards_stdin_through_eof(fake_jupyter, tmp_path, monkeypatch):
    asyncssh = pytest.importorskip("asyncssh")
    fake_jupyter.reset({"pty_shell": True})
    async with ssh_bridge(fake_jupyter, tmp_path, monkeypatch) as port:
        async with ssh_connect(asyncssh, port) as connection:
            result = await run_with_timeout(
                connection.run("wc -l", input="a\nb\n"),
                "exec",
            )
    assert result.exit_status == 0
    assert result.stdout.strip() == "2"


async def test_ssh_exec_without_stdin_still_prints_its_output(fake_jupyter, tmp_path, monkeypatch):
    asyncssh = pytest.importorskip("asyncssh")
    fake_jupyter.reset({"pty_shell": True})
    async with ssh_bridge(fake_jupyter, tmp_path, monkeypatch) as port:
        async with ssh_connect(asyncssh, port) as connection:
            result = await run_with_timeout(connection.run("echo ok"), "exec")
    assert result.exit_status == 0
    assert result.stdout == "ok\n"


# Well under the 10 s per-test timeout, so a hang fails as an assertion.
EXEC_TIMEOUT = 5.0
_CLIENT_KEY = contextvars.ContextVar("hubterm_ssh_test_client_key")


def client_authorized(asyncssh, directory):
    client_key = directory / "client_key"
    authorized = directory / "authorized_keys"
    key = asyncssh.generate_private_key("ssh-ed25519")
    key.write_private_key(str(client_key))
    client_key.chmod(0o600)
    public = key.export_public_key()
    authorized.write_bytes(public if isinstance(public, bytes) else public.encode())
    authorized.chmod(0o600)
    return client_key, authorized


def ssh_connect(asyncssh, port, username="exec", client_key=None):
    if client_key is not None:
        keys = [client_key]
    else:
        try:
            keys = [_CLIENT_KEY.get()]
        except LookupError:
            keys = None
    return asyncssh.connect(
        "127.0.0.1",
        port,
        username=username,
        known_hosts=None,
        client_keys=keys,
        agent_path=None,
    )


async def run_with_timeout(awaitable, what):
    try:
        return await asyncio.wait_for(awaitable, EXEC_TIMEOUT)
    except TimeoutError:
        pytest.fail(f"{what} did not return within {EXEC_TIMEOUT} s")


async def eventually(predicate, timeout=EXEC_TIMEOUT):
    """Poll `predicate` until true; False if `timeout` passes first."""
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() > deadline:
            return False
        await asyncio.sleep(0.05)
    return True


def shell_output(fake_jupyter):
    return "".join(
        event.message[1] for event in fake_jupyter.transcript.events if event.kind == "wss_sent"
    )


def shell_input(fake_jupyter):
    return "".join(
        event.message[1]
        for event in fake_jupyter.transcript.events
        if event.kind == "wss_received" and event.message[:1] == ["stdin"]
    )


def deleted_terminals(fake_jupyter):
    return [
        event.terminal
        for event in fake_jupyter.transcript.events
        if event.kind == "terminal_deleted"
    ]


@contextlib.asynccontextmanager
async def pty_shells(fake_jupyter, terminals=()):
    """The `pty_shell` scenario with `terminals` already on the server,
    ended with every shell and every process they left (detached ones too)
    killed. The reset runs off this loop, so the bridge can still answer
    the fake's websocket close until the fake is idle."""
    fake_jupyter.reset({"pty_shell": True, "terminals": list(terminals)})
    try:
        yield
    finally:
        await asyncio.to_thread(fake_jupyter.reset)
        await asyncio.to_thread(fake_jupyter.wait_idle)
        assert await eventually(lambda: fake_jupyter.pty_processes() == [], 2)


@pytest.mark.parametrize(
    "command",
    [
        "sleep 30 & echo started",
        "setsid sleep 30 & echo started",
    ],
)
async def test_ssh_exec_returns_while_a_background_child_holds_the_terminal(
    fake_jupyter,
    tmp_path,
    monkeypatch,
    command,
):
    # The child keeps the PTY slave open, so the terminal never ends;
    # the exec must end at its END marker and status line.
    asyncssh = pytest.importorskip("asyncssh")
    async with pty_shells(fake_jupyter):
        async with ssh_bridge(fake_jupyter, tmp_path, monkeypatch) as port:
            async with ssh_connect(asyncssh, port) as connection:
                result = await run_with_timeout(connection.run(command), command)
    assert result.stdout == "started\n"
    assert result.exit_status == 0


async def test_ssh_exec_returns_after_setsid_nohup_child(fake_jupyter, tmp_path, monkeypatch):
    # GNU nohup moves stdin, stdout and stderr off a terminal, so this
    # child does not hold the PTY; its notice may land in the output.
    asyncssh = pytest.importorskip("asyncssh")
    command = "setsid nohup sleep 30 & echo started"
    async with pty_shells(fake_jupyter):
        async with ssh_bridge(fake_jupyter, tmp_path, monkeypatch) as port:
            async with ssh_connect(asyncssh, port) as connection:
                result = await run_with_timeout(connection.run(command), command)
    assert "started\n" in result.stdout
    assert result.exit_status == 0


def _wrapper_with_bad_status(after_end):
    """An `_exec_input_lines` stand-in whose wrapper prints `after_end`
    after the END marker in place of the status line, then exits."""
    real_input_lines = ssh_terminal._exec_input_lines

    def input_lines(command, begin, end, pty_requested):
        stty = real_input_lines(command, begin, end, pty_requested)[0]
        return [
            stty,
            f"printf '%s\\n' '{begin}'; echo a; printf '\\n%s{after_end}' '{end}'; exit\r",
        ]

    return input_lines


@pytest.mark.parametrize("after_end", ["", "x\\n"])
async def test_ssh_exec_with_unparsable_status_exits_255(
    fake_jupyter,
    tmp_path,
    monkeypatch,
    after_end,
):
    asyncssh = pytest.importorskip("asyncssh")
    monkeypatch.setattr(ssh_terminal, "_exec_input_lines", _wrapper_with_bad_status(after_end))
    async with pty_shells(fake_jupyter):
        async with ssh_bridge(fake_jupyter, tmp_path, monkeypatch) as port:
            async with ssh_connect(asyncssh, port) as connection:
                result = await run_with_timeout(connection.run("true"), "exec")
    assert result.exit_status == 255
    assert "hubterm: could not parse exec output" in result.stderr


async def test_ssh_exec_deletes_its_terminal_when_it_ends(fake_jupyter, tmp_path, monkeypatch):
    asyncssh = pytest.importorskip("asyncssh")
    async with pty_shells(fake_jupyter):
        async with ssh_bridge(fake_jupyter, tmp_path, monkeypatch) as port:
            async with ssh_connect(asyncssh, port) as connection:
                result = await run_with_timeout(connection.run("printf 'a\\n'"), "exec")
            assert result.stdout == "a\n"
            assert await eventually(lambda: fake_jupyter.terminal_names == [])
            assert deleted_terminals(fake_jupyter) == ["terminal-1"]


async def test_ssh_exec_deletes_its_terminal_after_a_parse_failure(
    fake_jupyter,
    tmp_path,
    monkeypatch,
):
    asyncssh = pytest.importorskip("asyncssh")
    monkeypatch.setattr(ssh_terminal, "_exec_input_lines", _wrapper_with_bad_status(""))
    async with pty_shells(fake_jupyter):
        async with ssh_bridge(fake_jupyter, tmp_path, monkeypatch) as port:
            async with ssh_connect(asyncssh, port) as connection:
                await run_with_timeout(connection.run("true"), "exec")
            assert await eventually(lambda: fake_jupyter.terminal_names == [])
            assert deleted_terminals(fake_jupyter) == ["terminal-1"]


async def test_ssh_exec_deletes_its_terminal_when_the_client_disconnects(
    fake_jupyter,
    tmp_path,
    monkeypatch,
):
    asyncssh = pytest.importorskip("asyncssh")
    async with pty_shells(fake_jupyter):
        async with ssh_bridge(fake_jupyter, tmp_path, monkeypatch) as port:
            connection = await ssh_connect(asyncssh, port)
            try:
                # `jt_%s` keeps the marker out of the echoed command line.
                await connection.create_process("printf 'jt_%s\\n' ready; sleep 30")
                assert await eventually(lambda: "jt_ready" in shell_output(fake_jupyter))
            finally:
                connection.close()
                await connection.wait_closed()
            assert await eventually(lambda: fake_jupyter.terminal_names == [])
            assert deleted_terminals(fake_jupyter) == ["terminal-1"]


@pytest.mark.parametrize(
    ("username", "terminal_name"),
    [("work", "work"), ("new", "terminal-1")],
)
async def test_ssh_interactive_session_keeps_its_terminal(
    fake_jupyter,
    tmp_path,
    monkeypatch,
    username,
    terminal_name,
):
    asyncssh = pytest.importorskip("asyncssh")
    existing = [] if username == "new" else [terminal_name]
    async with pty_shells(fake_jupyter, existing):
        async with ssh_bridge(fake_jupyter, tmp_path, monkeypatch) as port:
            async with ssh_connect(asyncssh, port, username=username) as connection:
                process = await connection.create_process(term_type="xterm")
                process.stdin.write("printf 'jt_%s\\n' ready\r")
                assert await eventually(lambda: "jt_ready" in shell_output(fake_jupyter))
            assert await eventually(
                lambda: any(
                    event.kind == "wss_close" and event.terminal == terminal_name
                    for event in fake_jupyter.transcript.events
                )
            )
            # Give a wrong delete, sent after the websocket closed, time to land.
            await asyncio.sleep(0.5)
            assert fake_jupyter.terminal_names == [terminal_name]
            assert deleted_terminals(fake_jupyter) == []


async def test_ssh_exec_with_an_empty_term_type_keeps_crlf(fake_jupyter, tmp_path, monkeypatch):
    # `ssh -t` with TERM unset sends a pty request with an empty term type;
    # it is a pty exec all the same, so the remote PTY keeps `onlcr`.
    # (The bridge runs with asyncssh's line editor off, so nothing else rewrites the output.)
    asyncssh = pytest.importorskip("asyncssh")
    async with pty_shells(fake_jupyter):
        async with ssh_bridge(fake_jupyter, tmp_path, monkeypatch) as port:
            async with ssh_connect(asyncssh, port) as connection:
                result = await run_with_timeout(
                    connection.run("printf 'a\\nb\\n'", request_pty="force", term_type=None),
                    "exec",
                )
    assert result.stdout == "a\r\nb\r\n"
    assert result.exit_status == 0


@pytest.mark.parametrize("term_type", ["xterm", None])
async def test_ssh_interactive_pty_sends_keys_before_enter(
    fake_jupyter,
    tmp_path,
    monkeypatch,
    term_type,
):
    # With a pty the remote PTY owns line editing: each key goes to the
    # terminal as it is typed. The bridge runs with asyncssh's line editor off, so this holds
    # for any term type, including an empty one.
    asyncssh = pytest.importorskip("asyncssh")
    async with pty_shells(fake_jupyter, ["work"]):
        async with ssh_bridge(fake_jupyter, tmp_path, monkeypatch) as port:
            async with ssh_connect(asyncssh, port, username="work") as connection:
                process = await connection.create_process(
                    request_pty="force",
                    term_type=term_type,
                )
                process.stdin.write("jt_typed")
                assert await eventually(lambda: "jt_typed" in shell_input(fake_jupyter))


@contextlib.asynccontextmanager
async def pty_shells_hanging_delete(fake_jupyter):
    """`pty_shells`, with every DELETE accepted and never answered."""
    async with pty_shells(fake_jupyter):
        fake_jupyter.reset({"pty_shell": True, "hang_delete": True})
        yield


async def test_ssh_exec_returns_its_status_while_the_delete_never_answers(
    fake_jupyter,
    tmp_path,
    monkeypatch,
):
    # The status goes out before the delete, which is bounded by --timeout
    # (2 s here) and cannot change what was already sent.
    asyncssh = pytest.importorskip("asyncssh")
    async with pty_shells_hanging_delete(fake_jupyter):
        async with ssh_bridge(fake_jupyter, tmp_path, monkeypatch) as port:
            async with ssh_connect(asyncssh, port) as connection:
                result = await run_with_timeout(connection.run("echo ok"), "exec")
    assert result.stdout == "ok\n"
    assert result.exit_status == 0


async def test_ssh_exec_logs_an_exception_from_the_attach_task(
    fake_jupyter,
    tmp_path,
    monkeypatch,
    caplog,
):
    asyncssh = pytest.importorskip("asyncssh")

    async def failing_attach(self, input_stream, output_stream):
        raise RuntimeError("attach_boom")

    monkeypatch.setattr(HubTerminal, "attach", failing_attach)
    caplog.set_level(logging.DEBUG)
    async with pty_shells(fake_jupyter):
        async with ssh_bridge(fake_jupyter, tmp_path, monkeypatch) as port:
            async with ssh_connect(asyncssh, port) as connection:
                result = await run_with_timeout(connection.run("echo ok"), "exec")
    assert result.exit_status == 255
    assert "hubterm: could not parse exec output" in result.stderr
    assert any(
        record.levelno >= logging.WARNING
        and "attach_boom"
        in record.getMessage() + str(record.exc_info[1] if record.exc_info else "")
        for record in caplog.records
    )


async def test_ssh_exec_cancels_its_tasks_when_closing_the_terminal_raises(
    fake_jupyter,
    tmp_path,
    monkeypatch,
):
    asyncssh = pytest.importorskip("asyncssh")

    async def failing_close(self):
        raise RuntimeError("close_boom")

    monkeypatch.setattr(HubTerminal, "close", failing_close)

    def leftover_attach_tasks():
        return [
            task
            for task in asyncio.all_tasks()
            if not task.done()
            and getattr(task.get_coro(), "__qualname__", "").endswith("HubTerminal.attach")
        ]

    async with pty_shells(fake_jupyter):
        async with ssh_bridge(fake_jupyter, tmp_path, monkeypatch) as port:
            async with ssh_connect(asyncssh, port) as connection:
                result = await run_with_timeout(connection.run("echo ok"), "exec")
            assert result.stdout == "ok\n"
            assert result.exit_status == 0
            assert await eventually(lambda: leftover_attach_tasks() == [], 1)


async def test_ssh_exec_with_an_xterm_pty_ends_lines_in_one_crlf(
    fake_jupyter,
    tmp_path,
    monkeypatch,
):
    # Like OpenSSH `ssh -t`: the remote PTY's `onlcr` gives `\r\n`, and
    # nothing on the bridge adds a second `\r` (asyncssh's line editor, which the bridge
    # leaves off, would turn each `\n` into `\r\n`).
    asyncssh = pytest.importorskip("asyncssh")
    async with pty_shells(fake_jupyter):
        async with ssh_bridge(fake_jupyter, tmp_path, monkeypatch) as port:
            async with ssh_connect(asyncssh, port) as connection:
                result = await run_with_timeout(
                    connection.run("printf 'a\\nb\\n'", term_type="xterm"),
                    "exec",
                )
    assert result.stdout == "a\r\nb\r\n"
    assert result.exit_status == 0


def failing_resize(monkeypatch):
    async def resize(self, rows, cols):
        raise RuntimeError("resize_boom")

    monkeypatch.setattr(HubTerminal, "resize", resize)


async def test_ssh_exec_exits_255_when_the_first_resize_fails(fake_jupyter, tmp_path, monkeypatch):
    asyncssh = pytest.importorskip("asyncssh")
    failing_resize(monkeypatch)
    async with pty_shells(fake_jupyter):
        async with ssh_bridge(fake_jupyter, tmp_path, monkeypatch) as port:
            async with ssh_connect(asyncssh, port) as connection:
                try:
                    result = await run_with_timeout(
                        connection.run("echo ok", term_type="xterm", term_size=(80, 24)),
                        "exec",
                    )
                except (asyncssh.Error, OSError) as error:
                    pytest.fail(f"no exit status, the connection failed: {error!r}")
    assert result.exit_status == 255


async def test_ssh_exec_deletes_its_terminal_when_the_first_resize_fails(
    fake_jupyter,
    tmp_path,
    monkeypatch,
):
    asyncssh = pytest.importorskip("asyncssh")
    failing_resize(monkeypatch)
    async with pty_shells(fake_jupyter):
        async with ssh_bridge(fake_jupyter, tmp_path, monkeypatch) as port:
            with contextlib.suppress(asyncssh.Error, OSError):
                async with ssh_connect(asyncssh, port) as connection:
                    await run_with_timeout(
                        connection.run("echo ok", term_type="xterm", term_size=(80, 24)),
                        "exec",
                    )
            assert await eventually(lambda: fake_jupyter.terminal_names == [], 3)
            assert deleted_terminals(fake_jupyter) == ["terminal-1"]


def runs_handle_client(task):
    # asyncssh 2.25 awaits the handler inside a coroutine of its own.
    coro = task.get_coro()
    while coro is not None:
        if getattr(coro, "__qualname__", "").endswith("handle_client"):
            return True
        coro = getattr(coro, "cr_await", None)
    return False


def running_handlers():
    return [task for task in asyncio.all_tasks() if not task.done() and runs_handle_client(task)]


async def test_ssh_exec_does_not_write_to_a_channel_the_client_closed_at_the_end(
    fake_jupyter,
    tmp_path,
    monkeypatch,
    caplog,
):
    # Seam: the first `HubTerminal.close()` runs right after the END
    # marker, before the body is written. It waits there until the client
    # has closed its channel, which puts the client's close and the END
    # marker in the same window, deterministically.
    asyncssh = pytest.importorskip("asyncssh")
    real_close = HubTerminal.close
    closing = asyncio.Event()
    client_closed = asyncio.Event()

    async def close_then_wait_for_the_client(self):
        await real_close(self)
        if not closing.is_set():
            closing.set()
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(client_closed.wait(), 3)

    monkeypatch.setattr(HubTerminal, "close", close_then_wait_for_the_client)
    caplog.set_level(logging.DEBUG)
    async with pty_shells(fake_jupyter):
        async with ssh_bridge(fake_jupyter, tmp_path, monkeypatch) as port:
            async with ssh_connect(asyncssh, port) as connection:
                process = await connection.create_process("printf 'a\\n'")
                await run_with_timeout(closing.wait(), "the END marker")
                process.close()
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(process.wait_closed(), 2)
                # Let the bridge see the channel close before it goes on.
                await asyncio.sleep(0.2)
                client_closed.set()
                assert await eventually(lambda: running_handlers() == [], 3)
    broken = [
        record
        for record in caplog.records
        if (record.exc_info and isinstance(record.exc_info[1], BrokenPipeError))
        or "BrokenPipeError" in record.getMessage()
    ]
    assert broken == []


def record_exit_statuses(monkeypatch, asyncssh):
    statuses = []
    real_exit = asyncssh.SSHServerProcess.exit

    def exit_(self, status):
        statuses.append(status)
        real_exit(self, status)

    monkeypatch.setattr(asyncssh.SSHServerProcess, "exit", exit_)
    return statuses


async def test_ssh_exec_interrupted_by_a_client_disconnect_exits_255(
    fake_jupyter,
    tmp_path,
    monkeypatch,
):
    asyncssh = pytest.importorskip("asyncssh")
    statuses = record_exit_statuses(monkeypatch, asyncssh)
    async with pty_shells(fake_jupyter):
        async with ssh_bridge(fake_jupyter, tmp_path, monkeypatch) as port:
            connection = await ssh_connect(asyncssh, port)
            try:
                await connection.create_process("printf 'jt_%s\\n' ready; sleep 30")
                assert await eventually(lambda: "jt_ready" in shell_output(fake_jupyter))
            finally:
                connection.close()
                await connection.wait_closed()
            assert await eventually(lambda: running_handlers() == [], 3)
    assert statuses == [255]


async def test_ssh_exec_whose_handler_is_cancelled_exits_255(
    fake_jupyter,
    tmp_path,
    monkeypatch,
):
    asyncssh = pytest.importorskip("asyncssh")
    statuses = record_exit_statuses(monkeypatch, asyncssh)
    async with pty_shells(fake_jupyter):
        async with ssh_bridge(fake_jupyter, tmp_path, monkeypatch) as port:
            async with ssh_connect(asyncssh, port) as connection:
                await connection.create_process("printf 'jt_%s\\n' ready; sleep 30")
                assert await eventually(lambda: "jt_ready" in shell_output(fake_jupyter))
                handlers = running_handlers()
                assert len(handlers) == 1
                handlers[0].cancel()
                assert await eventually(lambda: running_handlers() == [], 3)
    assert statuses == [255]


async def test_ssh_exec_status_arrives_well_before_the_hanging_delete_times_out(
    fake_jupyter,
    tmp_path,
    monkeypatch,
):
    # Guard for the order: a DELETE awaited before the status would hold
    # the client for the whole --timeout (2 s here).
    asyncssh = pytest.importorskip("asyncssh")
    loop = asyncio.get_running_loop()
    async with pty_shells_hanging_delete(fake_jupyter):
        async with ssh_bridge(fake_jupyter, tmp_path, monkeypatch) as port:
            async with ssh_connect(asyncssh, port) as connection:
                started = loop.time()
                result = await run_with_timeout(connection.run("echo ok"), "exec")
                elapsed = loop.time() - started
    assert result.exit_status == 0
    assert elapsed < 1.5


async def read_all(stream):
    chunks = []
    while True:
        data = await stream.read(4096)
        if not data:
            return "".join(chunks)
        chunks.append(data)


async def test_ssh_interactive_output_ends_lines_in_one_crlf(fake_jupyter, tmp_path, monkeypatch):
    # The remote PTY's `onlcr` gives `\r\n`; asyncssh's line editor must not add a `\r`.
    asyncssh = pytest.importorskip("asyncssh")
    chunks = []
    async with pty_shells(fake_jupyter, ["work"]):
        async with ssh_bridge(fake_jupyter, tmp_path, monkeypatch) as port:
            async with ssh_connect(asyncssh, port, username="work") as connection:
                process = await connection.create_process(term_type="xterm", term_size=(80, 24))

                async def collect():
                    while True:
                        data = await process.stdout.read(4096)
                        if not data:
                            return
                        chunks.append(data)

                reader = asyncio.ensure_future(collect())
                process.stdin.write("printf 'jt_%s\\n' A B\r")
                assert await eventually(lambda: "jt_B" in "".join(chunks))
                await asyncio.sleep(0.3)
                reader.cancel()
    received = "".join(chunks)
    assert "jt_A\r\njt_B\r\n" in received
    assert "\r\r\n" not in received


async def test_ssh_exec_with_a_pty_adds_no_space_backspace_at_the_terminal_width(
    fake_jupyter,
    tmp_path,
    monkeypatch,
):
    # asyncssh's line editor appends `' \b'` when output ends exactly at the width.
    asyncssh = pytest.importorskip("asyncssh")
    async with pty_shells(fake_jupyter):
        async with ssh_bridge(fake_jupyter, tmp_path, monkeypatch) as port:
            async with ssh_connect(asyncssh, port) as connection:
                result = await run_with_timeout(
                    connection.run("printf '%5s' x", term_type="xterm", term_size=(5, 24)),
                    "exec",
                )
    assert "\x20\x08" not in result.stdout
    assert result.stdout == "    x"


async def test_ssh_exec_with_a_pty_gives_the_raw_pty_bytes(fake_jupyter, tmp_path, monkeypatch):
    # Guard: like `ssh -t`, a command's own `\r\n` becomes `\r\r\n` through onlcr.
    asyncssh = pytest.importorskip("asyncssh")
    async with pty_shells(fake_jupyter):
        async with ssh_bridge(fake_jupyter, tmp_path, monkeypatch) as port:
            async with ssh_connect(asyncssh, port) as connection:
                result = await run_with_timeout(
                    connection.run("printf 'a\\nb\\r\\nc\\n'", term_type="xterm"),
                    "exec",
                )
    assert result.stdout == "a\r\nb\r\r\nc\r\n"


async def test_ssh_interactive_reports_a_failed_first_resize(fake_jupyter, tmp_path, monkeypatch):
    asyncssh = pytest.importorskip("asyncssh")
    failing_resize(monkeypatch)
    async with pty_shells(fake_jupyter, ["work"]):
        async with ssh_bridge(fake_jupyter, tmp_path, monkeypatch) as port:
            async with ssh_connect(asyncssh, port, username="work") as connection:
                process = await connection.create_process(term_type="xterm", term_size=(80, 24))
                stderr = await run_with_timeout(read_all(process.stderr), "stderr")
                await run_with_timeout(process.wait_closed(), "the session")
    assert "hubterm: could not set the terminal size" in stderr
    assert "hubterm: could not set the terminal size\r\n" in stderr
    assert process.exit_status == 1


async def test_ssh_exec_warns_when_the_terminal_delete_fails(
    fake_jupyter,
    tmp_path,
    monkeypatch,
    caplog,
):
    asyncssh = pytest.importorskip("asyncssh")

    async def failing_delete(self, name):
        raise ssh_terminal.ConnectionError_("delete_boom")

    monkeypatch.setattr(JupyterServer, "close_terminal", failing_delete)
    caplog.set_level(logging.DEBUG)
    async with pty_shells(fake_jupyter):
        async with ssh_bridge(fake_jupyter, tmp_path, monkeypatch) as port:
            async with ssh_connect(asyncssh, port) as connection:
                result = await run_with_timeout(connection.run("echo ok"), "exec")
            assert await eventually(lambda: delete_warnings(caplog), 3)
    assert result.stdout == "ok\n"
    assert result.exit_status == 0


def delete_warnings(caplog):
    return [
        record
        for record in caplog.records
        if record.name.startswith("hubterm")
        and record.levelno == logging.WARNING
        and "delet" in record.getMessage().lower()
    ]


async def test_ssh_exec_logs_nothing_when_the_terminal_has_already_ended(
    fake_jupyter,
    tmp_path,
    monkeypatch,
    caplog,
):
    asyncssh = pytest.importorskip("asyncssh")
    real_close = JupyterServer.close_terminal
    outcomes = []

    async def close_after_it_is_gone(self, name):
        # The terminal ends by itself first, so the server answers 404 to the next delete.
        await real_close(self, name)
        try:
            await real_close(self, name)
        except Exception as error:
            outcomes.append(type(error))
            raise
        outcomes.append(None)

    monkeypatch.setattr(JupyterServer, "close_terminal", close_after_it_is_gone)
    caplog.set_level(logging.DEBUG)
    async with pty_shells(fake_jupyter):
        async with ssh_bridge(fake_jupyter, tmp_path, monkeypatch) as port:
            async with ssh_connect(asyncssh, port) as connection:
                result = await run_with_timeout(connection.run("echo ok"), "exec")
            # The delete was answered with 404 and the handler has finished with it.
            assert await eventually(lambda: outcomes, 3)
            assert await eventually(lambda: running_handlers() == [], 3)
    assert outcomes == [hub_connection.TerminalNotFound]
    assert result.stdout == "ok\n"
    assert result.exit_status == 0
    records = [r for r in caplog.records if r.name.startswith("hubterm")]
    assert [r for r in records if "delet" in r.getMessage().lower()] == []
    assert [r for r in records if r.exc_info] == []


async def test_ssh_exec_warns_when_the_terminal_delete_times_out(
    fake_jupyter,
    tmp_path,
    monkeypatch,
    caplog,
):
    asyncssh = pytest.importorskip("asyncssh")
    caplog.set_level(logging.DEBUG)
    async with pty_shells_hanging_delete(fake_jupyter):
        async with ssh_bridge(fake_jupyter, tmp_path, monkeypatch) as port:
            async with ssh_connect(asyncssh, port) as connection:
                result = await run_with_timeout(connection.run("echo ok"), "exec")
            assert await eventually(lambda: delete_warnings(caplog), 4)
    assert result.stdout == "ok\n"
    assert result.exit_status == 0


async def stderr_of_failed_open(fake_jupyter, tmp_path, monkeypatch, **run_kwargs):
    asyncssh = pytest.importorskip("asyncssh")

    async def failing_open(self):
        raise ssh_terminal.ConnectionError_("open_boom")

    monkeypatch.setattr(JupyterServer, "open_terminal", failing_open)
    async with pty_shells(fake_jupyter):
        async with ssh_bridge(fake_jupyter, tmp_path, monkeypatch) as port:
            async with ssh_connect(asyncssh, port) as connection:
                return await run_with_timeout(connection.run("true", **run_kwargs), "exec")


async def test_ssh_exec_with_a_pty_ends_the_open_error_in_crlf(fake_jupyter, tmp_path, monkeypatch):
    result = await stderr_of_failed_open(fake_jupyter, tmp_path, monkeypatch, term_type="xterm")
    assert result.exit_status == 1
    assert "hubterm: open_boom\r\n" in result.stderr + result.stdout


async def test_ssh_exec_without_a_pty_ends_the_open_error_in_lf(
    fake_jupyter, tmp_path, monkeypatch
):
    result = await stderr_of_failed_open(fake_jupyter, tmp_path, monkeypatch)
    assert result.exit_status == 1
    assert result.stderr.endswith("hubterm: open_boom\n")
    assert "\r" not in result.stderr


@pytest.mark.parametrize(
    ("run_kwargs", "ending"),
    [({"term_type": "xterm"}, "\r\n"), ({}, "\n")],
    ids=["pty", "no-pty"],
)
async def test_ssh_exec_ends_the_parse_failure_message_by_pty(
    fake_jupyter,
    tmp_path,
    monkeypatch,
    run_kwargs,
    ending,
):
    asyncssh = pytest.importorskip("asyncssh")
    monkeypatch.setattr(ssh_terminal, "_exec_input_lines", _wrapper_with_bad_status(""))
    async with pty_shells(fake_jupyter):
        async with ssh_bridge(fake_jupyter, tmp_path, monkeypatch) as port:
            async with ssh_connect(asyncssh, port) as connection:
                result = await run_with_timeout(connection.run("true", **run_kwargs), "exec")
    message = "hubterm: could not parse exec output"
    assert (result.stderr + result.stdout).endswith(message + ending)
    if not run_kwargs:
        assert "\r" not in result.stderr


async def test_ssh_interactive_exits_1_when_the_resize_after_a_reconnect_fails(
    fake_jupyter,
    tmp_path,
    monkeypatch,
    caplog,
):
    asyncssh = pytest.importorskip("asyncssh")
    real_resize = HubTerminal.resize
    calls = []

    async def resize(self, rows, cols):
        calls.append((rows, cols))
        if len(calls) > 1:
            raise RuntimeError("resize_boom")
        await real_resize(self, rows, cols)

    async def reconnect(server, name, args, write):
        return await server.open_terminal(name)

    monkeypatch.setattr(HubTerminal, "resize", resize)
    monkeypatch.setattr(HubTerminal, "disconnect_reason", property(lambda self: "dropped"))
    monkeypatch.setattr("hubterm.session.reconnect", reconnect)
    statuses = record_exit_statuses(monkeypatch, asyncssh)
    caplog.set_level(logging.DEBUG)
    async with pty_shells(fake_jupyter, ["work"]):
        async with ssh_bridge(fake_jupyter, tmp_path, monkeypatch, reconnect=True) as port:
            async with ssh_connect(asyncssh, port, username="work") as connection:
                process = await connection.create_process(term_type="xterm", term_size=(80, 24))
                await asyncio.sleep(0.3)
                process.stdin.write_eof()
                await run_with_timeout(process.wait_closed(), "the session")
    assert len(calls) == 2
    assert process.exit_status == 1
    assert statuses == [1]
    assert any(
        record.name.startswith("hubterm")
        and record.levelno == logging.WARNING
        and "resize" in record.getMessage().lower()
        for record in caplog.records
    )
    assert [r for r in caplog.records if r.levelno >= logging.ERROR] == []
    assert deleted_terminals(fake_jupyter) == []


@pytest.fixture
def example_bridge(fake_jupyter, tmp_path, monkeypatch):
    """examples/ssh_bridge.py's own `main()`, with `asyncssh.listen` redirected to
    127.0.0.1 on a free port and a generated host key. Returns `(module, acceptors)`;
    the port is `acceptors[0].get_port()` once `main()` has started listening."""
    asyncssh = pytest.importorskip("asyncssh")
    import importlib.util
    import pathlib

    examples = pathlib.Path(__file__).resolve().parents[2] / "examples"
    monkeypatch.syspath_prepend(str(examples))
    spec = importlib.util.spec_from_file_location("example_ssh_bridge", examples / "ssh_bridge.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setenv("JUPYTER_BASE_URL", fake_jupyter.base_url)
    monkeypatch.setenv("JUPYTER_TOKEN", TOKEN)
    monkeypatch.setenv("JUPYTER_INSECURE_TLS", "1")
    host_key = tmp_path / "example_host_key"
    client_key = tmp_path / "client_key"
    authorized = tmp_path / "authorized_keys"
    asyncssh.generate_private_key("ssh-ed25519").write_private_key(str(host_key))
    key = asyncssh.generate_private_key("ssh-ed25519")
    key.write_private_key(str(client_key))
    client_key.chmod(0o600)
    public = key.export_public_key()
    authorized.write_bytes(public if isinstance(public, bytes) else public.encode())
    monkeypatch.chdir(tmp_path)
    real_listen = asyncssh.listen
    acceptors = []

    async def listen(host, port, **kwargs):
        kwargs["server_host_keys"] = [str(host_key)]
        acceptor = await real_listen("127.0.0.1", 0, **kwargs)
        acceptors.append(acceptor)
        return acceptor

    monkeypatch.setattr(asyncssh, "listen", listen)
    return module, acceptors, client_key


async def test_example_ssh_bridge_forwards_raw_mode_keys_and_resizes(
    fake_jupyter,
    example_bridge,
):
    asyncssh = pytest.importorskip("asyncssh")
    module, acceptors, client_key = example_bridge
    chunks = []
    fake_jupyter.reset({"pty_shell": True})
    main_task = asyncio.ensure_future(module.main())
    try:
        assert await eventually(lambda: acceptors)
        port = acceptors[0].get_port()
        async with ssh_connect(
            asyncssh, port, username="demo", client_key=str(client_key)
        ) as connection:
            process = await connection.create_process(term_type="xterm", term_size=(80, 24))

            async def collect():
                while True:
                    data = await process.stdout.read(4096)
                    if not data:
                        return
                    chunks.append(data)

            reader = asyncio.ensure_future(collect())
            process.stdin.write("echo h$((1+1))i\r")
            assert await eventually(lambda: "h2i" in "".join(chunks)), "".join(chunks)
            process.change_terminal_size(100, 30)
            assert await eventually(
                lambda: any(
                    event.kind == "wss_received" and event.message == ["set_size", 30, 100]
                    for event in fake_jupyter.transcript.events
                )
            )
            process.stdin.write("echo a$((2+2))b\r")
            assert await eventually(lambda: "a4b" in "".join(chunks)), "".join(chunks)
            reader.cancel()
            process.close()
    finally:
        main_task.cancel()
        for acceptor in acceptors:
            acceptor.close()
        await asyncio.gather(main_task, return_exceptions=True)


async def test_example_ssh_bridge_survives_a_client_resize(fake_jupyter, example_bridge):
    asyncssh = pytest.importorskip("asyncssh")
    module, acceptors, client_key = example_bridge
    fake_jupyter.reset({"pty_shell": True})
    main_task = asyncio.ensure_future(module.main())
    try:
        assert await eventually(lambda: acceptors)
        async with ssh_connect(
            asyncssh,
            acceptors[0].get_port(),
            username="demo",
            client_key=str(client_key),
        ) as connection:
            process = await connection.create_process(term_type="xterm", term_size=(80, 24))
            await asyncio.sleep(0.3)
            process.change_terminal_size(100, 30)
            assert await eventually(
                lambda: any(
                    event.kind == "wss_received" and event.message == ["set_size", 30, 100]
                    for event in fake_jupyter.transcript.events
                )
            )
            await asyncio.sleep(0.3)
            assert deleted_terminals(fake_jupyter) == []
            assert process.exit_status is None
            process.close()
    finally:
        main_task.cancel()
        for acceptor in acceptors:
            acceptor.close()
        await asyncio.gather(main_task, return_exceptions=True)


async def test_one_listener_serves_exec_and_scp(fake_jupyter, tmp_path, monkeypatch):
    """Terminal and files on one acceptor: exec status and SCP bytes both hold."""
    asyncssh = pytest.importorskip("asyncssh")
    fake_jupyter.reset({"pty_shell": True})
    for name in ("JUPYTER_SOCKS_HOST", "JUPYTER_SOCKS_PORT", "JUPYTER_SESSION_TIMEOUT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("JUPYTER_TOKEN", TOKEN)
    host_key = tmp_path / "host_key"
    asyncssh.generate_private_key("ssh-ed25519").write_private_key(str(host_key))
    client_key, authorized = client_authorized(asyncssh, tmp_path)
    args = cli.build_parser().parse_args(
        [
            "ssh-server",
            "--base-url",
            fake_jupyter.base_url,
            "--insecure-tls",
            "--timeout",
            "2",
            "--no-reconnect",
            "--host-key",
            str(host_key),
            "--authorized-keys",
            str(authorized),
            "--enable-scp",
            "--listen-host",
            "127.0.0.1",
            "--listen-port",
            "0",
        ]
    )
    acceptor = await cli._start_ssh_server(args)
    token = _CLIENT_KEY.set(str(client_key))
    try:
        port = acceptor.get_port()
        async with ssh_connect(asyncssh, port) as connection:
            result = await run_with_timeout(connection.run("printf 'a\\nb\\n'; exit 3"), "exec")
        assert result.stdout == "a\nb\n"
        assert result.exit_status == 3
        original = b"both-services"
        source = tmp_path / "up.bin"
        destination = tmp_path / "down.bin"
        source.write_bytes(original)
        async with ssh_connect(asyncssh, port, username="scp") as connection:
            await asyncssh.scp(str(source), (connection, "both.bin"))
            await asyncssh.scp((connection, "both.bin"), str(destination))
        assert destination.read_bytes() == original
        assert fake_jupyter.file_bytes("both.bin") == original
    finally:
        _CLIENT_KEY.reset(token)
        acceptor.close()
        await acceptor.wait_closed()
