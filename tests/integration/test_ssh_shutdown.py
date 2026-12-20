"""The SSH listener stopped by SIGTERM (systemd's stop) or SIGINT.

Each test runs the bridge as a real subprocess against the fake Jupyter
and signals it. The contract: the bridge stops accepting connections,
ends running execs with status 255 and deletes their terminals, waits
for deletes already in flight, all within one bound of about
`--timeout`, then exits 0 without a traceback. Interactive terminals
(named, or opened by user `new`) are reattachable and stay. A second
signal during the stop changes nothing.
"""

import asyncio
import contextlib
import signal
import sys

import pytest

from tests.support.bridge import (
    BOUND,
    COMMANDS,
    MARGIN,
    WAIT,
    accepts_connections,
    assert_clean_exit,
    bridge_process,
    events,
    eventually,
    ssh_connect,
)

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not sys.platform.startswith("linux"), reason="needs a Linux PTY"),
]

SIGNALS = [signal.SIGTERM, signal.SIGINT]


def created_terminals(fake_jupyter):
    return [event.terminal for event in events(fake_jupyter, "terminal_created")]


def deleted_terminals(fake_jupyter):
    return [event.terminal for event in events(fake_jupyter, "terminal_deleted")]


def delete_requests(fake_jupyter):
    return [
        event.path
        for event in events(fake_jupyter, "http")
        if event.method == "DELETE" and "/api/terminals/" in event.path
    ]


def shell_output(fake_jupyter):
    return "".join(event.message[1] for event in events(fake_jupyter, "wss_sent"))


@contextlib.asynccontextmanager
async def pty_shells(fake_jupyter, scenario=None, terminals=()):
    """The `pty_shell` scenario (plus `scenario`) with `terminals` already
    on the server, ended with every shell and what it left killed."""
    fake_jupyter.reset({"pty_shell": True, **(scenario or {}), "terminals": list(terminals)})
    try:
        yield
    finally:
        await asyncio.to_thread(fake_jupyter.reset)
        await asyncio.to_thread(fake_jupyter.wait_idle)
        assert await eventually(lambda: fake_jupyter.pty_processes() == [], 2)


async def start_busy_exec(fake_jupyter, connection):
    """An exec that runs until stopped; returns its SSH process once the
    command is running. `jt_%s` keeps the marker out of the echoed line."""
    process = await connection.create_process("printf 'jt_%s\\n' busy; sleep 30")
    assert await eventually(lambda: "jt_busy" in shell_output(fake_jupyter))
    return process


async def client_exit_status(asyncssh, process):
    """The exit status the SSH client saw, or None if the connection
    closed without one."""
    with contextlib.suppress(asyncssh.Error, OSError, TimeoutError):
        await asyncio.wait_for(process.wait_closed(), BOUND + 1)
    return process.exit_status


@pytest.mark.parametrize("command", list(COMMANDS))
@pytest.mark.parametrize("signum", SIGNALS, ids=lambda s: s.name)
async def test_idle_listener_exits_0_on_signal_and_stops_listening(
    fake_jupyter,
    tmp_path,
    signum,
    command,
):
    async with bridge_process(tmp_path, fake_jupyter.base_url, command=command) as bridge:
        bridge.send(signum)
        assert_clean_exit(*await bridge.exit())
        assert not await accepts_connections(bridge.port)


@pytest.mark.parametrize("signum", SIGNALS, ids=lambda s: s.name)
async def test_signal_during_an_exec_ends_it_with_255_and_deletes_its_terminal(
    fake_jupyter,
    tmp_path,
    signum,
):
    asyncssh = pytest.importorskip("asyncssh")
    async with pty_shells(fake_jupyter):
        async with bridge_process(tmp_path, fake_jupyter.base_url) as bridge:
            async with ssh_connect(asyncssh, bridge) as connection:
                process = await start_busy_exec(fake_jupyter, connection)
                assert created_terminals(fake_jupyter) == ["terminal-1"]
                bridge.send(signum)
                status = await client_exit_status(asyncssh, process)
                result = await bridge.exit()
            assert status in (255, None)
            assert_clean_exit(*result)
            assert deleted_terminals(fake_jupyter) == ["terminal-1"]
            assert fake_jupyter.terminal_names == []


@pytest.mark.parametrize("signum", SIGNALS, ids=lambda s: s.name)
async def test_signal_waits_for_a_slow_delete_already_in_flight(fake_jupyter, tmp_path, signum):
    # The status goes out before the DELETE; a stop right then must still
    # let the DELETE finish (the fake drops it if the bridge leaves first).
    asyncssh = pytest.importorskip("asyncssh")
    async with pty_shells(fake_jupyter, {"delete_delay": 1.0}):
        async with bridge_process(tmp_path, fake_jupyter.base_url, timeout=3) as bridge:
            async with ssh_connect(asyncssh, bridge) as connection:
                result = await asyncio.wait_for(connection.run("echo ok"), WAIT)
                assert (result.stdout, result.exit_status) == ("ok\n", 0)
                assert await eventually(lambda: delete_requests(fake_jupyter))
                bridge.send(signum)
                status, elapsed, stderr = await bridge.exit(3 + MARGIN)
            assert status == 0, stderr
            assert elapsed <= 3 + MARGIN
            assert "Traceback" not in stderr, stderr
            assert deleted_terminals(fake_jupyter) == ["terminal-1"]
            assert fake_jupyter.terminal_names == []


@pytest.mark.parametrize("phase", ["exec_running", "delete_in_flight"])
async def test_sigterm_with_a_hanging_delete_exits_within_the_bound(
    fake_jupyter,
    tmp_path,
    phase,
):
    asyncssh = pytest.importorskip("asyncssh")
    async with pty_shells(fake_jupyter, {"hang_delete": True}):
        async with bridge_process(tmp_path, fake_jupyter.base_url) as bridge:
            async with ssh_connect(asyncssh, bridge) as connection:
                if phase == "exec_running":
                    process = await start_busy_exec(fake_jupyter, connection)
                else:
                    result = await asyncio.wait_for(connection.run("echo ok"), WAIT)
                    assert result.exit_status == 0
                    assert await eventually(lambda: delete_requests(fake_jupyter))
                bridge.send(signal.SIGTERM)
                if phase == "exec_running":
                    assert await client_exit_status(asyncssh, process) in (255, None)
                result = await bridge.exit()
            assert_clean_exit(*result)
            assert delete_requests(fake_jupyter) == ["/user/test/api/terminals/terminal-1"]


async def test_a_second_signal_during_the_stop_changes_nothing(fake_jupyter, tmp_path):
    asyncssh = pytest.importorskip("asyncssh")
    async with pty_shells(fake_jupyter, {"hang_delete": True}):
        async with bridge_process(tmp_path, fake_jupyter.base_url) as bridge:
            async with ssh_connect(asyncssh, bridge) as connection:
                process = await start_busy_exec(fake_jupyter, connection)
                bridge.send(signal.SIGTERM)
                await asyncio.sleep(0.3)
                assert bridge.process.returncode is None
                bridge.send(signal.SIGINT)
                assert await client_exit_status(asyncssh, process) in (255, None)
                result = await bridge.exit()
            assert_clean_exit(*result)
            assert delete_requests(fake_jupyter) == ["/user/test/api/terminals/terminal-1"]


async def test_sigterm_stops_accepting_connections_while_it_waits_for_a_delete(
    fake_jupyter,
    tmp_path,
):
    asyncssh = pytest.importorskip("asyncssh")
    async with pty_shells(fake_jupyter, {"hang_delete": True}):
        async with bridge_process(tmp_path, fake_jupyter.base_url, timeout=3) as bridge:
            async with ssh_connect(asyncssh, bridge) as connection:
                result = await asyncio.wait_for(connection.run("echo ok"), WAIT)
                assert result.exit_status == 0
                assert await eventually(lambda: delete_requests(fake_jupyter))
                bridge.send(signal.SIGTERM)
                await asyncio.sleep(0.5)
                # Still waiting for the hanging DELETE, but no longer listening.
                assert bridge.process.returncode is None
                assert not await accepts_connections(bridge.port)
                status, elapsed, stderr = await bridge.exit(3 + MARGIN)
            assert status == 0, stderr
            assert elapsed <= 3 + MARGIN


@pytest.mark.parametrize("signum", SIGNALS, ids=lambda s: s.name)
async def test_signal_keeps_interactive_terminals_and_deletes_only_the_exec_one(
    fake_jupyter,
    tmp_path,
    signum,
):
    asyncssh = pytest.importorskip("asyncssh")
    async with pty_shells(fake_jupyter, terminals=["work"]):
        async with bridge_process(tmp_path, fake_jupyter.base_url) as bridge:
            async with contextlib.AsyncExitStack() as stack:
                named = await stack.enter_async_context(
                    ssh_connect(asyncssh, bridge, username="work")
                )
                named_process = await named.create_process(term_type="xterm")
                named_process.stdin.write("printf 'jt_%s\\n' named\r")
                assert await eventually(lambda: "jt_named" in shell_output(fake_jupyter))

                new = await stack.enter_async_context(ssh_connect(asyncssh, bridge, username="new"))
                new_process = await new.create_process(term_type="xterm")
                assert await eventually(lambda: len(created_terminals(fake_jupyter)) == 1)
                new_name = created_terminals(fake_jupyter)[0]
                new_process.stdin.write("printf 'jt_%s\\n' fresh\r")
                assert await eventually(lambda: "jt_fresh" in shell_output(fake_jupyter))

                exec_connection = await stack.enter_async_context(ssh_connect(asyncssh, bridge))
                await start_busy_exec(fake_jupyter, exec_connection)
                exec_name = created_terminals(fake_jupyter)[1]

                bridge.send(signum)
                result = await bridge.exit()
            assert_clean_exit(*result)
            assert deleted_terminals(fake_jupyter) == [exec_name]
            assert delete_requests(fake_jupyter) == [f"/user/test/api/terminals/{exec_name}"]
            assert sorted(fake_jupyter.terminal_names) == sorted(["work", new_name])


async def test_exec_whose_websocket_open_fails_deletes_the_created_terminal(
    fake_jupyter,
    tmp_path,
):
    # POST /api/terminals succeeded, the websocket handshake then failed:
    # the bridge created that terminal, so it must delete it.
    asyncssh = pytest.importorskip("asyncssh")
    fake_jupyter.reset({"websocket_status": 500})
    async with bridge_process(tmp_path, fake_jupyter.base_url) as bridge:
        async with ssh_connect(asyncssh, bridge) as connection:
            result = await asyncio.wait_for(connection.run("echo ok"), WAIT)
        assert result.exit_status not in (0, None)
        assert created_terminals(fake_jupyter) == ["terminal-1"]
        assert await eventually(lambda: deleted_terminals(fake_jupyter) == ["terminal-1"])
        assert fake_jupyter.terminal_names == []


async def test_sigterm_during_the_websocket_open_of_an_exec_deletes_the_created_terminal(
    fake_jupyter,
    tmp_path,
):
    # The stop cancels the exec between its POST and its websocket.
    asyncssh = pytest.importorskip("asyncssh")
    fake_jupyter.reset({"hang_websocket": True})
    try:
        async with bridge_process(tmp_path, fake_jupyter.base_url, timeout=3) as bridge:
            async with ssh_connect(asyncssh, bridge) as connection:
                await connection.create_process("echo ok")
                assert await eventually(
                    lambda: any(
                        "/terminals/websocket/terminal-1" in event.path
                        for event in events(fake_jupyter, "http")
                    )
                )
                bridge.send(signal.SIGTERM)
                status, elapsed, stderr = await bridge.exit(3 + MARGIN)
            assert status == 0, stderr
            assert elapsed <= 3 + MARGIN
            assert "Traceback" not in stderr, stderr
            assert deleted_terminals(fake_jupyter) == ["terminal-1"]
    finally:
        await asyncio.to_thread(fake_jupyter.reset)
        await asyncio.to_thread(fake_jupyter.wait_idle)


async def test_an_exec_opened_during_the_stop_is_refused_and_creates_no_terminal(
    fake_jupyter,
    tmp_path,
):
    # The acceptor is closed, but a connection made before the stop can
    # still open channels. A new exec then must not start a terminal.
    asyncssh = pytest.importorskip("asyncssh")
    async with pty_shells(fake_jupyter, {"hang_delete": True}):
        async with bridge_process(tmp_path, fake_jupyter.base_url, timeout=3) as bridge:
            async with ssh_connect(asyncssh, bridge) as connection:
                await start_busy_exec(fake_jupyter, connection)
                bridge.send(signal.SIGTERM)
                await asyncio.sleep(0.3)
                assert bridge.process.returncode is None
                status = None
                with contextlib.suppress(asyncssh.Error, OSError, TimeoutError):
                    late = await asyncio.wait_for(connection.create_process("echo late"), 2)
                    await asyncio.wait_for(late.wait_closed(), 2)
                    status = late.exit_status
                assert status in (255, None)
                assert created_terminals(fake_jupyter) == ["terminal-1"]
                result = await bridge.exit(3 + MARGIN)
            assert_clean_exit(*result, bound=3 + MARGIN)
