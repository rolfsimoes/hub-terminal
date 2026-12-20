"""The stop contract of the SSH listener, piece by piece.

- `local_console.on_stop_signal(callback)`: while inside, SIGTERM and
  SIGINT call `callback`; on exit the previous handling is back.
- Each SSH service (`ssh_terminal.service`, `sftp_bridge.service`)
  returns an object with `options` (only asyncssh keyword arguments) and
  `async stop()`. `acceptor_options` is gone.
- `ssh_listen.listen` returns a listener with `get_port()`, `close()`,
  `wait_closed()` and `async shutdown()`. `shutdown` stops accepting
  first, then stops every service at the same time, bounded by
  `args.timeout`, and never raises because a stop hung.
- SFTP on stop: an upload still open is aborted (deleted, never given a
  final chunk); a close already running is awaited; the channel is
  closed; the exit status is not 0.
"""

import asyncio
import os
import signal
import sys
import time
import types

import pytest
from hubclient import contents

from hubterm import local_console, sftp_bridge, ssh_listen, ssh_terminal

pytestmark = pytest.mark.unit

TERMINAL_KEYS = {"process_factory", "line_editor"}
SCP_KEYS = {"sftp_factory", "allow_scp"}


# --- local_console.on_stop_signal ---


@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGINT], ids=lambda s: s.name)
async def test_on_stop_signal_calls_back_and_restores_the_handlers(signum):
    before = signal.getsignal(signum)
    called = asyncio.Event()
    async with local_console.on_stop_signal(called.set):
        os.kill(os.getpid(), signum)
        await asyncio.wait_for(called.wait(), 2)
    assert signal.getsignal(signum) == before


async def test_on_stop_signal_takes_a_second_signal_without_harm():
    calls = []
    async with local_console.on_stop_signal(lambda: calls.append(1)):
        os.kill(os.getpid(), signal.SIGTERM)
        os.kill(os.getpid(), signal.SIGINT)
        for _ in range(100):
            if len(calls) == 2:
                break
            await asyncio.sleep(0.01)
    assert calls == [1, 1]


# --- services ---


def _terminal_args(timeout=1.0):
    return types.SimpleNamespace(timeout=timeout, base_url="https://host.test")


async def test_acceptor_options_is_gone():
    assert not hasattr(ssh_terminal, "acceptor_options")
    assert not hasattr(sftp_bridge, "acceptor_options")


async def test_terminal_service_gives_only_asyncssh_options_and_a_stop():
    asyncssh = pytest.importorskip("asyncssh")

    async def connect(*args, **kwargs):
        raise AssertionError("no connection at setup")

    service = await ssh_terminal.service(
        asyncssh, args=_terminal_args(), token="t", connect=connect, reconnect=connect
    )
    assert set(service.options) == TERMINAL_KEYS
    assert service.options["line_editor"] is False
    assert callable(service.options["process_factory"])
    started = time.monotonic()
    await asyncio.wait_for(service.stop(), 1)
    assert time.monotonic() - started < 0.5


async def test_terminal_service_still_requires_connect_and_reconnect():
    asyncssh = pytest.importorskip("asyncssh")
    with pytest.raises(SystemExit):
        await ssh_terminal.service(
            asyncssh, args=_terminal_args(), token="t", connect=None, reconnect=None
        )


class FakeContentsApi:
    def __init__(self, put_gate=None):
        self.puts = []
        self.deleted = []
        self.put_gate = put_gate
        self.put_started = asyncio.Event()

    async def put_chunk(self, path, piece, chunk):
        self.put_started.set()
        if self.put_gate is not None:
            await self.put_gate.wait()
        self.puts.append((path, len(piece), chunk))

    async def delete(self, path):
        self.deleted.append(path)

    async def stat(self, path):
        return None


class FakeChannel:
    def __init__(self):
        self.exits = []
        self.closed = False

    def exit(self, status):
        self.exits.append(status)

    def close(self):
        self.closed = True


async def _scp_service(monkeypatch, api):
    asyncssh = pytest.importorskip("asyncssh")

    async def fake_connect(args, token):
        return api

    monkeypatch.setattr(contents, "connect", fake_connect)
    service = await sftp_bridge.service(asyncssh, args=_terminal_args(), token="t")
    return asyncssh, service


async def test_scp_service_gives_only_asyncssh_options_and_a_stop(monkeypatch):
    _asyncssh, service = await _scp_service(monkeypatch, FakeContentsApi())
    assert set(service.options) == SCP_KEYS
    assert service.options["allow_scp"] is True
    await asyncio.wait_for(service.stop(), 1)


async def test_scp_service_still_requires_a_base_url(monkeypatch):
    asyncssh = pytest.importorskip("asyncssh")
    with pytest.raises(SystemExit):
        await sftp_bridge.service(asyncssh, args=types.SimpleNamespace(timeout=1), token="t")


async def test_stop_aborts_an_open_upload_without_a_final_chunk(monkeypatch):
    api = FakeContentsApi()
    asyncssh, service = await _scp_service(monkeypatch, api)
    channel = FakeChannel()
    server = service.options["sftp_factory"](channel)
    upload = await server.open("up.bin", asyncssh.FXF_WRITE | asyncssh.FXF_CREAT, None)
    # More than one chunk: a chunk is PUT, so the partial file must be deleted.
    await server.write(upload, 0, b"p" * (contents.CHUNK_SIZE + 1))
    await asyncio.wait_for(service.stop(), 1)
    assert channel.closed
    # asyncssh's channel cleanup then closes every handle still open.
    try:
        await server.close(upload)
    except asyncssh.SFTPError:
        pass
    assert [chunk for _path, _size, chunk in api.puts if chunk in (None, -1)] == []
    assert api.deleted == ["up.bin"]


async def test_stop_awaits_a_close_already_running_and_it_completes(monkeypatch):
    gate = asyncio.Event()
    api = FakeContentsApi(put_gate=gate)
    asyncssh, service = await _scp_service(monkeypatch, api)
    channel = FakeChannel()
    server = service.options["sftp_factory"](channel)
    upload = await server.open("up.bin", asyncssh.FXF_WRITE | asyncssh.FXF_CREAT, None)
    await server.write(upload, 0, b"whole file")
    closing = asyncio.ensure_future(server.close(upload))
    await asyncio.wait_for(api.put_started.wait(), 1)
    stopping = asyncio.ensure_future(service.stop())
    await asyncio.sleep(0.1)
    assert not stopping.done()
    gate.set()
    await asyncio.wait_for(closing, 1)
    await asyncio.wait_for(stopping, 1)
    assert api.puts == [("up.bin", len(b"whole file"), None)]
    assert api.deleted == []
    assert channel.closed


async def test_exit_status_after_a_stop_is_not_zero(monkeypatch):
    _asyncssh, service = await _scp_service(monkeypatch, FakeContentsApi())
    channel = FakeChannel()
    server = service.options["sftp_factory"](channel)
    await asyncio.wait_for(service.stop(), 1)
    server.exit()
    assert channel.exits and channel.exits[-1] != 0


async def test_exit_status_without_a_stop_is_still_zero(monkeypatch):
    _asyncssh, service = await _scp_service(monkeypatch, FakeContentsApi())
    channel = FakeChannel()
    server = service.options["sftp_factory"](channel)
    server.exit()
    assert channel.exits == [0]


# --- ssh_listen.listen and its listener ---


class FakeAcceptor:
    def __init__(self, log):
        self.log = log

    def get_port(self):
        return 2222

    def close(self):
        self.log.append("acceptor.close")

    async def wait_closed(self):
        self.log.append("acceptor.wait_closed")


def _fake_asyncssh(log, captured):
    module = types.ModuleType("asyncssh")

    class SSHServer:
        pass

    async def listen(host, port, **kwargs):
        captured.update(kwargs)
        return FakeAcceptor(log)

    module.SSHServer = SSHServer
    module.listen = listen
    return module


def _fake_service(log, name, options, delay=0.0, hang=False):
    async def stop():
        log.append(f"{name}.stop")
        if hang:
            await asyncio.Event().wait()
        await asyncio.sleep(delay)
        log.append(f"{name}.stopped")

    async def service(asyncssh, **kwargs):
        return types.SimpleNamespace(options=dict(options), stop=stop)

    return service


async def _listener(monkeypatch, *, terminal_delay=0.0, scp_delay=0.0, hang=False, timeout=1.0):
    log, captured = [], {}
    monkeypatch.setitem(sys.modules, "asyncssh", _fake_asyncssh(log, captured))
    monkeypatch.setattr(
        ssh_terminal,
        "service",
        _fake_service(
            log,
            "terminal",
            {"process_factory": object(), "line_editor": False},
            terminal_delay,
            hang,
        ),
        raising=False,
    )
    monkeypatch.setattr(
        sftp_bridge,
        "service",
        _fake_service(log, "scp", {"sftp_factory": object(), "allow_scp": True}, scp_delay),
        raising=False,
    )
    args = types.SimpleNamespace(
        host_key="/tmp/key", listen_host="127.0.0.1", listen_port=0, timeout=timeout
    )
    listener = await ssh_listen.listen(
        args,
        authorized_keys="/tmp/authorized_keys",
        resolve_token=lambda: "t",
        terminal=True,
        scp=True,
        connect=object(),
        reconnect=object(),
    )
    return listener, log, captured


async def test_listen_passes_only_asyncssh_options(monkeypatch):
    _listener_obj, _log, captured = await _listener(monkeypatch)
    assert (
        set(captured)
        == {
            "server_factory",
            "server_host_keys",
            "authorized_client_keys",
        }
        | TERMINAL_KEYS
        | SCP_KEYS
    )


async def test_listener_delegates_port_close_and_wait_closed(monkeypatch):
    listener, log, _captured = await _listener(monkeypatch)
    assert listener.get_port() == 2222
    listener.close()
    await listener.wait_closed()
    assert log == ["acceptor.close", "acceptor.wait_closed"]


async def test_shutdown_stops_accepting_before_stopping_the_services(monkeypatch):
    listener, log, _captured = await _listener(monkeypatch)
    await asyncio.wait_for(listener.shutdown(), 2)
    assert log[0] == "acceptor.close"
    assert set(log[1:]) == {"terminal.stop", "terminal.stopped", "scp.stop", "scp.stopped"}


async def test_shutdown_stops_the_services_at_the_same_time(monkeypatch):
    listener, _log, _captured = await _listener(monkeypatch, terminal_delay=0.4, scp_delay=0.4)
    started = time.monotonic()
    await asyncio.wait_for(listener.shutdown(), 2)
    assert time.monotonic() - started < 0.7


async def test_shutdown_is_bounded_by_the_timeout_and_does_not_raise(monkeypatch):
    listener, log, _captured = await _listener(monkeypatch, hang=True, timeout=0.5)
    started = time.monotonic()
    await asyncio.wait_for(listener.shutdown(), 2)
    assert time.monotonic() - started < 1.0
    assert "scp.stopped" in log
