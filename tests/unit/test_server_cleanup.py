"""`open_terminal` undoing a terminal it created when the WebSocket fails.

The cleanup DELETE is bounded by `cleanup_timeout`. A cancellation that
arrives during that DELETE still cancels the caller: it is never turned
into the WebSocket error.
"""

import asyncio
import logging

import pytest

from hubterm import connection as connection_module
from hubterm import server as server_module
from hubterm.connection import ConnectionError_
from tests.unit.test_server import make_server

pytestmark = pytest.mark.unit


async def _failing_open(monkeypatch, server, close_terminal):
    async def broken_websocket(*_args, **_kwargs):
        raise ConnectionError_("websocket refused")

    monkeypatch.setattr(server_module.Connection, "open", staticmethod(broken_websocket))
    monkeypatch.setattr(server, "close_terminal", close_terminal)


async def test_a_created_terminal_is_deleted_when_the_websocket_fails(monkeypatch):
    server, _http, _calls = await make_server(monkeypatch)
    deleted = []

    async def close_terminal(name):
        deleted.append(name)

    await _failing_open(monkeypatch, server, close_terminal)
    with pytest.raises(ConnectionError_, match="websocket refused"):
        await server.open_terminal()
    assert deleted == ["terminal-1"]


async def test_a_named_terminal_is_never_deleted_when_the_websocket_fails(monkeypatch):
    server, _http, _calls = await make_server(monkeypatch)
    deleted = []

    async def close_terminal(name):
        deleted.append(name)

    await _failing_open(monkeypatch, server, close_terminal)
    with pytest.raises(ConnectionError_):
        await server.open_terminal("work")
    assert deleted == []


async def test_the_cleanup_delete_is_bounded_by_cleanup_timeout(monkeypatch):
    server, _http, _calls = await make_server(monkeypatch)

    async def close_terminal(name):
        await asyncio.Event().wait()

    await _failing_open(monkeypatch, server, close_terminal)
    server.cleanup_timeout = 0.2
    with pytest.raises(ConnectionError_, match="websocket refused"):
        await asyncio.wait_for(server.open_terminal(), 2)


def _hubterm_records(caplog):
    return [record for record in caplog.records if record.name.startswith("hubterm")]


async def test_a_terminal_that_is_already_gone_is_not_logged_on_cleanup(monkeypatch, caplog):
    server, _http, _calls = await make_server(monkeypatch)

    async def close_terminal(name):
        raise connection_module.TerminalNotFound("DELETE returned HTTP 404: unknown")

    await _failing_open(monkeypatch, server, close_terminal)
    caplog.set_level(logging.DEBUG)
    with pytest.raises(ConnectionError_, match="websocket refused"):
        await server.open_terminal()
    assert _hubterm_records(caplog) == []


async def test_a_failed_cleanup_delete_still_logs_a_warning(monkeypatch, caplog):
    server, _http, _calls = await make_server(monkeypatch)

    async def close_terminal(name):
        raise ConnectionError_("DELETE returned HTTP 500: boom")

    await _failing_open(monkeypatch, server, close_terminal)
    caplog.set_level(logging.DEBUG)
    with pytest.raises(ConnectionError_, match="websocket refused"):
        await server.open_terminal()
    warnings = [r for r in _hubterm_records(caplog) if r.levelno == logging.WARNING]
    assert len(warnings) == 1


async def test_a_cancel_during_the_cleanup_delete_still_cancels(monkeypatch):
    server, _http, _calls = await make_server(monkeypatch)
    started = asyncio.Event()

    async def close_terminal(name):
        started.set()
        await asyncio.Event().wait()

    await _failing_open(monkeypatch, server, close_terminal)
    server.cleanup_timeout = 5
    task = asyncio.ensure_future(server.open_terminal())
    await asyncio.wait_for(started.wait(), 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 2)
