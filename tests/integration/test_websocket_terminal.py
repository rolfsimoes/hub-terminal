import json
import time

import pytest
from hubclient.auth import headers
from hubclient.http import HttpClient
from hubclient.transport import ConnectionTransport

from hubterm import protocol
from hubterm.connection import Connection
from hubterm.websocket import open_websocket
from tests.support.fake_jupyter import TOKEN, XSRF

pytestmark = pytest.mark.integration


async def create_terminal(service):
    http = HttpClient(
        transport=ConnectionTransport(ssl_context=service.client_ssl_context, timeout=2)
    )
    response = await http.request(
        "POST",
        service.base_url + "/api/terminals",
        {**headers(TOKEN, XSRF), "X-XSRFToken": XSRF, "Content-Type": "application/json"},
        b"{}",
    )
    return json.loads(response.body)["name"]


async def open_session(service, terminal, timeout=2):
    transport = ConnectionTransport(ssl_context=service.client_ssl_context, timeout=timeout)
    return await open_websocket(
        None,
        None,
        service.base_url + f"/terminals/websocket/{terminal}",
        headers(TOKEN, XSRF),
        transport,
        timeout,
    )


async def read_message(websocket):
    opcode, payload = await websocket.recv()
    if opcode == 9:
        await websocket.pong(payload)
        return "ping", None
    if opcode == 8:
        return "closed", None
    return protocol.decode_message(payload)


async def write_stdin(websocket, text):
    await websocket.send_text(protocol.encode_stdin(text).decode())


async def test_wss_handshake_opens_terminal_connection(fake_jupyter):
    websocket = await open_session(fake_jupyter, await create_terminal(fake_jupyter))
    await websocket.close()


async def test_wss_handshake_sends_origin(fake_jupyter):
    websocket = await open_session(fake_jupyter, await create_terminal(fake_jupyter))
    try:
        assert (
            fake_jupyter.transcript.http[-1].headers["Origin"]
            == f"https://{fake_jupyter.host}:{fake_jupyter.port}"
        )
    finally:
        await websocket.close()


async def test_wss_handshake_sends_token_and_xsrf(fake_jupyter):
    websocket = await open_session(fake_jupyter, await create_terminal(fake_jupyter))
    try:
        event = fake_jupyter.transcript.http[-1]
        assert event.headers["Authorization"] == f"token {TOKEN}"
        assert event.headers["Cookie"] == f"_xsrf={XSRF}"
    finally:
        await websocket.close()


async def test_wss_receives_stdout(fake_jupyter):
    websocket = await open_session(fake_jupyter, await create_terminal(fake_jupyter))
    try:
        await write_stdin(websocket, "echo hello\r")
        assert await read_message(websocket) == ("stdout", "echo hello\r")
    finally:
        await websocket.close()


async def test_wss_receives_stderr_after_stdout(fake_jupyter):
    websocket = await open_session(fake_jupyter, await create_terminal(fake_jupyter))
    try:
        await write_stdin(websocket, "echo hello\r")
        assert [await read_message(websocket), await read_message(websocket)] == [
            ("stdout", "echo hello\r"),
            ("stderr", ""),
        ]
    finally:
        await websocket.close()


async def test_wss_preserves_unicode_output(fake_jupyter):
    websocket = await open_session(fake_jupyter, await create_terminal(fake_jupyter))
    try:
        await write_stdin(websocket, "olá 😀\r")
        assert await read_message(websocket) == ("stdout", "olá 😀\r")
    finally:
        await websocket.close()


async def test_wss_preserves_split_output_order(fake_jupyter):
    fake_jupyter.reset({"split_stdout": True})
    websocket = await open_session(fake_jupyter, await create_terminal(fake_jupyter))
    try:
        await write_stdin(websocket, "abcd")
        assert [await read_message(websocket), await read_message(websocket)] == [
            ("stdout", "ab"),
            ("stdout", "cd"),
        ]
    finally:
        await websocket.close()


async def test_wss_responds_to_ping(fake_jupyter):
    fake_jupyter.reset({"send_ping": True})
    websocket = await open_session(fake_jupyter, await create_terminal(fake_jupyter))
    try:
        assert await read_message(websocket) == ("ping", None)
    finally:
        await websocket.close()
    fake_jupyter.wait_idle()
    assert any(
        event.kind == "wss_pong" and event.message == b"ping"
        for event in fake_jupyter.transcript.events
    )


async def test_wss_reports_server_close(fake_jupyter):
    fake_jupyter.reset({"server_close": True})
    websocket = await open_session(fake_jupyter, await create_terminal(fake_jupyter))
    try:
        assert await read_message(websocket) == ("closed", None)
    finally:
        await websocket.close()


async def test_wss_reports_abrupt_server_close(fake_jupyter):
    fake_jupyter.reset({"abrupt_close": True})
    websocket = await open_session(fake_jupyter, await create_terminal(fake_jupyter))
    try:
        with pytest.raises((ConnectionError, OSError)):
            await read_message(websocket)
    finally:
        await websocket.close()


async def test_wss_reports_disconnect_message(fake_jupyter):
    fake_jupyter.reset({"initial_messages": [["disconnect", None]]})
    websocket = await open_session(fake_jupyter, await create_terminal(fake_jupyter))
    try:
        assert await read_message(websocket) == ("disconnect", None)
    finally:
        await websocket.close()


async def test_wss_reports_invalid_json(fake_jupyter):
    fake_jupyter.reset({"initial_raw_text": ["not json"]})
    websocket = await open_session(fake_jupyter, await create_terminal(fake_jupyter))
    try:
        assert await read_message(websocket) == ("invalid", None)
    finally:
        await websocket.close()


async def test_wss_waits_for_delayed_output_within_timeout(fake_jupyter):
    fake_jupyter.reset({"delay": 0.02})
    websocket = await open_session(fake_jupyter, await create_terminal(fake_jupyter), timeout=0.5)
    try:
        start = time.monotonic()
        await write_stdin(websocket, "slow")
        assert await read_message(websocket) == ("stdout", "slow")
        assert time.monotonic() - start >= 0.02
    finally:
        await websocket.close()


async def test_wss_raises_timeout_for_delayed_output(fake_jupyter):
    fake_jupyter.reset({"delay": 0.1})
    websocket = await open_session(fake_jupyter, await create_terminal(fake_jupyter), timeout=0.01)
    try:
        await write_stdin(websocket, "slow")
        with pytest.raises(TimeoutError):
            await read_message(websocket)
    finally:
        await websocket.close()


async def test_terminal_connection_translates_write_into_stdin_and_back(fake_jupyter):
    """Exercises the Connection-level protocol translation (Design §2)."""
    connection = await Connection.open(
        fake_jupyter.base_url,
        TOKEN,
        XSRF,
        await create_terminal(fake_jupyter),
        transport=ConnectionTransport(ssl_context=fake_jupyter.client_ssl_context, timeout=2),
    )
    try:
        await connection.send_input("echo via connection\r")
        assert await connection.receive() == ("stdout", "echo via connection\r")
    finally:
        await connection.close()
