import json

import pytest

from hubterm import connection as connection_module
from hubterm.connection import Connection, ConnectionError_

pytestmark = pytest.mark.unit


class FakeWebSocket:
    def __init__(self, incoming=()):
        self.incoming = list(incoming)
        self.sent = []
        self.ponged = []
        self.closed = False

    async def send_text(self, text):
        self.sent.append(text)

    async def pong(self, payload):
        self.ponged.append(payload)

    async def recv(self):
        return self.incoming.pop(0)

    async def close(self):
        self.closed = True


def patch_open_websocket(monkeypatch, *, websocket=None, ws_calls=None):
    websocket = websocket or FakeWebSocket()
    ws_calls = ws_calls if ws_calls is not None else []

    async def fake_open_websocket(*args):
        ws_calls.append(args)
        return websocket

    monkeypatch.setattr(connection_module, "open_websocket", fake_open_websocket)
    return websocket, ws_calls


async def test_open_opens_websocket_for_the_given_terminal_name(monkeypatch):
    websocket, ws_calls = patch_open_websocket(monkeypatch)
    connection = await Connection.open(
        "https://host.test/user/alice",
        "test-token",
        "test-xsrf",
        "terminal-1",
    )
    assert connection._websocket is websocket
    assert connection.name == "terminal-1"
    assert ws_calls[0][2] == "https://host.test/user/alice/terminals/websocket/terminal-1"


async def test_open_forwards_socks_configuration(monkeypatch):
    _, ws_calls = patch_open_websocket(monkeypatch)
    await Connection.open(
        "https://host.test",
        "test-token",
        "test-xsrf",
        "terminal-1",
        socks_host="proxy.test",
        socks_port=1080,
    )
    assert ws_calls[0][:2] == ("proxy.test", 1080)


async def test_open_forwards_session_timeout(monkeypatch):
    _, ws_calls = patch_open_websocket(monkeypatch)
    await Connection.open(
        "https://host.test",
        "test-token",
        "test-xsrf",
        "terminal-1",
        session_timeout=720,
    )
    assert ws_calls[0][5] == 720


async def test_open_forwards_auth_headers(monkeypatch):
    _, ws_calls = patch_open_websocket(monkeypatch)
    await Connection.open("https://host.test", "test-token", "test-xsrf", "terminal-1")
    assert ws_calls[0][3] == {
        "Authorization": "token test-token",
        "Cookie": "_xsrf=test-xsrf",
    }


async def test_open_fails_when_websocket_open_fails(monkeypatch):
    async def broken_open_websocket(*_args):
        raise RuntimeError("handshake rejected")

    monkeypatch.setattr(connection_module, "open_websocket", broken_open_websocket)
    with pytest.raises(ConnectionError_, match="could not open terminal WebSocket"):
        await Connection.open("https://host.test", "test-token", "test-xsrf", "terminal-1")


async def test_open_preserves_websocket_handshake_status(monkeypatch):
    async def rejected_open_websocket(*_args):
        raise connection_module.WebSocketHandshakeError(403, "terminal WSS returned HTTP 403")

    monkeypatch.setattr(connection_module, "open_websocket", rejected_open_websocket)
    with pytest.raises(ConnectionError_) as caught:
        await Connection.open("https://host.test", "test-token", "test-xsrf", "terminal-1")
    assert caught.value.status == 403


async def test_send_input_encodes_stdin_message():
    websocket = FakeWebSocket()
    await Connection(websocket).send_input("echo test\r")
    assert json.loads(websocket.sent[0]) == ["stdin", "echo test\r"]


async def test_resize_encodes_set_size_message():
    websocket = FakeWebSocket()
    await Connection(websocket).resize(24, 80)
    assert json.loads(websocket.sent[0]) == ["set_size", 24, 80]


async def test_send_input_after_close_raises():
    connection = Connection(FakeWebSocket())
    await connection.close()
    with pytest.raises(RuntimeError, match="closed"):
        await connection.send_input("x")


async def test_receive_returns_decoded_stdout_event():
    websocket = FakeWebSocket([(1, b'["stdout", "hello"]')])
    assert await Connection(websocket).receive() == ("stdout", "hello")


async def test_receive_pongs_ping_and_continues_to_next_frame():
    websocket = FakeWebSocket([(9, b"ping-data"), (1, b'["stdout", "hi"]')])
    connection = Connection(websocket)
    assert await connection.receive() == ("stdout", "hi")
    assert websocket.ponged == [b"ping-data"]


async def test_receive_surfaces_close_frame_once_and_marks_closed():
    websocket = FakeWebSocket([(8, b"")])
    connection = Connection(websocket)
    assert await connection.receive() == ("closed", None)
    assert connection.closed is True
    assert websocket.closed is True  # the Close is answered and the socket freed


async def test_receive_after_closed_short_circuits_without_touching_websocket():
    websocket = FakeWebSocket([(8, b"")])
    connection = Connection(websocket)
    await connection.receive()
    websocket.incoming = None  # any further access would raise
    assert await connection.receive() == ("closed", None)


async def test_receive_surfaces_disconnect_on_transport_error():
    class BrokenWebSocket(FakeWebSocket):
        async def recv(self):
            raise ConnectionError("reset")

    connection = Connection(BrokenWebSocket())
    kind, data = await connection.receive()
    assert kind == "disconnect"
    assert connection.closed is True


async def test_receive_treats_protocol_level_disconnect_as_clean_close():
    # A legitimate Terminado ["disconnect", ...] means the terminal itself
    # ended, so surface it as a clean close rather than a reconnectable
    # transport failure.
    websocket = FakeWebSocket([(1, b'["disconnect", 1]')])
    connection = Connection(websocket)
    kind, data = await connection.receive()
    assert (kind, data) == ("closed", 1)
    assert connection.closed is True


async def test_close_is_idempotent():
    websocket = FakeWebSocket()
    connection = Connection(websocket)
    await connection.close()
    await connection.close()
    assert websocket.closed is True
