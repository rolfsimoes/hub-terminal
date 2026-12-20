import asyncio
import base64
import hashlib
import struct

import pytest
from hubclient import http

from hubterm import websocket

from .helpers import FakeReader, FakeWriter

pytestmark = pytest.mark.unit

KEY_BYTES = b"0123456789abcdef"
KEY = base64.b64encode(KEY_BYTES).decode()
GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


def accept_for(key=KEY):
    return base64.b64encode(hashlib.sha1((key + GUID).encode()).digest()).decode()


def handshake_response(status=101, accept=None, extra=b"", body=b""):
    reason = b"Switching Protocols" if status == 101 else b"Forbidden"
    headers = b"Upgrade: websocket\r\nConnection: Upgrade\r\n"
    if accept is not False:
        value = accept_for() if accept is None else accept
        headers += f"Sec-WebSocket-Accept: {value}\r\n".encode()
    headers += extra
    headers += f"Content-Length: {len(body)}\r\n".encode()
    return b"HTTP/1.1 " + str(status).encode() + b" " + reason + b"\r\n" + headers + b"\r\n" + body


async def open_handshake(
    monkeypatch, url="https://host.test/terminal", headers=None, response=None, session_timeout=600
):
    reader = FakeReader([response or handshake_response()])
    writer = FakeWriter()
    monkeypatch.setattr(websocket.os, "urandom", lambda size: KEY_BYTES)

    class Transport:
        async def open_tls(self, target):
            return reader, writer

    result = await websocket.open_websocket(
        None, None, url, headers or {}, Transport(), session_timeout
    )
    return result, writer, writer.sent[0]


async def test_websocket_handshake_preserves_path(monkeypatch):
    _, _, request = await open_handshake(monkeypatch, "https://host.test/base/terminal")
    assert request.startswith(b"GET /base/terminal HTTP/1.1\r\n")


async def test_websocket_handshake_preserves_query(monkeypatch):
    _, _, request = await open_handshake(monkeypatch, "https://host.test/terminal?token=public")
    assert request.startswith(b"GET /terminal?token=public HTTP/1.1\r\n")


async def test_websocket_handshake_writes_host_header(monkeypatch):
    _, _, request = await open_handshake(monkeypatch, "https://host.test:8443/terminal")
    assert b"\r\nHost: host.test:8443\r\n" in request


async def test_websocket_handshake_derives_origin(monkeypatch):
    _, _, request = await open_handshake(monkeypatch, "https://host.test:8443/terminal?q=1")
    assert b"\r\nOrigin: https://host.test:8443\r\n" in request


async def test_websocket_handshake_writes_authorization_header(monkeypatch):
    _, _, request = await open_handshake(monkeypatch, headers={"Authorization": "token test-token"})
    assert b"\r\nAuthorization: token test-token\r\n" in request


async def test_websocket_handshake_writes_cookie_header(monkeypatch):
    _, _, request = await open_handshake(monkeypatch, headers={"Cookie": "_xsrf=test-xsrf"})
    assert b"\r\nCookie: _xsrf=test-xsrf\r\n" in request


async def test_websocket_handshake_requests_protocol_upgrade(monkeypatch):
    _, _, request = await open_handshake(monkeypatch)
    assert b"\r\nUpgrade: websocket\r\n" in request
    assert b"\r\nConnection: Upgrade\r\n" in request


async def test_websocket_handshake_uses_random_16_byte_key(monkeypatch):
    _, _, request = await open_handshake(monkeypatch)
    assert f"\r\nSec-WebSocket-Key: {KEY}\r\n".encode() in request


async def test_websocket_handshake_requests_version_13(monkeypatch):
    _, _, request = await open_handshake(monkeypatch)
    assert b"\r\nSec-WebSocket-Version: 13\r\n" in request


async def test_websocket_handshake_sets_the_session_read_timeout(monkeypatch):
    result, _, _ = await open_handshake(monkeypatch)
    assert result.session_timeout == 600


async def test_websocket_handshake_uses_the_requested_session_read_timeout(monkeypatch):
    result, _, _ = await open_handshake(monkeypatch, session_timeout=720)
    assert result.session_timeout == 720


async def test_websocket_handshake_rejects_non_101_status(monkeypatch):
    with pytest.raises(websocket.WebSocketHandshakeError, match="HTTP 403: denied") as caught:
        await open_handshake(monkeypatch, response=handshake_response(403, body=b"denied"))
    assert caught.value.status == 403


async def test_websocket_handshake_validates_accept_digest(monkeypatch):
    with pytest.raises(RuntimeError, match="Sec-WebSocket-Accept"):
        await open_handshake(monkeypatch, response=handshake_response(accept="wrong"))


async def test_websocket_handshake_closes_writer_when_response_parse_fails(monkeypatch):
    reader = FakeReader([b"invalid\r\n\r\n"])
    writer = FakeWriter()
    monkeypatch.setattr(websocket.os, "urandom", lambda size: KEY_BYTES)

    class Transport:
        async def open_tls(self, target):
            return reader, writer

    with pytest.raises(RuntimeError):
        await websocket.open_websocket(None, None, "https://host.test/terminal", {}, Transport())
    assert writer.closed is True


def server_frame(opcode, payload=b"", *, fin=True, masked=False, rsv=0):
    first = (0x80 if fin else 0) | rsv | opcode
    length = len(payload)
    mask_bit = 0x80 if masked else 0
    if length < 126:
        head = bytes([first, mask_bit | length])
    elif length < 65536:
        head = bytes([first, mask_bit | 126]) + struct.pack("!H", length)
    else:
        head = bytes([first, mask_bit | 127]) + struct.pack("!Q", length)
    if not masked:
        return head + payload
    mask = b"\x01\x02\x03\x04"
    encoded = bytes(byte ^ mask[index % 4] for index, byte in enumerate(payload))
    return head + mask + encoded


async def test_websocket_send_text_uses_text_opcode(monkeypatch):
    monkeypatch.setattr(websocket.secrets, "token_bytes", lambda size: b"\0" * size)
    writer = FakeWriter()
    await websocket.AsyncWebSocket(FakeReader(), writer).send_text("hello")
    assert writer.sent[0][0] & 0x0F == 1


async def test_websocket_pong_uses_pong_opcode(monkeypatch):
    monkeypatch.setattr(websocket.secrets, "token_bytes", lambda size: b"\0" * size)
    writer = FakeWriter()
    await websocket.AsyncWebSocket(FakeReader(), writer).pong(b"hello")
    assert writer.sent[0][0] & 0x0F == 10


async def test_websocket_sent_frame_sets_fin_and_mask_bits(monkeypatch):
    monkeypatch.setattr(websocket.secrets, "token_bytes", lambda size: b"\0" * size)
    writer = FakeWriter()
    await websocket.AsyncWebSocket(FakeReader(), writer).send_text("hello")
    assert writer.sent[0][0] & 0x80
    assert writer.sent[0][1] & 0x80


async def test_websocket_sent_frame_masks_payload_with_generated_key(monkeypatch):
    monkeypatch.setattr(websocket.secrets, "token_bytes", lambda size: b"\x01\x02\x03\x04")
    writer = FakeWriter()
    await websocket.AsyncWebSocket(FakeReader(), writer).send_text("hello")
    frame = writer.sent[0]
    assert frame[2:6] == b"\x01\x02\x03\x04"
    assert frame[6:] == bytes(
        byte ^ b"\x01\x02\x03\x04"[index % 4] for index, byte in enumerate(b"hello")
    )


async def test_websocket_sends_125_byte_payload_with_short_length(monkeypatch):
    monkeypatch.setattr(websocket.secrets, "token_bytes", lambda size: b"\0" * size)
    writer = FakeWriter()
    await websocket.AsyncWebSocket(FakeReader(), writer)._send(2, b"x" * 125)
    assert writer.sent[0][1] & 0x7F == 125


async def test_websocket_sends_126_byte_payload_with_16_bit_length(monkeypatch):
    monkeypatch.setattr(websocket.secrets, "token_bytes", lambda size: b"\0" * size)
    writer = FakeWriter()
    await websocket.AsyncWebSocket(FakeReader(), writer)._send(2, b"x" * 126)
    assert writer.sent[0][1] & 0x7F == 126
    assert struct.unpack("!H", writer.sent[0][2:4]) == (126,)


async def test_websocket_sends_65536_byte_payload_with_64_bit_length(monkeypatch):
    monkeypatch.setattr(websocket.secrets, "token_bytes", lambda size: b"\0" * size)
    writer = FakeWriter()
    await websocket.AsyncWebSocket(FakeReader(), writer)._send(2, b"x" * 65536)
    assert writer.sent[0][1] & 0x7F == 127
    assert struct.unpack("!Q", writer.sent[0][2:10]) == (65536,)


async def test_websocket_receives_text_opcode():
    ws = websocket.AsyncWebSocket(FakeReader([server_frame(1, b"text")]), FakeWriter())
    assert await ws.recv() == (1, b"text")


async def test_websocket_receives_close_control_frame():
    ws = websocket.AsyncWebSocket(FakeReader([server_frame(8, b"")]), FakeWriter())
    assert await ws.recv() == (8, b"")
    with pytest.raises(RuntimeError, match="invalid WebSocket control frame"):
        await websocket.AsyncWebSocket(
            FakeReader([server_frame(8, fin=False)]), FakeWriter()
        ).recv()
    with pytest.raises(RuntimeError, match="invalid WebSocket control frame"):
        await websocket.AsyncWebSocket(
            FakeReader([server_frame(9, b"x" * 126)]), FakeWriter()
        ).recv()


async def test_websocket_receives_ping_control_frame():
    ws = websocket.AsyncWebSocket(FakeReader([server_frame(9, b"ping")]), FakeWriter())
    assert await ws.recv() == (9, b"ping")


async def test_websocket_decodes_masked_payload():
    payload = b"masked"
    ws = websocket.AsyncWebSocket(FakeReader([server_frame(1, payload, masked=True)]), FakeWriter())
    assert (await ws.recv())[1] == payload


async def test_websocket_receives_64_bit_extended_payload():
    payload = b"x" * 65536
    ws = websocket.AsyncWebSocket(FakeReader([server_frame(2, payload)]), FakeWriter())
    assert (await ws.recv())[1] == payload


async def test_websocket_reports_eof_in_frame_header():
    with pytest.raises(ConnectionError, match="connection closed"):
        await websocket.AsyncWebSocket(FakeReader(), FakeWriter()).recv()


async def test_websocket_rejects_invalid_opcode():
    with pytest.raises(RuntimeError, match="invalid WebSocket opcode"):
        await websocket.AsyncWebSocket(FakeReader([server_frame(3)]), FakeWriter()).recv()


async def test_websocket_rejects_reserved_bits():
    with pytest.raises(RuntimeError, match="reserved bits set"):
        await websocket.AsyncWebSocket(
            FakeReader([server_frame(1, b"x", rsv=0x40)]), FakeWriter()
        ).recv()


async def test_websocket_reassembles_fragmented_text_message():
    frames = server_frame(1, b"hel", fin=False) + server_frame(0, b"lo")
    ws = websocket.AsyncWebSocket(FakeReader([frames]), FakeWriter())
    assert await ws.recv() == (1, b"hello")


async def test_websocket_rejects_continuation_without_initial_fragment():
    with pytest.raises(RuntimeError, match="unexpected WebSocket continuation frame"):
        await websocket.AsyncWebSocket(
            FakeReader([server_frame(0, b"orphan")]), FakeWriter()
        ).recv()
    frames = server_frame(1, b"partial", fin=False) + server_frame(2, b"new")
    with pytest.raises(RuntimeError, match="incomplete fragmented WebSocket message"):
        await websocket.AsyncWebSocket(FakeReader([frames]), FakeWriter()).recv()


async def test_websocket_preserves_fragment_across_interleaved_ping():
    frames = server_frame(1, b"hel", fin=False) + server_frame(9, b"ping") + server_frame(0, b"lo")
    ws = websocket.AsyncWebSocket(FakeReader([frames]), FakeWriter())
    assert await ws.recv() == (9, b"ping")
    assert await ws.recv() == (1, b"hello")


async def test_websocket_close_sends_close_frame_and_closes_writer(monkeypatch):
    monkeypatch.setattr(websocket.secrets, "token_bytes", lambda size: b"\0" * size)
    writer = FakeWriter()
    await websocket.AsyncWebSocket(FakeReader(), writer).close()
    assert writer.sent[0][0] & 0x0F == 8
    assert writer.closed is True


async def test_websocket_read_timeout_raises_timeout_error():
    reader = FakeReader()

    async def never_returns(size):
        await asyncio.sleep(10)

    reader.readexactly = never_returns
    ws = websocket.AsyncWebSocket(reader, FakeWriter(), session_timeout=0.01)
    with pytest.raises(TimeoutError):
        await ws.recv()


# --- the handshake head comes from http; the default transport from transport ---


async def test_websocket_handshake_serialises_its_head_through_http(monkeypatch):
    seen = []
    real = http.format_request_head

    def spy(method, url, headers):
        seen.append((method, url))
        return real(method, url, headers)

    monkeypatch.setattr(websocket, "format_request_head", spy)
    _, _, request = await open_handshake(monkeypatch, "https://host.test/terminal")
    assert seen == [("GET", "https://host.test/terminal")]
    assert request.startswith(b"GET /terminal HTTP/1.1\r\n")


async def test_open_websocket_gets_its_default_transport_from_transport(monkeypatch):
    reader = FakeReader([handshake_response()])
    writer = FakeWriter()
    calls = []

    class Transport:
        async def open_tls(self, target):
            return reader, writer

    def fake(given, socks_host, socks_port):
        calls.append((given, socks_host, socks_port))
        return Transport()

    monkeypatch.setattr(websocket.os, "urandom", lambda size: KEY_BYTES)
    monkeypatch.setattr(websocket, "ensure_transport", fake)
    await websocket.open_websocket("proxy.test", 1080, "https://host.test/terminal", {})
    assert calls == [(None, "proxy.test", 1080)]


def test_handshake_error_is_an_http_status_error_without_its_own_init():
    assert issubclass(websocket.WebSocketHandshakeError, http.HttpStatusError)
    assert "__init__" not in vars(websocket.WebSocketHandshakeError)
    error = websocket.WebSocketHandshakeError(426, "upgrade required")
    assert error.status == 426
    assert str(error) == "upgrade required"


def test_auth_reexports_the_http_status_error():
    from hubclient import auth

    assert auth.HttpStatusError is http.HttpStatusError
