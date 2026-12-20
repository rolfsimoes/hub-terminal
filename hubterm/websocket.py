"""Async HTTP handshake and WebSocket frames used by the Jupyter terminal."""

import asyncio
import base64
import hashlib
import os
import secrets
import struct
from urllib.parse import urlsplit, urlunsplit

from hubclient.http import HttpStatusError, format_request_head, read_response
from hubclient.transport import ensure_transport, read_exactly

# Seconds close() waits for the Close frame and for the shutdown before aborting the transport.
_CLOSE_TIMEOUT = 2.0
WEBSOCKET_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


class WebSocketHandshakeError(HttpStatusError):
    """Rejected WebSocket upgrade with its HTTP status preserved."""


class AsyncWebSocket:
    def __init__(self, reader, writer, session_timeout=600):
        self.reader = reader
        self.writer = writer
        self.session_timeout = session_timeout
        self.write_lock = asyncio.Lock()
        self.fragment_opcode = None
        self.fragment_payload = bytearray()

    async def send_text(self, text):
        await self._send(1, text.encode())

    async def pong(self, payload):
        await self._send(10, payload)

    async def _send(self, opcode, payload):
        mask = secrets.token_bytes(4)
        if len(payload) < 126:
            header = bytes([0x80 | opcode, 0x80 | len(payload)])
        elif len(payload) < 65536:
            header = bytes([0x80 | opcode, 0x80 | 126]) + struct.pack("!H", len(payload))
        else:
            header = bytes([0x80 | opcode, 0x80 | 127]) + struct.pack("!Q", len(payload))
        masked = bytes(byte ^ mask[index % 4] for index, byte in enumerate(payload))
        async with self.write_lock:
            self.writer.write(header + mask + masked)
            await self.writer.drain()

    async def recv(self):
        return await asyncio.wait_for(self._recv(), timeout=self.session_timeout)

    async def _recv(self):
        while True:
            first, second = await read_exactly(self.reader, 2)
            if first & 0x70:
                raise RuntimeError("WebSocket frame has reserved bits set")
            fin = bool(first & 0x80)
            opcode = first & 0x0F
            if opcode not in (0, 1, 2, 8, 9, 10):
                raise RuntimeError("invalid WebSocket opcode")
            size = second & 0x7F
            masked = bool(second & 0x80)
            if size == 126:
                size = struct.unpack("!H", await read_exactly(self.reader, 2))[0]
            elif size == 127:
                size = struct.unpack("!Q", await read_exactly(self.reader, 8))[0]
            if opcode >= 8 and (not fin or size > 125):
                raise RuntimeError("invalid WebSocket control frame")
            mask = await read_exactly(self.reader, 4) if masked else None
            payload = await read_exactly(self.reader, size)
            if mask:
                payload = bytes(byte ^ mask[index % 4] for index, byte in enumerate(payload))
            if opcode >= 8:
                return opcode, payload
            if opcode == 0:
                if self.fragment_opcode is None:
                    raise RuntimeError("unexpected WebSocket continuation frame")
                self.fragment_payload.extend(payload)
                if fin:
                    opcode = self.fragment_opcode
                    payload = bytes(self.fragment_payload)
                    self.fragment_opcode = None
                    self.fragment_payload.clear()
                    return opcode, payload
                continue
            if self.fragment_opcode is not None:
                raise RuntimeError("incomplete fragmented WebSocket message")
            if fin:
                return opcode, payload
            self.fragment_opcode = opcode
            self.fragment_payload.extend(payload)

    async def close(self):
        """Send the Close frame and close the writer, never waiting more than _CLOSE_TIMEOUT.

        If the peer does not respond in time, the transport is aborted.
        """
        try:
            await asyncio.wait_for(self._send(8, b""), _CLOSE_TIMEOUT)
        except TimeoutError:
            self._abort()
        finally:
            self.writer.close()
            try:
                await asyncio.wait_for(self.writer.wait_closed(), _CLOSE_TIMEOUT)
            except TimeoutError:
                self._abort()
            except OSError:
                pass

    def _abort(self):
        transport = getattr(self.writer, "transport", None)
        if transport is not None:
            transport.abort()


async def open_websocket(proxy_host, proxy_port, url, headers, transport=None, session_timeout=600):
    parsed = urlsplit(url)
    transport = ensure_transport(transport, proxy_host, proxy_port)
    reader, writer = await transport.open_tls(url)
    key = base64.b64encode(os.urandom(16)).decode()
    origin = urlunsplit((parsed.scheme, parsed.netloc, "", "", ""))
    request_headers = {
        "Host": parsed.netloc,
        "Origin": origin,
        **headers,
        "Upgrade": "websocket",
        "Connection": "Upgrade",
        "Sec-WebSocket-Key": key,
        "Sec-WebSocket-Version": "13",
    }
    head = format_request_head("GET", url, request_headers)
    try:
        writer.write(head)
        await writer.drain()
        response = await read_response(reader)
        if response.status != 101 or response.headers.get("upgrade", "").lower() != "websocket":
            detail = response.body.decode(errors="replace")
            raise WebSocketHandshakeError(
                response.status,
                f"terminal WSS returned HTTP {response.status}: {detail}",
            )
        expected_accept = base64.b64encode(
            hashlib.sha1((key + WEBSOCKET_GUID).encode()).digest()
        ).decode()
        if response.headers.get("sec-websocket-accept") != expected_accept:
            raise RuntimeError("invalid Sec-WebSocket-Accept response")
        return AsyncWebSocket(reader, writer, session_timeout)
    except BaseException:
        writer.close()
        raise
