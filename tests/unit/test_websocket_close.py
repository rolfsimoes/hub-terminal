"""`AsyncWebSocket.close()` is bounded.

It sends the Close frame and closes the writer. When the peer stopped
reading (the Close write never drains, or another send holds the write
lock) or the TLS shutdown never finishes (`wait_closed` hangs), `close()`
still returns within a few seconds and aborts the transport, so a
connection ended by a transport error never blocks its caller.
"""

import asyncio
import time

import pytest

from hubterm import websocket

pytestmark = pytest.mark.unit

# Generous for a slow machine, far below asyncio's 30 s SSL shutdown timeout.
BOUND = 3.0


class FakeTransport:
    def __init__(self):
        self.aborted = False

    def abort(self):
        self.aborted = True


class HangingWriter:
    def __init__(self, *, hang_drain=False, hang_wait_closed=False):
        self.sent = []
        self.closed = False
        self.transport = FakeTransport()
        self.hang_drain = hang_drain
        self.hang_wait_closed = hang_wait_closed

    def write(self, data):
        self.sent.append(data)

    async def drain(self):
        if self.hang_drain:
            await asyncio.Event().wait()

    def close(self):
        self.closed = True

    async def wait_closed(self):
        if self.hang_wait_closed:
            await asyncio.Event().wait()


async def _timed_close(ws):
    started = time.monotonic()
    await asyncio.wait_for(ws.close(), BOUND + 2)
    return time.monotonic() - started


async def test_a_normal_close_sends_the_close_frame_and_does_not_abort():
    writer = HangingWriter()
    ws = websocket.AsyncWebSocket(None, writer)
    assert await _timed_close(ws) < 0.5
    assert writer.sent and writer.sent[0][0] == 0x88
    assert writer.closed is True
    assert writer.transport.aborted is False


@pytest.mark.parametrize(
    "hang", ["hang_drain", "hang_wait_closed"], ids=["close_frame_never_drains", "tls_shutdown"]
)
async def test_a_hanging_close_returns_within_the_bound_and_aborts(hang):
    writer = HangingWriter(**{hang: True})
    ws = websocket.AsyncWebSocket(None, writer)
    assert await _timed_close(ws) <= BOUND
    assert writer.closed is True
    assert writer.transport.aborted is True


async def test_a_close_behind_a_stuck_send_returns_within_the_bound_and_aborts():
    writer = HangingWriter(hang_drain=True)
    ws = websocket.AsyncWebSocket(None, writer)
    stuck = asyncio.ensure_future(ws.send_text("never drains"))
    await asyncio.sleep(0.05)
    try:
        assert await _timed_close(ws) <= BOUND
    finally:
        stuck.cancel()
        await asyncio.gather(stuck, return_exceptions=True)
    assert writer.closed is True
    assert writer.transport.aborted is True
