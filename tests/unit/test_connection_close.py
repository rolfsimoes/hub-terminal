"""A connection ended by the remote side frees its WebSocket at once.

When `receive()` sees the end of the connection (a Close frame, a
Terminado `["disconnect", ...]`, or a transport error), it closes the
WebSocket exactly once: that answers the Close (RFC 6455 section 5.5.1) and
frees the socket even if the caller never calls `close()`. A later
`close()` does not close it again. A socket already broken does not turn
the result into an exception.
"""

import pytest

from hubterm.connection import Connection

pytestmark = pytest.mark.unit


class CountingWebSocket:
    def __init__(self, incoming=(), recv_error=None, close_error=None):
        self.incoming = list(incoming)
        self.recv_error = recv_error
        self.close_error = close_error
        self.close_calls = 0

    async def send_text(self, text):
        pass

    async def pong(self, payload):
        pass

    async def recv(self):
        if self.recv_error is not None:
            raise self.recv_error
        return self.incoming.pop(0)

    async def close(self):
        self.close_calls += 1
        if self.close_error is not None:
            raise self.close_error


ENDINGS = {
    "close_frame": ({"incoming": [(8, b"")]}, ("closed", None)),
    "terminado_disconnect": ({"incoming": [(1, b'["disconnect", 1]')]}, ("closed", 1)),
    "transport_error": ({"recv_error": ConnectionError("reset")}, None),
}


@pytest.mark.parametrize("ending", list(ENDINGS))
async def test_a_remote_end_closes_the_websocket_once(ending):
    kwargs, expected = ENDINGS[ending]
    websocket = CountingWebSocket(**kwargs)
    connection = Connection(websocket)
    result = await connection.receive()
    if expected is not None:
        assert result == expected
    else:
        assert result[0] == "disconnect"
    assert connection.closed is True
    assert websocket.close_calls == 1


@pytest.mark.parametrize("ending", list(ENDINGS))
async def test_close_after_a_remote_end_does_not_close_again(ending):
    kwargs, _expected = ENDINGS[ending]
    websocket = CountingWebSocket(**kwargs)
    connection = Connection(websocket)
    await connection.receive()
    await connection.close()
    await connection.close()
    assert websocket.close_calls == 1


async def test_a_receive_after_the_end_does_not_close_again():
    websocket = CountingWebSocket([(8, b"")])
    connection = Connection(websocket)
    await connection.receive()
    assert await connection.receive() == ("closed", None)
    assert websocket.close_calls == 1


@pytest.mark.parametrize("error", [OSError("broken pipe"), ConnectionError("reset")])
async def test_a_broken_socket_on_the_answering_close_is_not_raised(error):
    websocket = CountingWebSocket([(8, b"")], close_error=error)
    connection = Connection(websocket)
    assert await connection.receive() == ("closed", None)
    assert websocket.close_calls == 1


async def test_a_local_close_still_closes_once():
    websocket = CountingWebSocket()
    connection = Connection(websocket)
    await connection.close()
    await connection.close()
    assert websocket.close_calls == 1
