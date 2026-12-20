"""Jupyter Connection: reaches, authenticates against, and speaks the
terminal protocol to a Jupyter Server over its WebSocket, directly or
through SOCKS5.

This module has no public API of its own beyond `Connection` and knows
nothing about `attach()` or any other HubTerminal concept. It also
does not decide whether a terminal is created or reused, or list/close
terminals by name; that is `JupyterServer`'s responsibility. `Connection`
only ever acts on an already-resolved terminal name, handed to it.
"""

from urllib.parse import quote

from hubclient.auth import headers as auth_headers

from . import protocol
from .websocket import WebSocketHandshakeError, open_websocket


class ConnectionError_(Exception):
    """Raised when the connection cannot be opened."""

    def __init__(self, message, *, status=None):
        super().__init__(message)
        self.status = status


class AuthenticationRejected(ConnectionError_):
    """Raised when the server rejects the token, not on a network or server error."""


class ServerStopped(ConnectionError_):
    """Raised when the user's server on the hub is stopped."""


class ServerStarting(ConnectionError_):
    """Raised when the user's server on the hub is still starting."""


class TerminalNotFound(ConnectionError_):
    """Raised when the server has no terminal with the given name."""


class Connection:
    def __init__(self, websocket, *, terminal_name=None):
        self._websocket = websocket
        self._closed = False
        self._websocket_closed = False
        self._terminal_name = terminal_name

    @classmethod
    async def open(
        cls,
        base_url,
        token,
        xsrf,
        terminal_name,
        *,
        socks_host=None,
        socks_port=None,
        transport=None,
        session_timeout=600,
    ):
        """Open a WebSocket connection to the given, already-resolved
        `terminal_name`. Authentication material (`xsrf`) and the
        transport are supplied by the caller (`JupyterServer`), which owns
        authentication and terminal identity resolution."""
        base_url = base_url.rstrip("/")
        ws_url = base_url + f"/terminals/websocket/{quote(terminal_name, safe='')}"
        try:
            websocket = await open_websocket(
                socks_host,
                socks_port,
                ws_url,
                auth_headers(token, xsrf),
                transport,
                session_timeout,
            )
        except WebSocketHandshakeError as error:
            raise ConnectionError_(
                f"could not open terminal WebSocket: {error}",
                status=error.status,
            ) from error
        except Exception as error:
            raise ConnectionError_(f"could not open terminal WebSocket: {error}") from error
        return cls(websocket, terminal_name=terminal_name)

    @property
    def closed(self):
        return self._closed

    @property
    def name(self):
        return self._terminal_name

    async def send_input(self, text):
        if self._closed:
            raise RuntimeError("connection is closed")
        await self._websocket.send_text(protocol.encode_stdin(text).decode())

    async def resize(self, rows, cols):
        if self._closed:
            raise RuntimeError("connection is closed")
        await self._websocket.send_text(protocol.encode_set_size(rows, cols).decode())

    async def receive(self):
        """Return the next abstract event as (kind, data).

        Ping/pong keepalive frames are handled transparently and never
        surface here. A server or local close surfaces once as
        ("closed", None); after that this method keeps returning the same
        event without touching the underlying WebSocket again. On a remote
        end (Close frame, Terminado disconnect, transport error) the
        WebSocket is closed here, which answers the Close and frees the socket.
        """
        if self._closed:
            return "closed", None
        try:
            while True:
                opcode, payload = await self._websocket.recv()
                if opcode == 9:
                    await self._websocket.pong(payload)
                    continue
                if opcode == 8:
                    await self._end()
                    return "closed", None
                if opcode not in (1, 2):
                    continue
                kind, data = protocol.decode_message(payload)
                if kind == "disconnect":
                    # A Terminado-level disconnect is an intentional end
                    # of the remote terminal, not a transport failure.
                    await self._end()
                    return "closed", data
                return kind, data
        except (ConnectionError, OSError, TimeoutError, EOFError) as error:
            await self._end()
            return "disconnect", str(error)

    async def close(self):
        await self._end()

    async def _end(self):
        """Mark the connection closed and close the WebSocket exactly once."""
        self._closed = True
        if self._websocket_closed:
            return
        self._websocket_closed = True
        try:
            await self._websocket.close()
        except OSError:
            pass
