"""JupyterServer: the public abstraction for a reachable Jupyter Server as
a registry of terminals, not a session. Lists, opens (creates or
reattaches), and closes terminals by name. The sole entry point for
obtaining a `HubTerminal`.
"""

import asyncio
import json
import logging
import re
from dataclasses import dataclass
from urllib.parse import quote

from hubclient.auth import (
    REJECTED_STATUSES,
    TokenRejected,
    start_server,
    verify_token,
    xsrf_cookie,
)
from hubclient.auth import (
    ServerStarting as _AuthServerStarting,
)
from hubclient.auth import (
    ServerStopped as _AuthServerStopped,
)
from hubclient.auth import headers as auth_headers
from hubclient.http import HttpClient, HttpStatusError
from hubclient.transport import ConnectionTransport

from .connection import (
    AuthenticationRejected,
    Connection,
    ConnectionError_,
    ServerStarting,
    ServerStopped,
    TerminalNotFound,
)
from .terminal import HubTerminal

logger = logging.getLogger(__name__)

# Jupyter routes terminal names with (\w+); other characters give 404.
_TERMINAL_NAME = re.compile(r"[A-Za-z0-9_]+")


@dataclass(frozen=True)
class TerminalInfo:
    name: str
    last_activity: str | None = None


class JupyterServer:
    def __init__(
        self,
        base_url,
        token,
        xsrf,
        http,
        transport,
        *,
        socks_host=None,
        socks_port=None,
        session_timeout=600,
    ):
        self._base_url = base_url
        self._token = token
        self._xsrf = xsrf
        self._http = http
        self._transport = transport
        self._socks_host = socks_host
        self._socks_port = socks_port
        self._session_timeout = session_timeout
        # Bound, in seconds, of the DELETE that undoes a terminal this object
        # created when the WebSocket open then fails or is cancelled.
        self.cleanup_timeout = 5.0

    @classmethod
    async def connect(
        cls,
        base_url,
        token,
        *,
        socks_host=None,
        socks_port=None,
        ssl_context=None,
        timeout=15.0,
        session_timeout=600,
    ) -> "JupyterServer":
        base_url = base_url.rstrip("/")
        transport = ConnectionTransport(socks_host, socks_port, ssl_context, timeout)
        http = HttpClient(socks_host, socks_port, transport)
        try:
            await verify_token(http, base_url, token)
        except TokenRejected as error:
            raise AuthenticationRejected(f"token rejected: {error}") from error
        except _AuthServerStopped as error:
            raise ServerStopped(str(error)) from error
        except _AuthServerStarting as error:
            raise ServerStarting(str(error)) from error
        except Exception as error:
            raise ConnectionError_(f"could not validate token: {error}") from error
        try:
            xsrf = await xsrf_cookie(http, base_url, token)
        except HttpStatusError as error:
            message = f"authentication failed: {error}"
            if error.status in REJECTED_STATUSES:
                classified = await _classify_auth_failure(
                    http,
                    base_url,
                    token,
                    message,
                )
                raise classified from error
            raise ConnectionError_(message) from error
        except Exception as error:
            raise ConnectionError_(f"authentication failed: {error}") from error
        return cls(
            base_url,
            token,
            xsrf,
            http,
            transport,
            socks_host=socks_host,
            socks_port=socks_port,
            session_timeout=session_timeout,
        )

    @staticmethod
    async def start_user_server(
        base_url,
        token,
        *,
        socks_host=None,
        socks_port=None,
        ssl_context=None,
        timeout=15.0,
    ) -> str:
        """Ask the hub to start the user's server; return "starting" or "running"."""
        base_url = base_url.rstrip("/")
        transport = ConnectionTransport(socks_host, socks_port, ssl_context, timeout)
        http = HttpClient(socks_host, socks_port, transport)
        try:
            return await start_server(http, base_url, token)
        except TokenRejected as error:
            raise AuthenticationRejected(f"token rejected: {error}") from error
        except Exception as error:
            raise ConnectionError_(str(error)) from error

    def _request_headers(self):
        return {
            **auth_headers(self._token, self._xsrf),
            "X-XSRFToken": self._xsrf,
            "Content-Type": "application/json",
        }

    async def list_terminals(self) -> list[TerminalInfo]:
        try:
            response = await self._http.request(
                "GET",
                self._base_url + "/api/terminals",
                self._request_headers(),
            )
        except Exception as error:
            raise ConnectionError_(f"could not list terminals: {error}") from error
        if response.status != 200:
            raise await self._api_error(response, "GET /api/terminals")
        data = json.loads(response.body)
        if not isinstance(data, list):
            raise ConnectionError_("GET /api/terminals JSON response is not an array")
        return [TerminalInfo(entry["name"], entry.get("last_activity")) for entry in data]

    async def open_terminal(self, name: str | None = None) -> HubTerminal:
        """Open a connected `HubTerminal`.

        `name=None` creates a new terminal (read back via the returned
        terminal's `.name`). `name` given reattaches to that existing
        terminal, or fails if it does not exist; it never creates a
        terminal under a different name than requested. A terminal this
        call created is deleted again (bounded by `cleanup_timeout`) when
        its WebSocket open fails or is cancelled.
        """
        created = name is None
        if name is None:
            try:
                response = await self._http.request(
                    "POST",
                    self._base_url + "/api/terminals",
                    self._request_headers(),
                    b"{}",
                )
            except Exception as error:
                raise ConnectionError_(f"could not create remote terminal: {error}") from error
            if response.status != 200:
                raise await self._api_error(response, "POST /api/terminals")
            data = json.loads(response.body)
            if not isinstance(data, dict) or "name" not in data:
                raise ConnectionError_("POST /api/terminals JSON response is not an object")
            name = data["name"]

        try:
            connection = await Connection.open(
                self._base_url,
                self._token,
                self._xsrf,
                name,
                socks_host=self._socks_host,
                socks_port=self._socks_port,
                transport=self._transport,
                session_timeout=self._session_timeout,
            )
        except BaseException as error:
            if created:
                await self._delete_unopened(name)
            if isinstance(error, ConnectionError_) and error.status in REJECTED_STATUSES:
                classified = await _classify_auth_failure(
                    self._http,
                    self._base_url,
                    self._token,
                    str(error),
                )
                raise classified from error
            raise
        return HubTerminal(connection)

    async def _delete_unopened(self, name):
        # Nobody holds the terminal just created: do not leave it behind. A
        # cancellation during this DELETE is not caught: the caller ends cancelled.
        try:
            await asyncio.wait_for(self.close_terminal(name), self.cleanup_timeout)
        except TerminalNotFound:
            pass
        except Exception:
            logger.warning("deleting the unopened terminal %r failed", name)

    async def open_or_create_terminal(self, name: str) -> HubTerminal:
        """Reattach to terminal `name`, or create it under that name.

        Needs `jupyter_server` with `terminado` >= 0.10.0; classic
        `notebook` ignores the name, and this then fails. Callers must
        serialize calls for the same name: two concurrent creates replace
        the first terminal, and its process stays on the server unnamed.
        """
        if not _TERMINAL_NAME.fullmatch(name):
            raise ConnectionError_(
                f"terminal name {name!r} must contain only ASCII letters, digits and _"
            )
        # POST with an existing name replaces that terminal, so check first.
        existing = {info.name for info in await self.list_terminals()}
        if name not in existing:
            try:
                response = await self._http.request(
                    "POST",
                    self._base_url + "/api/terminals",
                    self._request_headers(),
                    json.dumps({"name": name}).encode(),
                )
            except Exception as error:
                raise ConnectionError_(f"could not create remote terminal: {error}") from error
            if response.status != 200:
                raise await self._api_error(response, "POST /api/terminals")
            data = json.loads(response.body)
            if not isinstance(data, dict) or "name" not in data:
                raise ConnectionError_("POST /api/terminals JSON response is not an object")
            if data["name"] != name:
                await self.close_terminal(data["name"])
                raise ConnectionError_(
                    f"server ignored the requested terminal name {name!r}; "
                    "it needs jupyter_server with terminado >= 0.10.0"
                )
        return await self.open_terminal(name)

    async def close_terminal(self, name: str) -> None:
        """End the named terminal at the server, independent of whether
        any `HubTerminal` session is currently attached to it."""
        try:
            response = await self._http.request(
                "DELETE",
                self._base_url + f"/api/terminals/{quote(name, safe='')}",
                self._request_headers(),
            )
        except Exception as error:
            raise ConnectionError_(f"could not close terminal {name!r}: {error}") from error
        if response.status not in (200, 204):
            error = await self._api_error(response, f"DELETE /api/terminals/{name}")
            if response.status == 404:
                raise TerminalNotFound(str(error))
            raise error

    async def _api_error(self, response, request):
        detail = response.body.decode(errors="replace")
        message = f"{request} returned HTTP {response.status}: {detail}"
        if response.status in REJECTED_STATUSES:
            return await _classify_auth_failure(
                self._http,
                self._base_url,
                self._token,
                message,
            )
        return ConnectionError_(message)


async def _classify_auth_failure(http, base_url, token, message):
    try:
        await verify_token(http, base_url, token)
    except TokenRejected as error:
        return AuthenticationRejected(f"{message}; token rejected: {error}")
    except Exception as error:
        return ConnectionError_(f"{message}; token validation was inconclusive: {error}")
    return ConnectionError_(message)
