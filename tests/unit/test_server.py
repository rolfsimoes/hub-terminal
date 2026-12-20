import json
from types import SimpleNamespace

import pytest
from hubclient.auth import TokenValidationError

from hubterm import connection as connection_module
from hubterm import server as server_module
from hubterm.connection import AuthenticationRejected, ConnectionError_
from hubterm.server import JupyterServer, TerminalInfo
from hubterm.terminal import HubTerminal

pytestmark = pytest.mark.unit


class FakeHttpClient:
    def __init__(self, response=None):
        self.response = response
        self.calls = []

    async def request(self, *args):
        self.calls.append(args)
        return self.response


def test_authentication_rejected_is_exported_from_public_api():
    import hubterm

    assert hubterm.AuthenticationRejected is AuthenticationRejected


class FakeConnection:
    def __init__(self, name):
        self._name = name
        self.closed = False

    @property
    def name(self):
        return self._name


def patch(
    monkeypatch,
    *,
    xsrf="test-xsrf",
    http=None,
    connection_calls=None,
    verification_calls=None,
):
    http = http or FakeHttpClient(SimpleNamespace(status=200, body=b'{"name":"terminal-1"}'))
    connection_calls = connection_calls if connection_calls is not None else []
    verification_calls = verification_calls if verification_calls is not None else []

    async def fake_verify_token(http_client, base_url, token):
        verification_calls.append((http_client, base_url, token))

    async def fake_xsrf_cookie(http_client, base_url, token):
        return xsrf

    async def fake_connection_open(*args, **kwargs):
        connection_calls.append((args, kwargs))
        terminal_name = args[3] if len(args) > 3 else kwargs["terminal_name"]
        return FakeConnection(terminal_name)

    monkeypatch.setattr(server_module, "verify_token", fake_verify_token, raising=False)
    monkeypatch.setattr(server_module, "xsrf_cookie", fake_xsrf_cookie)
    monkeypatch.setattr(server_module, "HttpClient", lambda *_a, **_k: http)
    monkeypatch.setattr(server_module.Connection, "open", staticmethod(fake_connection_open))
    return http, connection_calls


async def make_server(monkeypatch, **kwargs):
    http, connection_calls = patch(monkeypatch, **kwargs)
    server = await JupyterServer.connect("https://host.test/user/alice", "test-token")
    return server, http, connection_calls


async def test_connect_authenticates_once(monkeypatch):
    server, http, _ = await make_server(monkeypatch)
    assert isinstance(server, JupyterServer)


async def test_connect_fails_when_authentication_fails(monkeypatch):
    patch(monkeypatch)

    async def broken_xsrf(*_args):
        raise RuntimeError("bad token")

    monkeypatch.setattr(server_module, "xsrf_cookie", broken_xsrf)
    with pytest.raises(ConnectionError_, match="authentication failed"):
        await JupyterServer.connect("https://host.test", "bad-token")


async def test_open_terminal_with_no_name_creates_one(monkeypatch):
    server, http, connection_calls = await make_server(monkeypatch)
    terminal = await server.open_terminal()
    assert isinstance(terminal, HubTerminal)
    assert terminal.name == "terminal-1"
    assert http.calls[0][0] == "POST"
    assert http.calls[0][1] == "https://host.test/user/alice/api/terminals"


async def test_open_terminal_with_name_reattaches_without_creating(monkeypatch):
    server, http, connection_calls = await make_server(monkeypatch)
    terminal = await server.open_terminal("existing")
    assert terminal.name == "existing"
    assert http.calls == []  # no POST /api/terminals


async def test_websocket_403_preserves_valid_token(monkeypatch):
    verification_calls = []
    server, _, _ = await make_server(monkeypatch, verification_calls=verification_calls)
    failure = ConnectionError_("terminal WSS returned HTTP 403")
    failure.status = 403

    async def rejected_websocket(*_args, **_kwargs):
        raise failure

    monkeypatch.setattr(server_module.Connection, "open", staticmethod(rejected_websocket))
    with pytest.raises(ConnectionError_) as caught:
        await server.open_terminal("existing")
    assert not isinstance(caught.value, AuthenticationRejected)
    assert len(verification_calls) == 2


async def test_websocket_403_discards_only_after_revalidation_rejects(monkeypatch):
    server, _, _ = await make_server(monkeypatch)
    failure = ConnectionError_("terminal WSS returned HTTP 403")
    failure.status = 403

    async def rejected_websocket(*_args, **_kwargs):
        raise failure

    async def rejected_token(*_args):
        raise server_module.TokenRejected("GET /api/me returned HTTP 403")

    monkeypatch.setattr(server_module.Connection, "open", staticmethod(rejected_websocket))
    monkeypatch.setattr(server_module, "verify_token", rejected_token)
    with pytest.raises(AuthenticationRejected):
        await server.open_terminal("existing")


async def test_websocket_failure_without_auth_status_does_not_revalidate(monkeypatch):
    verification_calls = []
    server, _, _ = await make_server(monkeypatch, verification_calls=verification_calls)

    async def broken_websocket(*_args, **_kwargs):
        raise ConnectionError_("TLS handshake failed")

    monkeypatch.setattr(server_module.Connection, "open", staticmethod(broken_websocket))
    with pytest.raises(ConnectionError_, match="TLS handshake failed"):
        await server.open_terminal("existing")
    assert len(verification_calls) == 1


async def test_open_terminal_fails_when_creation_returns_error_status(monkeypatch):
    server, http, _ = await make_server(
        monkeypatch,
        http=FakeHttpClient(SimpleNamespace(status=403, body=b"forbidden")),
    )
    with pytest.raises(ConnectionError_, match="HTTP 403") as caught:
        await server.open_terminal()
    assert not isinstance(caught.value, AuthenticationRejected)


async def test_list_terminals_returns_names_and_activity(monkeypatch):
    response = SimpleNamespace(
        status=200,
        body=json.dumps(
            [
                {"name": "1", "last_activity": "t1"},
                {"name": "2", "last_activity": "t2"},
            ]
        ).encode(),
    )
    server, http, _ = await make_server(monkeypatch, http=FakeHttpClient(response))
    result = await server.list_terminals()
    assert result == [TerminalInfo("1", "t1"), TerminalInfo("2", "t2")]
    assert http.calls[0][0] == "GET"
    assert http.calls[0][1] == "https://host.test/user/alice/api/terminals"


async def test_connect_reports_rejected_token(monkeypatch):
    patch(monkeypatch)

    async def rejecting_token(*_args):
        raise server_module.TokenRejected("GET /api/me returned HTTP 403")

    monkeypatch.setattr(server_module, "verify_token", rejecting_token, raising=False)
    with pytest.raises(AuthenticationRejected, match="HTTP 403"):
        await JupyterServer.connect("https://host.test", "bad-token")


async def test_connect_preserves_token_when_verification_is_inconclusive(monkeypatch):
    patch(monkeypatch)

    async def inconclusive(*_args):
        raise TokenValidationError("GET /api/me returned HTTP 503")

    monkeypatch.setattr(server_module, "verify_token", inconclusive, raising=False)
    with pytest.raises(ConnectionError_, match="could not validate token") as caught:
        await JupyterServer.connect("https://host.test", "token")
    assert not isinstance(caught.value, AuthenticationRejected)


async def test_connect_verifies_token_before_xsrf_bootstrap(monkeypatch):
    order = []
    patch(monkeypatch)

    async def verifying(*_args):
        order.append("verify")

    async def bootstrap(*_args):
        order.append("xsrf")
        return "xsrf"

    monkeypatch.setattr(server_module, "verify_token", verifying, raising=False)
    monkeypatch.setattr(server_module, "xsrf_cookie", bootstrap)
    await JupyterServer.connect("https://host.test", "token")
    assert order == ["verify", "xsrf"]


async def test_connect_revalidates_bootstrap_403_without_discarding_valid_token(monkeypatch):
    verification_calls = []
    patch(monkeypatch, verification_calls=verification_calls)

    async def rejected_bootstrap(*_args):
        raise server_module.HttpStatusError(403, "Jupyter Server returned HTTP 403")

    monkeypatch.setattr(server_module, "xsrf_cookie", rejected_bootstrap)
    with pytest.raises(ConnectionError_) as caught:
        await JupyterServer.connect("https://host.test", "token")
    assert not isinstance(caught.value, AuthenticationRejected)
    assert len(verification_calls) == 2


async def test_connect_discards_when_bootstrap_403_revalidation_rejects(monkeypatch):
    patch(monkeypatch)
    attempts = 0

    async def expires(*_args):
        nonlocal attempts
        attempts += 1
        if attempts == 2:
            raise server_module.TokenRejected("GET /api/me returned HTTP 403")

    async def rejected_bootstrap(*_args):
        raise server_module.HttpStatusError(403, "Jupyter Server returned HTTP 403")

    monkeypatch.setattr(server_module, "verify_token", expires, raising=False)
    monkeypatch.setattr(server_module, "xsrf_cookie", rejected_bootstrap)
    with pytest.raises(AuthenticationRejected):
        await JupyterServer.connect("https://host.test", "expired-token")


@pytest.mark.parametrize("status", [401, 403])
async def test_list_terminals_preserves_valid_token_on_operational_rejection(monkeypatch, status):
    verification_calls = []
    server, _, _ = await make_server(
        monkeypatch,
        http=FakeHttpClient(SimpleNamespace(status=status, body=b"no")),
        verification_calls=verification_calls,
    )
    with pytest.raises(ConnectionError_, match=f"HTTP {status}") as caught:
        await server.list_terminals()
    assert not isinstance(caught.value, AuthenticationRejected)
    assert len(verification_calls) == 2


async def test_list_terminals_discards_token_only_after_revalidation_rejects(monkeypatch):
    server, _, _ = await make_server(
        monkeypatch,
        http=FakeHttpClient(SimpleNamespace(status=403, body=b"no")),
    )

    async def rejecting_token(*_args):
        raise server_module.TokenRejected("GET /api/me returned HTTP 403")

    monkeypatch.setattr(server_module, "verify_token", rejecting_token, raising=False)
    with pytest.raises(AuthenticationRejected, match="HTTP 403"):
        await server.list_terminals()


async def test_list_terminals_preserves_token_when_revalidation_is_inconclusive(monkeypatch):
    server, _, _ = await make_server(
        monkeypatch,
        http=FakeHttpClient(SimpleNamespace(status=403, body=b"no")),
    )

    async def inconclusive(*_args):
        raise TokenValidationError("GET /api/me returned HTTP 503")

    monkeypatch.setattr(server_module, "verify_token", inconclusive, raising=False)
    with pytest.raises(ConnectionError_) as caught:
        await server.list_terminals()
    assert not isinstance(caught.value, AuthenticationRejected)


async def test_list_terminals_server_error_is_not_rejected_token(monkeypatch):
    verification_calls = []
    server, _, _ = await make_server(
        monkeypatch,
        http=FakeHttpClient(SimpleNamespace(status=502, body=b"gateway")),
        verification_calls=verification_calls,
    )
    with pytest.raises(ConnectionError_) as caught:
        await server.list_terminals()
    assert not isinstance(caught.value, AuthenticationRejected)
    assert len(verification_calls) == 1


async def test_list_terminals_fails_on_error_status(monkeypatch):
    server, http, _ = await make_server(
        monkeypatch,
        http=FakeHttpClient(SimpleNamespace(status=500, body=b"boom")),
    )
    with pytest.raises(ConnectionError_, match="HTTP 500"):
        await server.list_terminals()


async def test_close_terminal_sends_delete_for_the_given_name(monkeypatch):
    server, http, _ = await make_server(
        monkeypatch,
        http=FakeHttpClient(SimpleNamespace(status=204, body=b"")),
    )
    await server.close_terminal("terminal-7")
    assert http.calls[0][0] == "DELETE"
    assert http.calls[0][1] == "https://host.test/user/alice/api/terminals/terminal-7"


async def test_close_terminal_fails_on_error_status(monkeypatch):
    server, http, _ = await make_server(
        monkeypatch,
        http=FakeHttpClient(SimpleNamespace(status=404, body=b"unknown")),
    )
    with pytest.raises(ConnectionError_, match="HTTP 404"):
        await server.close_terminal("does-not-exist")


async def test_close_terminal_raises_terminal_not_found_on_404(monkeypatch):
    server, http, _ = await make_server(
        monkeypatch,
        http=FakeHttpClient(SimpleNamespace(status=404, body=b"unknown")),
    )
    with pytest.raises(connection_module.TerminalNotFound, match="HTTP 404"):
        await server.close_terminal("does-not-exist")


async def test_close_terminal_error_on_another_status_is_not_terminal_not_found(monkeypatch):
    server, http, _ = await make_server(
        monkeypatch,
        http=FakeHttpClient(SimpleNamespace(status=500, body=b"boom")),
    )
    with pytest.raises(ConnectionError_, match="HTTP 500") as caught:
        await server.close_terminal("terminal-7")
    assert type(caught.value) is not connection_module.TerminalNotFound


class ScriptedHttpClient:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []

    async def request(self, *args):
        self.calls.append(args)
        return self.responses.pop(0)


def listing(*names):
    return SimpleNamespace(status=200, body=json.dumps([{"name": n} for n in names]).encode())


async def test_open_or_create_terminal_reattaches_without_creating(monkeypatch):
    http = ScriptedHttpClient(listing("1", "proc1"))
    server, _, connection_calls = await make_server(monkeypatch, http=http)
    terminal = await server.open_or_create_terminal("proc1")
    assert terminal.name == "proc1"
    assert [call[0] for call in http.calls] == ["GET"]


async def test_open_or_create_terminal_creates_with_the_name(monkeypatch):
    http = ScriptedHttpClient(
        listing("1"),
        SimpleNamespace(status=200, body=b'{"name":"proc1"}'),
    )
    server, _, connection_calls = await make_server(monkeypatch, http=http)
    terminal = await server.open_or_create_terminal("proc1")
    assert terminal.name == "proc1"
    method, url, _headers, body = http.calls[1]
    assert (method, url) == ("POST", "https://host.test/user/alice/api/terminals")
    assert json.loads(body) == {"name": "proc1"}


async def test_open_or_create_terminal_fails_when_server_ignores_the_name(monkeypatch):
    http = ScriptedHttpClient(
        listing("1"),
        SimpleNamespace(status=200, body=b'{"name":"2"}'),
        SimpleNamespace(status=204, body=b""),
    )
    server, _, connection_calls = await make_server(monkeypatch, http=http)
    with pytest.raises(ConnectionError_, match="ignored the requested terminal name"):
        await server.open_or_create_terminal("proc1")
    # the unwanted terminal is removed, and nothing is attached
    assert http.calls[2][0] == "DELETE"
    assert http.calls[2][1].endswith("/api/terminals/2")
    assert connection_calls == []


async def test_open_or_create_terminal_rejects_names_jupyter_cannot_route(monkeypatch):
    http = ScriptedHttpClient()
    server, _, _ = await make_server(monkeypatch, http=http)
    with pytest.raises(ConnectionError_, match="ASCII letters"):
        await server.open_or_create_terminal("alice.smith")
    assert http.calls == []
