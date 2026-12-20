"""JupyterServer.start_user_server maps auth errors to connection errors."""

import pytest
from hubclient import auth

from hubterm import connection
from hubterm import server as server_module
from hubterm.server import JupyterServer

pytestmark = pytest.mark.unit

BASE = "https://hub.example.org/user/alice"


def _patch(monkeypatch, result=None, error=None):
    async def fake_start_server(http, base_url, token):
        if error:
            raise error
        return result

    monkeypatch.setattr(server_module, "start_server", fake_start_server)


async def test_returns_the_state(monkeypatch):
    _patch(monkeypatch, result="starting")

    assert await JupyterServer.start_user_server(BASE, "tok") == "starting"


async def test_refused_token_is_authentication_rejected(monkeypatch):
    _patch(monkeypatch, error=auth.TokenRejected("HTTP 403"))

    with pytest.raises(connection.AuthenticationRejected):
        await JupyterServer.start_user_server(BASE, "tok")


async def test_other_failure_is_connection_error(monkeypatch):
    _patch(monkeypatch, error=auth.TokenValidationError("HTTP 500"))

    with pytest.raises(connection.ConnectionError_) as caught:
        await JupyterServer.start_user_server(BASE, "tok")
    assert not isinstance(caught.value, connection.AuthenticationRejected)
