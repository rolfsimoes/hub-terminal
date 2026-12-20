"""A stopped or starting user server on a JupyterHub, seen from GET /api/me."""

import json

import pytest
from hubclient import auth

from hubterm import connection
from hubterm.server import JupyterServer

pytestmark = pytest.mark.unit

BASE = "https://hub.example.org/user/alice"


class Response:
    def __init__(self, status=200, headers=None, body=b""):
        self.status = status
        self.headers = headers or {}
        self.body = body


class Http:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    async def request(self, *args):
        self.calls.append(args)
        answer = self.responses.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


def redirect(location, status=302):
    return Response(status, {"location": location})


def hub_user(payload, status=200):
    return Response(status, {"content-type": "application/json"}, json.dumps(payload).encode())


# --- level 1: where /api/me redirects ---


@pytest.mark.parametrize(
    "location",
    [
        "/hub/login?next=%2Fhub%2Fuser%2Falice%2Fapi%2Fme",
        "/login?next=%2F",
        "https://hub.example.org/hub/login?next=%2F",
    ],
)
async def test_redirect_to_login_means_token_refused(location):
    http = Http([redirect(location)])

    with pytest.raises(auth.TokenRejected):
        await auth.verify_token(http, BASE, "secret-token")
    assert len(http.calls) == 1


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
async def test_any_redirect_status_is_read_the_same_way(status):
    http = Http([redirect("/hub/login", status)])

    with pytest.raises(auth.TokenRejected):
        await auth.verify_token(http, BASE, "secret-token")


@pytest.mark.parametrize(
    "location",
    ["/hub/spawn/alice", "/hub/user/alice/api/me", "/hub/spawn-pending/alice"],
)
async def test_redirect_to_spawn_asks_the_hub_and_reports_stopped(location):
    http = Http([redirect(location), hub_user({"name": "alice", "servers": {}})])

    with pytest.raises(auth.ServerStopped):
        await auth.verify_token(http, BASE, "secret-token")
    assert len(http.calls) == 2


@pytest.mark.parametrize(
    "location",
    [
        "https://elsewhere.example.org/somewhere/else",
        "/somewhere/else",
    ],
)
async def test_redirect_elsewhere_is_inconclusive_and_names_only_the_path(location):
    http = Http([redirect(location)])

    with pytest.raises(auth.TokenValidationError) as caught:
        await auth.verify_token(http, BASE, "secret-token")
    error = caught.value
    assert not isinstance(error, auth.TokenRejected)
    assert type(error).__name__ not in ("ServerStopped", "ServerStarting")
    message = str(error)
    assert "redirect" in message
    assert "/somewhere/else" in message
    assert "example.org" not in message
    assert len(http.calls) == 1


@pytest.mark.parametrize(
    "location",
    [
        "https://sso.other.org/login",
        "https://sso.other.org/oauth2/login?rd=/",
        "https://sso.other.org/hub/login",
        "http://hub.example.org/hub/login",
        "https://hub.example.org:8443/hub/login",
        "/user/alice/login",
        "/hub/loginx",
        "/hub/login/extra",
    ],
)
async def test_login_path_elsewhere_is_inconclusive(location):
    http = Http([redirect(location)])

    with pytest.raises(auth.TokenValidationError, match="redirect") as caught:
        await auth.verify_token(http, BASE, "secret-token")
    assert not isinstance(caught.value, auth.TokenRejected)
    assert len(http.calls) == 1


@pytest.mark.parametrize(
    "location",
    [
        "/hub/login/",
        "/hub/login/?next=%2F",
        "https://hub.example.org/login",
        "https://hub.example.org:443/hub/login?next=%2F",
    ],
)
async def test_login_path_on_the_same_host_means_token_refused(location):
    http = Http([redirect(location)])

    with pytest.raises(auth.TokenRejected):
        await auth.verify_token(http, BASE, "secret-token")


async def test_login_path_keeps_the_hub_prefix():
    base = "https://hub.example.org/jhub/user/alice"
    with pytest.raises(auth.TokenRejected):
        await auth.verify_token(Http([redirect("/jhub/hub/login")]), base, "t")
    with pytest.raises(auth.TokenValidationError, match="redirect") as caught:
        await auth.verify_token(Http([redirect("/hub/login")]), base, "t")
    assert not isinstance(caught.value, auth.TokenRejected)


@pytest.mark.parametrize(
    "location",
    [
        "/hub/spawner-x",
        "/hub/spawn-other/alice",
        "/hub/users/alice",
        "https://evil.example.org/hub/user/alice/",
        "https://evil.example.org/hub/spawn/alice",
        "http://hub.example.org/hub/spawn/alice",
    ],
)
async def test_spawn_path_elsewhere_is_inconclusive(location):
    http = Http([redirect(location)])

    with pytest.raises(auth.TokenValidationError, match="redirect") as caught:
        await auth.verify_token(http, BASE, "secret-token")
    assert not isinstance(caught.value, auth.TokenRejected)
    assert type(caught.value).__name__ not in ("ServerStopped", "ServerStarting")
    assert len(http.calls) == 1


@pytest.mark.parametrize("location", ["/hub/spawn", "/hub/spawn?next=%2F"])
async def test_exact_spawn_path_means_not_running(location):
    http = Http([redirect(location), hub_user({"servers": {}})])

    with pytest.raises(auth.ServerStopped):
        await auth.verify_token(http, BASE, "secret-token")


async def test_same_host_absolute_spawn_location_asks_the_hub():
    http = Http([redirect("https://hub.example.org/hub/spawn/alice"), hub_user({"servers": {}})])

    with pytest.raises(auth.ServerStopped):
        await auth.verify_token(http, BASE, "secret-token")
    assert http.calls[1][1] == "https://hub.example.org/hub/api/users/alice"


# --- level 2: the hub API says what the server is doing ---


async def test_hub_state_request_uses_the_same_token_and_the_hub_path():
    http = Http([redirect("/hub/spawn/alice"), hub_user({"servers": {}})])

    with pytest.raises(auth.ServerStopped):
        await auth.verify_token(http, BASE, "secret-token")

    method, url, headers = http.calls[1][:3]
    assert method == "GET"
    assert url == "https://hub.example.org/hub/api/users/alice"
    assert headers["Authorization"] == "token secret-token"


@pytest.mark.parametrize("base", [BASE + "/", BASE + "///"])
async def test_hub_state_request_ignores_a_trailing_slash(base):
    http = Http([redirect("/hub/spawn/alice"), hub_user({"servers": {}})])

    with pytest.raises(auth.ServerStopped):
        await auth.verify_token(http, base, "secret-token")
    assert http.calls[1][1] == "https://hub.example.org/hub/api/users/alice"


async def test_hub_state_request_keeps_the_hub_prefix():
    http = Http([redirect("/jhub/hub/spawn/alice"), hub_user({"servers": {}})])

    with pytest.raises(auth.ServerStopped):
        await auth.verify_token(http, "https://hub.example.org/jhub/user/alice/", "t")
    assert http.calls[1][1] == "https://hub.example.org/jhub/hub/api/users/alice"


@pytest.mark.parametrize(
    "payload",
    [
        {"name": "alice", "servers": {}},
        {"name": "alice"},
        {"name": "alice", "pending": None, "servers": {}},
        {"name": "alice", "servers": {"other": {"ready": False, "pending": "spawn"}}},
    ],
)
async def test_no_default_server_means_stopped(payload):
    http = Http([redirect("/hub/spawn/alice"), hub_user(payload)])

    with pytest.raises(auth.ServerStopped):
        await auth.verify_token(http, BASE, "secret-token")


@pytest.mark.parametrize(
    "payload",
    [
        {"servers": {"": {"ready": False, "pending": "spawn"}}},
        {"pending": "spawn", "servers": {}},
        {"pending": "spawn"},
        {"servers": {"": {"ready": False, "pending": "spawn"}}, "pending": None},
    ],
)
async def test_pending_spawn_means_starting(payload):
    http = Http([redirect("/hub/spawn-pending/alice"), hub_user(payload)])

    with pytest.raises(auth.ServerStarting):
        await auth.verify_token(http, BASE, "secret-token")


@pytest.mark.parametrize(
    "payload",
    [
        {"pending": "stop", "servers": {}},
        {"pending": "stop"},
        {"servers": {"": {"ready": False, "pending": "stop"}}},
        {"pending": "stop", "servers": {"": {"ready": True, "pending": None}}},
        {"pending": None, "servers": {"": {"ready": True, "pending": "stop"}}},
    ],
)
async def test_pending_stop_means_stopped(payload):
    http = Http([redirect("/hub/spawn/alice"), hub_user(payload)])

    with pytest.raises(auth.ServerStopped):
        await auth.verify_token(http, BASE, "secret-token")


async def test_ready_default_server_after_a_redirect_means_starting():
    payload = {"servers": {"": {"ready": True, "pending": None}}, "pending": None}
    http = Http([redirect("/hub/spawn/alice"), hub_user(payload)])

    with pytest.raises(auth.ServerStarting):
        await auth.verify_token(http, BASE, "secret-token")


@pytest.mark.parametrize(
    "answer",
    [
        Response(500, {"content-type": "text/html"}, b"error"),
        Response(403, {"content-type": "application/json"}, b'{"message": "no"}'),
        Response(200, {"content-type": "application/json"}, b"{"),
        Response(200, {"content-type": "application/json"}, b"[]"),
        Response(200, {"content-type": "text/html"}, b"<html>"),
        OSError("network is unreachable"),
    ],
)
async def test_when_the_hub_api_fails_the_server_is_reported_stopped(answer):
    http = Http([redirect("/hub/spawn/alice"), answer])

    with pytest.raises(auth.ServerStopped):
        await auth.verify_token(http, BASE, "secret-token")


async def test_stopped_message_never_holds_the_token():
    http = Http([redirect("/hub/spawn/alice"), hub_user({"servers": {}})])

    with pytest.raises(auth.ServerStopped) as caught:
        await auth.verify_token(http, BASE, "secret-token")
    assert "secret-token" not in str(caught.value)


# --- the exceptions reach the connection layer ---


def test_connection_has_stopped_and_starting_errors():
    assert hasattr(connection, "ServerStopped")
    assert hasattr(connection, "ServerStarting")
    assert issubclass(connection.ServerStopped, connection.ConnectionError_)
    assert issubclass(connection.ServerStarting, connection.ConnectionError_)
    assert not issubclass(connection.ServerStopped, connection.AuthenticationRejected)
    assert not issubclass(connection.ServerStarting, connection.AuthenticationRejected)


@pytest.mark.parametrize("name", ["ServerStopped", "ServerStarting"])
async def test_connect_turns_the_state_into_a_connection_error(monkeypatch, name):
    from hubterm import server as server_module

    async def fake_verify_token(http, base_url, token):
        raise getattr(auth, name)("the server is not running")

    monkeypatch.setattr(server_module, "verify_token", fake_verify_token)

    with pytest.raises(getattr(connection, name)):
        await JupyterServer.connect(BASE, "secret-token")


# --- level 3: start the server ---


def _start_http(status, body=b"", content_type="application/json"):
    return Http([Response(status, {"content-type": content_type}, body)])


@pytest.mark.parametrize("status", [400, 404, 500, 503])
async def test_start_server_other_answers_are_inconclusive(status):
    http = _start_http(status, b'{"message": "something else"}')

    with pytest.raises(auth.TokenValidationError) as caught:
        await auth.start_server(http, BASE, "secret-token")
    assert not isinstance(caught.value, auth.TokenRejected)
    assert "secret-token" not in str(caught.value)
