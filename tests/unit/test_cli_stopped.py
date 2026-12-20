"""CLI side of a stopped or starting user server: exit codes and server-start."""

import sys

import pytest

from hubterm import cli, connection, ssh_listen
from hubterm.server import JupyterServer

pytestmark = pytest.mark.unit

CHECK_ARGV = [
    "ssh-server",
    "--base-url",
    "https://hub.example.org/user/alice",
    "--host-key",
    "/tmp/key",
    "--authorized-keys",
    "/tmp/authorized_keys",
    "--check-token",
]


def _patch_check(monkeypatch, error):
    calls = {"listen": 0}

    async def fake_listen(args, **kwargs):
        calls["listen"] += 1
        return "acceptor"

    async def fake_connect(args, token):
        raise error

    monkeypatch.setattr(ssh_listen, "listen", fake_listen)
    monkeypatch.setattr(cli, "connect_server", fake_connect)
    monkeypatch.setattr(cli, "resolve_token", lambda: "tok-123")
    return calls


def _run_main(monkeypatch, argv):
    monkeypatch.setattr(sys, "argv", ["hubterm", *argv])
    with pytest.raises(SystemExit) as caught:
        cli.main()
    return caught.value.code


def test_exit_codes_for_a_stopped_and_a_starting_server():
    assert cli.EXIT_SERVER_STOPPED == 6
    assert cli.EXIT_SERVER_STARTING == 7
    assert cli.EXIT_TOKEN_REJECTED == 3
    assert cli.EXIT_HUB_UNREACHABLE == 4


def test_check_token_stopped_server_exits_six(monkeypatch, capsys):
    calls = _patch_check(monkeypatch, connection.ServerStopped("not running"))

    assert _run_main(monkeypatch, CHECK_ARGV) == 6

    assert calls["listen"] == 0
    err = capsys.readouterr().err
    assert "hubterm: the user's server on the hub is stopped; start it in the hub" in err
    assert "did not answer" not in err
    assert "tok-123" not in err


def test_check_token_starting_server_exits_seven(monkeypatch, capsys):
    calls = _patch_check(monkeypatch, connection.ServerStarting("pending"))

    assert _run_main(monkeypatch, CHECK_ARGV) == 7

    assert calls["listen"] == 0
    err = capsys.readouterr().err
    assert "hubterm: the user's server on the hub is starting; try again in a moment" in err
    assert "did not answer" not in err
    assert "tok-123" not in err


def test_check_token_refused_and_no_answer_keep_their_codes(monkeypatch):
    _patch_check(monkeypatch, connection.AuthenticationRejected("refused"))
    assert _run_main(monkeypatch, CHECK_ARGV) == 3
    _patch_check(monkeypatch, connection.ConnectionError_("could not validate token"))
    assert _run_main(monkeypatch, CHECK_ARGV) == 4


# --- hubterm server-start ---


def _start_argv(*extra):
    return ["server-start", "--base-url", "https://hub.example.org/user/alice", *extra]


def _patch_start(monkeypatch, result=None, error=None):
    calls = []

    async def fake_start(base_url, token, **kwargs):
        calls.append((base_url, token, kwargs))
        if error:
            raise error
        return result

    monkeypatch.setattr(JupyterServer, "start_user_server", staticmethod(fake_start), raising=False)
    monkeypatch.setattr(cli, "resolve_token", lambda: "tok-123")
    return calls


def test_server_start_parses_the_connection_options():
    args = cli.build_parser().parse_args(
        _start_argv("--socks-host", "127.0.0.1", "--socks-port", "1080")
    )
    assert args.command == "server-start"
    assert args.base_url == "https://hub.example.org/user/alice"
    assert args.socks_host == "127.0.0.1"
    assert args.socks_port == 1080
    assert args.handler is cli.cmd_server_start


@pytest.mark.parametrize("result", ["starting", "running"])
def test_server_start_prints_the_state_and_exits_zero(monkeypatch, capsys, result):
    calls = _patch_start(monkeypatch, result=result)
    argv = _start_argv("--socks-host", "127.0.0.1", "--socks-port", "1080", "--timeout", "7")
    monkeypatch.setattr(sys, "argv", ["hubterm", *argv])

    cli.main()

    out, err = capsys.readouterr()
    assert f"server: {result}" in out
    assert "tok-123" not in out + err
    assert len(calls) == 1
    base_url, token, kwargs = calls[0]
    assert base_url == "https://hub.example.org/user/alice"
    assert token == "tok-123"
    assert kwargs["socks_host"] == "127.0.0.1"
    assert kwargs["socks_port"] == 1080
    assert kwargs["timeout"] == 7


def test_server_start_refused_token_exits_three(monkeypatch, capsys):
    _patch_start(monkeypatch, error=connection.AuthenticationRejected("HTTP 403"))

    assert _run_main(monkeypatch, _start_argv()) == 3
    assert "tok-123" not in capsys.readouterr().err


@pytest.mark.parametrize(
    "error",
    [connection.ConnectionError_("could not start the server: HTTP 500"), OSError("unreachable")],
)
def test_server_start_other_failure_exits_four(monkeypatch, capsys, error):
    _patch_start(monkeypatch, error=error)

    assert _run_main(monkeypatch, _start_argv()) == 4
    assert "tok-123" not in capsys.readouterr().err
