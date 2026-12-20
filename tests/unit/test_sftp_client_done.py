"""The asyncssh channel behaviour that `sftp_bridge._client_done` relies on.

An upload closed after the client is done (EOF, close, lost connection) is
not the client's own close, so it is deleted instead of committed. That
check reads asyncssh's private `_recv_state` and the public `is_closing()`.
asyncssh is not pinned: if an upgrade changes either, these tests fail in
the commit check (`-m unit`) instead of the old bug coming back silently.

A real asyncssh server and client talk over a socketpair (no network).
"""

import asyncio
import socket

import pytest

from hubterm.sftp_bridge import _client_done

pytestmark = pytest.mark.unit


async def _session():
    """A server channel with a connected client; returns (client, process, chan, server)."""
    asyncssh = pytest.importorskip("asyncssh")
    server_sock, client_sock = socket.socketpair()
    channels = asyncio.Queue()

    async def handle(process):
        await channels.put(process.channel)
        await asyncio.Event().wait()

    class Server(asyncssh.SSHServer):
        def begin_auth(self, username):
            return False

    server_task = asyncio.ensure_future(
        asyncssh.run_server(
            server_sock,
            server_factory=Server,
            server_host_keys=[asyncssh.generate_private_key("ssh-ed25519")],
            process_factory=handle,
        )
    )
    client = await asyncssh.run_client(
        client_sock,
        host="127.0.0.1",
        known_hosts=None,
        username="u",
        client_keys=None,
        agent_path=None,
    )
    process = await client.create_process("cat")
    chan = await asyncio.wait_for(channels.get(), 5)
    return client, process, chan, server_task


async def _eventually(predicate, timeout=3):
    for _ in range(int(timeout / 0.02)):
        if predicate():
            return True
        await asyncio.sleep(0.02)
    return predicate()


async def test_an_asyncssh_channel_still_has_the_private_recv_state():
    client, _process, chan, server = await _session()
    try:
        assert hasattr(chan, "_recv_state"), "asyncssh renamed _recv_state: fix _client_done"
        assert chan._recv_state == "open"
        assert callable(chan.is_closing)
        assert chan.is_closing() is False
        assert _client_done(chan) is False
    finally:
        client.close()
        server.cancel()


async def test_a_client_eof_marks_the_client_done():
    client, process, chan, server = await _session()
    try:
        process.stdin.write_eof()
        assert await _eventually(lambda: chan._recv_state != "open")
        assert _client_done(chan) is True
    finally:
        client.close()
        server.cancel()


async def test_a_lost_connection_marks_the_client_done():
    client, _process, chan, server = await _session()
    try:
        client.abort()
        assert await _eventually(chan.is_closing)
        assert _client_done(chan) is True
    finally:
        server.cancel()


def test_an_object_that_is_not_a_channel_counts_as_connected():
    assert _client_done(object()) is False
