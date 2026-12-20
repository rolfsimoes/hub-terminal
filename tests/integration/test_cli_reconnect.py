import argparse

import pytest

from hubterm import JupyterServer, TerminalMessage, session
from tests.support.fake_jupyter import TOKEN

pytestmark = pytest.mark.integration


class RecordingWriter:
    """Write sink for `session.reconnect`: just records what it would have
    printed, without touching a tty or an SSH channel."""

    def __init__(self):
        self.written = []

    def __call__(self, chunk):
        self.written.append(chunk)


async def server_for(fake_jupyter, **kwargs):
    return await JupyterServer.connect(
        fake_jupyter.base_url,
        TOKEN,
        ssl_context=fake_jupyter.client_ssl_context,
        timeout=2,
        **kwargs,
    )


async def test_reconnect_reattaches_to_same_terminal_after_a_dropped_connection(fake_jupyter):
    fake_jupyter.reset({"abrupt_close": True})
    server = await server_for(fake_jupyter)
    terminal = await server.open_terminal()
    name = terminal.name

    # This is exactly the condition cmd_terminal's loop checks to decide
    # whether to call _reconnect(): a real dropped transport, not a clean
    # close or a local detach.
    message = await terminal.__anext__()
    assert message.kind == "disconnect"
    assert terminal.disconnect_reason

    # The network/proxy recovers -- the fake no longer kills new connections.
    fake_jupyter._scenario["abrupt_close"] = False

    args = argparse.Namespace(reconnect_attempts=3, reconnect_delay=0.01)
    write = RecordingWriter()
    reconnected = await session.reconnect(server, name, args, write)

    assert reconnected is not None
    assert reconnected.name == name
    assert any("reconnecting" in chunk for chunk in write.written)

    try:
        await reconnected.write("echo after reconnect\r")
        assert await reconnected.__anext__() == TerminalMessage("stdout", "echo after reconnect\r")
    finally:
        await reconnected.close()


async def test_reconnect_keeps_retrying_until_the_server_recovers(fake_jupyter):
    fake_jupyter.reset({"abrupt_close": True})
    server = await server_for(fake_jupyter)
    terminal = await server.open_terminal()
    name = terminal.name

    await terminal.__anext__()
    assert terminal.disconnect_reason

    attempts_before_recovery = 2

    class FlakyServer:
        """Wraps the real server: the first `attempts_before_recovery`
        reattach attempts still hit the fake's abrupt_close, then the
        underlying scenario is cleared so the next one succeeds -- proving
        `_reconnect` actually retries rather than giving up after one
        failure."""

        def __init__(self):
            self.attempts = 0

        async def open_terminal(self, terminal_name):
            self.attempts += 1
            if self.attempts > attempts_before_recovery:
                fake_jupyter._scenario["abrupt_close"] = False
            new_terminal = await server.open_terminal(terminal_name)
            if fake_jupyter._scenario.get("abrupt_close"):
                event = await new_terminal.__anext__()
                assert event.kind == "disconnect"
                raise ConnectionError("simulated still-down proxy")
            return new_terminal

    args = argparse.Namespace(reconnect_attempts=5, reconnect_delay=0.01)
    write = RecordingWriter()
    reconnected = await session.reconnect(FlakyServer(), name, args, write)

    assert reconnected is not None
    assert reconnected.name == name
    try:
        await reconnected.write("still alive\r")
        assert await reconnected.__anext__() == TerminalMessage("stdout", "still alive\r")
    finally:
        await reconnected.close()
