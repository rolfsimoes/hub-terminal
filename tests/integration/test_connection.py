import pytest
from hubclient.transport import ConnectionTransport

from hubterm.connection import Connection, ConnectionError_
from hubterm.server import JupyterServer
from tests.support.fake_jupyter import TOKEN, XSRF

pytestmark = pytest.mark.integration


def transport_for(fake_jupyter):
    return ConnectionTransport(ssl_context=fake_jupyter.client_ssl_context, timeout=2)


async def server_for(fake_jupyter):
    return await JupyterServer.connect(
        fake_jupyter.base_url,
        TOKEN,
        ssl_context=fake_jupyter.client_ssl_context,
        timeout=2,
    )


async def create_terminal_name(fake_jupyter):
    """Create a terminal via JupyterServer, close its session (leaving it
    running), and return its name, for tests that need an existing
    terminal name to hand `Connection.open` directly."""
    server = await server_for(fake_jupyter)
    terminal = await server.open_terminal()
    name = terminal.name
    await terminal.close()
    return name, server


async def test_open_opens_a_websocket_for_an_existing_terminal(fake_jupyter):
    name, server = await create_terminal_name(fake_jupyter)
    connection = await Connection.open(
        fake_jupyter.base_url,
        TOKEN,
        XSRF,
        name,
        transport=transport_for(fake_jupyter),
        session_timeout=600,
    )
    try:
        assert connection.closed is False
        assert connection.name == name
    finally:
        await connection.close()
        await server.close_terminal(name)


async def test_open_fails_for_unknown_terminal_name(fake_jupyter):
    with pytest.raises(ConnectionError_, match="could not open terminal WebSocket"):
        await Connection.open(
            fake_jupyter.base_url,
            TOKEN,
            XSRF,
            "does-not-exist",
            transport=transport_for(fake_jupyter),
        )


async def test_send_input_and_resize_reach_the_server(fake_jupyter):
    name, server = await create_terminal_name(fake_jupyter)
    connection = await Connection.open(
        fake_jupyter.base_url,
        TOKEN,
        XSRF,
        name,
        transport=transport_for(fake_jupyter),
    )
    try:
        await connection.send_input("echo hi\r")
        assert await connection.receive() == ("stdout", "echo hi\r")
        await connection.resize(24, 80)
    finally:
        await connection.close()
        await server.close_terminal(name)
    fake_jupyter.wait_idle()
    assert any(
        event.kind == "wss_received" and event.message == ["set_size", 24, 80]
        for event in fake_jupyter.transcript.events
    )


async def test_local_close_and_server_close_both_reach_closed_state(fake_jupyter):
    name, server = await create_terminal_name(fake_jupyter)
    connection = await Connection.open(
        fake_jupyter.base_url,
        TOKEN,
        XSRF,
        name,
        transport=transport_for(fake_jupyter),
    )
    await connection.close()
    assert connection.closed is True

    fake_jupyter.reset({"server_close": True})
    name2, server2 = await create_terminal_name(fake_jupyter)
    remote = await Connection.open(
        fake_jupyter.base_url,
        TOKEN,
        XSRF,
        name2,
        transport=transport_for(fake_jupyter),
    )
    assert await remote.receive() == ("closed", None)
    assert remote.closed is True
    await remote.close()


async def test_abrupt_disconnect_surfaces_as_disconnect_event(fake_jupyter):
    fake_jupyter.reset({"abrupt_close": True})
    name, server = await create_terminal_name(fake_jupyter)
    connection = await Connection.open(
        fake_jupyter.base_url,
        TOKEN,
        XSRF,
        name,
        transport=transport_for(fake_jupyter),
    )
    try:
        kind, _ = await connection.receive()
        assert kind == "disconnect"
        assert connection.closed is True
    finally:
        await connection.close()
