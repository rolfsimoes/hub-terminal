import pytest

from hubterm.connection import ConnectionError_
from hubterm.server import JupyterServer
from tests.support.fake_jupyter import TOKEN

pytestmark = pytest.mark.integration


async def socks_server(fake_jupyter, fake_socks):
    return await JupyterServer.connect(
        fake_jupyter.base_url,
        TOKEN,
        socks_host=fake_socks.host,
        socks_port=fake_socks.port,
        ssl_context=fake_jupyter.client_ssl_context,
        timeout=2,
    )


async def test_socks_relays_terminal_creation_and_websocket(fake_jupyter, fake_socks):
    server = await socks_server(fake_jupyter, fake_socks)
    terminal = await server.open_terminal()
    assert any(event.kind == "wss_open" for event in fake_jupyter.transcript.events)
    await terminal.close()
    fake_socks.wait_idle()
    assert len(fake_socks.transcript) == 4  # /api/me + xsrf GET + create POST + WS
    assert all(record.result == 0 for record in fake_socks.transcript)


async def test_socks_relays_close_terminal(fake_jupyter, fake_socks):
    server = await socks_server(fake_jupyter, fake_socks)
    terminal = await server.open_terminal()
    name = terminal.name
    await terminal.close()
    fake_socks.wait_idle()  # let the WS tunnel's relay worker finish recording first
    fake_socks.reset()

    await server.close_terminal(name)
    fake_socks.wait_idle()
    assert len(fake_socks.transcript) == 1  # DELETE
    assert fake_socks.transcript[0].result == 0
    assert fake_jupyter.terminal_names == []


async def test_socks_wss_relay_preserves_output(fake_jupyter, fake_socks):
    server = await socks_server(fake_jupyter, fake_socks)
    terminal = await server.open_terminal()
    try:
        await terminal.write("through socks\r")
        assert (await terminal.__anext__()).data == "through socks\r"
    finally:
        await terminal.close()
    fake_socks.wait_idle()
    assert all(record.result == 0 for record in fake_socks.transcript)


async def test_socks_reports_connection_open_failure_when_proxy_unavailable(
    fake_jupyter, fake_socks
):
    with pytest.raises(ConnectionError_):
        await JupyterServer.connect(
            fake_jupyter.base_url,
            TOKEN,
            socks_host=fake_socks.host,
            socks_port=1,
            timeout=1,
        )
