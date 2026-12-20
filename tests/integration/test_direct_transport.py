import pytest

from hubterm.server import JupyterServer
from tests.support.fake_jupyter import TOKEN

pytestmark = pytest.mark.integration


async def test_direct_transport_opens_terminal_and_websocket(fake_jupyter):
    server = await JupyterServer.connect(
        fake_jupyter.base_url,
        TOKEN,
        ssl_context=fake_jupyter.client_ssl_context,
        timeout=2,
    )
    terminal = await server.open_terminal()
    try:
        assert any(event.kind == "wss_open" for event in fake_jupyter.transcript.events)
    finally:
        await terminal.close()
