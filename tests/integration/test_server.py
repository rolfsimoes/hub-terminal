import pytest

from hubterm.connection import ConnectionError_
from hubterm.server import JupyterServer
from tests.support.fake_jupyter import TOKEN

pytestmark = pytest.mark.integration


async def server_for(fake_jupyter, **kwargs):
    return await JupyterServer.connect(
        fake_jupyter.base_url,
        TOKEN,
        ssl_context=fake_jupyter.client_ssl_context,
        timeout=2,
        **kwargs,
    )


async def test_list_terminals_starts_empty(fake_jupyter):
    server = await server_for(fake_jupyter)
    assert await server.list_terminals() == []


async def test_list_terminals_reflects_open_terminals(fake_jupyter):
    server = await server_for(fake_jupyter)
    first = await server.open_terminal()
    second = await server.open_terminal()
    try:
        names = {info.name for info in await server.list_terminals()}
        assert names == {first.name, second.name}
    finally:
        await first.close()
        await second.close()


async def test_open_terminal_creates_a_distinct_terminal_each_time(fake_jupyter):
    server = await server_for(fake_jupyter)
    first = await server.open_terminal()
    second = await server.open_terminal()
    try:
        assert first.name != second.name
        assert fake_jupyter.terminal_names == [first.name, second.name]
    finally:
        await first.close()
        await second.close()


async def test_close_terminal_ends_it_without_needing_an_open_session(fake_jupyter):
    server = await server_for(fake_jupyter)
    terminal = await server.open_terminal()
    name = terminal.name
    await terminal.close()  # session ends; terminal keeps running server-side
    assert fake_jupyter.terminal_names == [name]

    await server.close_terminal(name)
    assert fake_jupyter.terminal_names == []


async def test_close_terminal_on_unknown_name_fails(fake_jupyter):
    server = await server_for(fake_jupyter)
    with pytest.raises(ConnectionError_):
        await server.close_terminal("does-not-exist")


async def test_close_terminal_while_session_is_attached_surfaces_as_server_close(fake_jupyter):
    server = await server_for(fake_jupyter)
    terminal = await server.open_terminal()
    name = terminal.name
    try:
        # Close the resource from the "server" side while a session is attached.
        await server.close_terminal(name)
        message = await terminal.__anext__()
        assert message.kind in ("closed", "disconnect")
    finally:
        await terminal.close()
