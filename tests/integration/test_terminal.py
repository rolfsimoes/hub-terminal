import asyncio

import pytest

from hubterm import JupyterServer, TerminalMessage
from hubterm.connection import AuthenticationRejected, ConnectionError_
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


async def test_open_terminal_write_read_resize_close_direct(fake_jupyter):
    server = await server_for(fake_jupyter)
    terminal = await server.open_terminal()
    try:
        await terminal.write("echo hi\r")
        assert await terminal.__anext__() == TerminalMessage("stdout", "echo hi\r")
        await terminal.resize(24, 80)
    finally:
        await terminal.close()
    assert terminal.closed is True


async def test_open_terminal_write_read_via_socks5(fake_jupyter, fake_socks):
    server = await server_for(fake_jupyter, socks_host=fake_socks.host, socks_port=fake_socks.port)
    terminal = await server.open_terminal()
    try:
        await terminal.write("through socks\r")
        assert await terminal.__anext__() == TerminalMessage("stdout", "through socks\r")
    finally:
        await terminal.close()
    fake_socks.wait_idle()
    assert all(record.result == 0 for record in fake_socks.transcript)


async def test_async_context_manager_closes_on_exit(fake_jupyter):
    server = await server_for(fake_jupyter)
    async with await server.open_terminal() as terminal:
        assert terminal.closed is False
    assert terminal.closed is True


async def test_attach_echoes_scripted_input_to_external_sink(fake_jupyter):
    server = await server_for(fake_jupyter)
    terminal = await server.open_terminal()

    async def scripted_input():
        yield "hello\r"

    output = []

    async def close_after_reply():
        await asyncio.sleep(0.05)
        await terminal.close()

    closer = asyncio.ensure_future(close_after_reply())
    await terminal.attach(scripted_input(), output.append)
    await closer

    assert "hello\r" in output


async def test_operations_after_close_raise(fake_jupyter):
    server = await server_for(fake_jupyter)
    terminal = await server.open_terminal()
    await terminal.close()
    with pytest.raises(RuntimeError):
        await terminal.write("x")
    with pytest.raises(RuntimeError):
        await terminal.resize(1, 1)


async def test_write_after_server_close_raises(fake_jupyter):
    fake_jupyter.reset({"server_close": True})
    server = await server_for(fake_jupyter)
    terminal = await server.open_terminal()
    try:
        assert await terminal.__anext__() == TerminalMessage("closed", None)
        with pytest.raises(RuntimeError):
            await terminal.write("x")
    finally:
        await terminal.close()


async def test_connect_fails_fast_with_invalid_token(fake_jupyter):
    with pytest.raises(AuthenticationRejected):
        await JupyterServer.connect(
            fake_jupyter.base_url,
            "wrong-token",
            ssl_context=fake_jupyter.client_ssl_context,
            timeout=2,
        )


async def test_root_403_does_not_discard_a_valid_token(fake_jupyter):
    fake_jupyter.reset({"root_status": 403})
    with pytest.raises(ConnectionError_) as caught:
        await server_for(fake_jupyter)
    assert not isinstance(caught.value, AuthenticationRejected)


async def test_rest_403_does_not_discard_a_valid_token(fake_jupyter):
    fake_jupyter.reset({"list_status": 403})
    server = await server_for(fake_jupyter)
    with pytest.raises(ConnectionError_) as caught:
        await server.list_terminals()
    assert not isinstance(caught.value, AuthenticationRejected)


async def test_rest_403_discards_token_after_expiry_is_confirmed(fake_jupyter):
    fake_jupyter.reset({"list_status": 403, "reject_me_after": 1})
    server = await server_for(fake_jupyter)
    with pytest.raises(AuthenticationRejected):
        await server.list_terminals()


async def test_websocket_403_does_not_discard_a_valid_token(fake_jupyter):
    fake_jupyter.reset({"terminals": ["existing"], "websocket_status": 403})
    server = await server_for(fake_jupyter)
    with pytest.raises(ConnectionError_) as caught:
        await server.open_terminal("existing")
    assert not isinstance(caught.value, AuthenticationRejected)


async def test_websocket_403_discards_token_after_expiry_is_confirmed(fake_jupyter):
    fake_jupyter.reset(
        {
            "terminals": ["existing"],
            "websocket_status": 403,
            "reject_me_after": 1,
        }
    )
    server = await server_for(fake_jupyter)
    with pytest.raises(AuthenticationRejected):
        await server.open_terminal("existing")


async def test_open_terminal_by_name_reattaches(fake_jupyter):
    server = await server_for(fake_jupyter)
    created = await server.open_terminal()
    name = created.name
    await created.close()

    reattached = await server.open_terminal(name)
    try:
        assert reattached.name == name
    finally:
        await reattached.close()


async def test_open_terminal_by_unknown_name_fails(fake_jupyter):
    server = await server_for(fake_jupyter)
    with pytest.raises(ConnectionError_):
        await server.open_terminal("does-not-exist")
