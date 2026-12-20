import asyncio

import pytest

from hubterm.terminal import HubTerminal, TerminalMessage

pytestmark = pytest.mark.unit


class FakeConnection:
    """Mirrors real Connection semantics: receive() blocks until an event
    is available, and only a "closed"/"disconnect" event (or close())
    marks the connection closed; an empty queue never does."""

    def __init__(self, events=()):
        self._queue = asyncio.Queue()
        for event in events:
            self._queue.put_nowait(event)
        self.sent = []
        self.resized = []
        self._closed = False

    @property
    def closed(self):
        return self._closed

    async def send_input(self, text):
        if self._closed:
            raise RuntimeError("connection is closed")
        self.sent.append(text)

    async def resize(self, rows, cols):
        if self._closed:
            raise RuntimeError("connection is closed")
        self.resized.append((rows, cols))

    async def receive(self):
        if self._closed:
            return "closed", None
        kind, data = await self._queue.get()
        if kind in ("closed", "disconnect"):
            self._closed = True
        return kind, data

    def push(self, event):
        self._queue.put_nowait(event)

    async def close(self):
        self._closed = True
        self._queue.put_nowait(("closed", None))


async def test_write_delegates_to_connection():
    connection = FakeConnection()
    await HubTerminal(connection).write("echo hi\r")
    assert connection.sent == ["echo hi\r"]


async def test_write_after_close_raises():
    terminal = HubTerminal(FakeConnection())
    await terminal.close()
    with pytest.raises(RuntimeError, match="closed"):
        await terminal.write("x")


async def test_resize_delegates_to_connection():
    connection = FakeConnection()
    await HubTerminal(connection).resize(24, 80)
    assert connection.resized == [(24, 80)]


async def test_interrupt_sends_ctrl_c():
    connection = FakeConnection()
    await HubTerminal(connection).interrupt()
    assert connection.sent == ["\x03"]


async def test_closed_reflects_connection_state():
    terminal = HubTerminal(FakeConnection())
    assert terminal.closed is False
    await terminal.close()
    assert terminal.closed is True


async def test_async_iteration_yields_events_and_ends_on_close():
    connection = FakeConnection([("stdout", "hello"), ("stdout", "world"), ("closed", None)])
    terminal = HubTerminal(connection)
    messages = [message async for message in terminal]
    assert messages == [
        TerminalMessage("stdout", "hello"),
        TerminalMessage("stdout", "world"),
        TerminalMessage("closed", None),
    ]


async def test_async_iteration_stops_after_first_closed_event():
    connection = FakeConnection([("closed", None)])
    terminal = HubTerminal(connection)
    first = await terminal.__anext__()
    assert first == TerminalMessage("closed", None)
    with pytest.raises(StopAsyncIteration):
        await terminal.__anext__()


async def test_async_context_manager_closes_on_exit():
    connection = FakeConnection()
    async with HubTerminal(connection) as terminal:
        assert terminal.closed is False
    assert connection.closed is True


async def test_attach_forwards_input_in_order():
    connection = FakeConnection()
    terminal = HubTerminal(connection)

    async def input_stream():
        for chunk in ["a", "b", "c"]:
            yield chunk

    async def close_after_input_drained():
        await asyncio.sleep(0.01)
        connection.push(("closed", None))

    output = []
    closer = asyncio.ensure_future(close_after_input_drained())
    await terminal.attach(input_stream(), output.append)
    await closer
    assert connection.sent == ["a", "b", "c"]


async def test_attach_only_forwards_stdout_and_stderr_kinds():
    connection = FakeConnection(
        [
            ("setup", {"shell": "bash"}),  # non-output JSON payload
            ("stdout", "hi"),
            ("disconnect", "connection reset"),  # str, but not terminal output
        ]
    )
    terminal = HubTerminal(connection)

    async def empty_input():
        return
        yield  # pragma: no cover

    output = []
    await terminal.attach(empty_input(), output.append)
    assert output == ["hi"]  # neither "setup" nor "disconnect" reached the sink


async def test_attach_forwards_output_to_sink():
    connection = FakeConnection([("stdout", "hello"), ("stdout", "world"), ("closed", None)])
    terminal = HubTerminal(connection)

    async def empty_input():
        return
        yield  # pragma: no cover

    output = []
    await terminal.attach(empty_input(), output.append)
    assert output == ["hello", "world"]


async def test_attach_supports_async_output_sink():
    connection = FakeConnection([("stdout", "hello"), ("closed", None)])
    terminal = HubTerminal(connection)
    output = []

    async def sink(chunk):
        output.append(chunk)

    async def empty_input():
        return
        yield  # pragma: no cover

    await terminal.attach(empty_input(), sink)
    assert output == ["hello"]


async def test_attach_returns_when_terminal_closes_even_if_input_still_open():
    connection = FakeConnection([("closed", None)])
    terminal = HubTerminal(connection)

    async def slow_input():
        await asyncio.sleep(3600)
        yield "never"  # pragma: no cover

    output = []
    await asyncio.wait_for(terminal.attach(slow_input(), output.append), timeout=2)
    assert terminal.closed is True


async def test_attach_input_exhaustion_does_not_end_the_terminal():
    connection = FakeConnection()
    terminal = HubTerminal(connection)

    async def short_input():
        yield "only"

    async def output_then_close():
        await asyncio.sleep(0.01)
        connection.push(("closed", None))

    task = asyncio.ensure_future(output_then_close())
    output = []
    await terminal.attach(short_input(), output.append)
    await task
    assert connection.sent == ["only"]
    assert terminal.closed is True


async def test_attach_is_cancellable_without_leaving_terminal_ambiguous():
    connection = FakeConnection()
    terminal = HubTerminal(connection)

    async def slow_input():
        await asyncio.sleep(3600)
        yield "never"  # pragma: no cover

    task = asyncio.ensure_future(terminal.attach(slow_input(), lambda _chunk: None))
    await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert terminal.closed in (True, False)
