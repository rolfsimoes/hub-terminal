import asyncio
import os
import pty
import signal

import pytest

from hubterm.local_console import LocalConsole

pytestmark = pytest.mark.unit


@pytest.fixture
def pty_pair():
    master_fd, slave_fd = pty.openpty()
    try:
        yield master_fd, slave_fd
    finally:
        for fd in (master_fd, slave_fd):
            try:
                os.close(fd)
            except OSError:
                pass


async def test_context_manager_sets_and_restores_tty_mode(pty_pair):
    import termios

    _master_fd, slave_fd = pty_pair
    before = termios.tcgetattr(slave_fd)
    async with LocalConsole(stdin_fd=slave_fd, stdout_fd=slave_fd) as console:
        during = termios.tcgetattr(slave_fd)
        assert during != before  # raw mode changed local flags
        assert console.stdin_fd == slave_fd
    after = termios.tcgetattr(slave_fd)
    assert after == before  # restored on exit


async def test_input_stream_yields_typed_chunks(pty_pair):
    # Real usage always goes through `async with LocalConsole(...)` first;
    # that's what puts the pty in raw mode. Without it the pty stays in
    # canonical mode, buffering input until a newline (never sent here).
    master_fd, slave_fd = pty_pair
    async with LocalConsole(stdin_fd=slave_fd) as console:
        os.write(master_fd, b"abc")
        stream = console.input_stream()
        chunk = await asyncio.wait_for(stream.__anext__(), timeout=2)
        assert chunk == "abc"
        await stream.aclose()


async def test_input_stream_stops_on_detach_key_yielding_preceding_text(pty_pair):
    master_fd, slave_fd = pty_pair
    async with LocalConsole(stdin_fd=slave_fd, detach_key="\x1d") as console:
        os.write(master_fd, b"ab\x1dcd")  # detach key mid-chunk

        chunks = []
        async for chunk in console.input_stream():
            chunks.append(chunk)
        assert chunks == ["ab"]  # stopped at the detach key, "cd" never yielded


async def test_input_stream_ends_cleanly_on_local_eof(pty_pair):
    master_fd, slave_fd = pty_pair
    async with LocalConsole(stdin_fd=slave_fd) as console:
        os.close(master_fd)  # fixture teardown tolerates the double-close
        chunks = [chunk async for chunk in console.input_stream()]
        assert chunks == []


async def test_input_stream_calls_on_end_when_detach_key_seen(pty_pair):
    master_fd, slave_fd = pty_pair
    calls = []
    async with LocalConsole(stdin_fd=slave_fd, detach_key="\x1d") as console:
        os.write(master_fd, b"ab\x1d")
        chunks = [
            chunk async for chunk in console.input_stream(on_end=lambda: calls.append("sync"))
        ]
        assert chunks == ["ab"]
        assert calls == ["sync"]


async def test_input_stream_calls_on_end_when_local_eof(pty_pair):
    master_fd, slave_fd = pty_pair
    calls = []
    async with LocalConsole(stdin_fd=slave_fd) as console:
        os.close(master_fd)
        chunks = [
            chunk async for chunk in console.input_stream(on_end=lambda: calls.append("sync"))
        ]
        assert chunks == []
        assert calls == ["sync"]


async def test_input_stream_awaits_async_on_end(pty_pair):
    master_fd, slave_fd = pty_pair
    calls = []

    async def on_end():
        calls.append("async")

    async with LocalConsole(stdin_fd=slave_fd, detach_key="\x1d") as console:
        os.write(master_fd, b"\x1d")
        chunks = [chunk async for chunk in console.input_stream(on_end=on_end)]
        assert chunks == []
        assert calls == ["async"]


async def test_output_stream_writes_encoded_bytes(pty_pair):
    master_fd, slave_fd = pty_pair
    async with LocalConsole(stdin_fd=slave_fd, stdout_fd=slave_fd) as console:
        console.output_stream("olá\r\n")
        assert os.read(master_fd, 100) == "olá\r\n".encode()


async def test_watch_resize_calls_terminal_resize_immediately_and_on_sigwinch():
    calls = []

    class FakeTerminal:
        async def resize(self, rows, cols):
            calls.append((rows, cols))

    task = asyncio.ensure_future(LocalConsole(stdin_fd=0, stdout_fd=1).watch_resize(FakeTerminal()))
    await asyncio.sleep(0.05)
    assert len(calls) == 1  # called once immediately

    os.kill(os.getpid(), signal.SIGWINCH)
    await asyncio.sleep(0.05)
    assert len(calls) == 2  # and again after a resize signal

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


async def test_watch_resize_works_with_sync_resize_too():
    calls = []

    class FakeTerminal:
        def resize(self, rows, cols):
            calls.append((rows, cols))

    task = asyncio.ensure_future(LocalConsole(stdin_fd=0, stdout_fd=1).watch_resize(FakeTerminal()))
    await asyncio.sleep(0.05)
    assert len(calls) == 1

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
