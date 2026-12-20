"""LocalConsole: an optional, opt-in helper that wires a real local TTY
into the async str input_stream/output_stream shape HubTerminal.attach()
expects.

This is deliberately a separate module: `HubTerminal` and
`JupyterServer` never import it and know nothing about it. It exists only
because "a real interactive terminal on this machine" is such a common
thing to attach that everyone building one would otherwise reinvent the
same raw-tty plumbing (see examples/interactive.py for it in use); it
carries no Jupyter-specific knowledge itself, and works with any
attach()-like consumer.

Detaching (the local input_stream ending) does not by itself end a
HubTerminal session; attach() only returns once both directions are
done, and the read side otherwise waits for remote output forever. Pass
`on_end` to `input_stream()` for whatever needs to happen then (typically
`terminal.close`); see examples/interactive.py.
"""

import asyncio
import contextlib
import inspect
import os
import shutil
import signal
import sys
import termios
import tty
from collections.abc import AsyncIterator


class LocalConsole:
    """Async context manager: puts the local terminal into raw mode for
    its duration and restores it on exit."""

    def __init__(self, *, detach_key: str | None = "\x1d", stdin_fd=None, stdout_fd=None):
        self.detach_key = detach_key
        self.stdin_fd = sys.stdin.fileno() if stdin_fd is None else stdin_fd
        self.stdout_fd = sys.stdout.fileno() if stdout_fd is None else stdout_fd
        self._saved_tty = None

    async def __aenter__(self) -> "LocalConsole":
        self._saved_tty = termios.tcgetattr(self.stdin_fd)
        tty.setraw(self.stdin_fd)
        return self

    async def __aexit__(self, *exc_info) -> None:
        if self._saved_tty is not None:
            try:
                termios.tcsetattr(self.stdin_fd, termios.TCSADRAIN, self._saved_tty)
            except termios.error:
                pass  # the underlying tty is already gone (e.g. local pty closed)

    async def input_stream(self, on_end=None) -> AsyncIterator[str]:
        """Yields raw chunks as they're typed. Ends on local EOF or on
        seeing `detach_key` (any of it before the key is yielded first).

        `on_end`, if given, is called (and awaited, if it returns an
        awaitable) right before ending either way, typically
        `terminal.close`, so a caller doesn't need its own wrapper
        generator just to react to "the user detached." LocalConsole
        still never references HubTerminal itself: `on_end` is an
        arbitrary zero-argument callback."""
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[str | None] = asyncio.Queue()

        def on_readable():
            chunk = os.read(self.stdin_fd, 4096).decode(errors="replace")
            queue.put_nowait(chunk or None)

        async def end():
            if on_end is not None:
                result = on_end()
                if inspect.isawaitable(result):
                    await result

        loop.add_reader(self.stdin_fd, on_readable)
        try:
            while True:
                chunk = await queue.get()
                if not chunk:
                    await end()
                    return
                if self.detach_key and self.detach_key in chunk:
                    before, _, _ = chunk.partition(self.detach_key)
                    if before:
                        yield before
                    await end()
                    return
                yield chunk
        finally:
            loop.remove_reader(self.stdin_fd)

    def output_stream(self, chunk: str) -> None:
        os.write(self.stdout_fd, chunk.encode())

    async def watch_resize(self, terminal) -> None:
        """Runs until cancelled: forwards the local terminal's size to
        `terminal.resize(rows, cols)`, once immediately and again on every
        SIGWINCH. `terminal` just needs an async `resize(rows, cols)`;
        any attach()-compatible terminal works, not only HubTerminal."""
        loop = asyncio.get_running_loop()
        resized = asyncio.Event()
        loop.add_signal_handler(signal.SIGWINCH, resized.set)
        try:
            while True:
                size = shutil.get_terminal_size()
                result = terminal.resize(size.lines, size.columns)
                if inspect.isawaitable(result):
                    await result
                resized.clear()
                await resized.wait()
        finally:
            loop.remove_signal_handler(signal.SIGWINCH)


@contextlib.asynccontextmanager
async def on_stop_signal(callback, signals=(signal.SIGTERM, signal.SIGINT)):
    """Call `callback()` (a plain function) in the event loop whenever one of
    `signals` arrives, for the duration of the block. On exit the previous
    handling of those signals is back."""
    loop = asyncio.get_running_loop()
    previous = {signum: signal.getsignal(signum) for signum in signals}
    for signum in signals:
        loop.add_signal_handler(signum, callback)
    try:
        yield
    finally:
        for signum in signals:
            loop.remove_signal_handler(signum)
            # remove_signal_handler sets the default; asyncio.run had its own SIGINT one.
            if previous[signum] is not None:
                signal.signal(signum, previous[signum])
