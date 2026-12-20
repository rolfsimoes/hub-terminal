"""HubTerminal: the public asynchronous abstraction over a connected
remote terminal session. Speaks only in terms of write/read/resize/attach/
lifecycle. No WebSocket, SOCKS5, or Jupyter wire-message concepts appear
here; those belong entirely to `connection.Connection`.

Constructed only by `JupyterServer.open_terminal()`; there is no public
`connect()` here, since deciding whether a terminal is created or reused
is `JupyterServer`'s responsibility, not this one's.
"""

import asyncio
import inspect
from dataclasses import dataclass

from .connection import Connection


@dataclass(frozen=True)
class TerminalMessage:
    kind: str
    # Opaque and usually `str` (terminal output), but the Jupyter protocol
    # allows arbitrary JSON for some kinds (e.g. the initial "setup"
    # message carries a JSON object); never assume it's text without
    # checking.
    data: object


class HubTerminal:
    def __init__(self, connection: Connection):
        self._connection = connection
        self._ended = False
        self._disconnect_reason: str | None = None

    @property
    def closed(self) -> bool:
        return self._connection.closed

    @property
    def disconnect_reason(self) -> str | None:
        """Why the session ended, if it ended via `"disconnect"` (a
        transport error, or the server's own Terminado-level "disconnect"
        message) rather than a clean `"closed"` frame or a local
        `close()`. `None` until then, or if it never happens."""
        return self._disconnect_reason

    @property
    def name(self) -> str:
        """The remote terminal's name, usable as `name` in a later
        `JupyterServer.open_terminal()`/`close_terminal()` call."""
        return self._connection.name

    async def write(self, data: str) -> None:
        if self.closed:
            raise RuntimeError("terminal is closed")
        await self._connection.send_input(data)

    async def resize(self, rows: int, cols: int) -> None:
        if self.closed:
            raise RuntimeError("terminal is closed")
        await self._connection.resize(rows, cols)

    async def interrupt(self) -> None:
        await self.write("\x03")

    async def close(self) -> None:
        await self._connection.close()

    def __aiter__(self) -> "HubTerminal":
        return self

    async def __anext__(self) -> TerminalMessage:
        if self._ended:
            raise StopAsyncIteration
        kind, data = await self._connection.receive()
        if kind in ("closed", "disconnect"):
            self._ended = True
        if kind == "disconnect" and isinstance(data, str):
            self._disconnect_reason = data
        return TerminalMessage(kind, data)

    async def attach(self, input_stream, output_stream) -> None:
        """Pump `input_stream` into `write` and terminal output into
        `output_stream`, concurrently, until the input is exhausted and the
        terminal closes. Cancelling the caller's task stops both pumps
        cleanly."""
        read_task = asyncio.ensure_future(self._pump_output(output_stream))
        write_task = asyncio.ensure_future(self._pump_input(input_stream))
        try:
            done, _ = await asyncio.wait(
                {read_task, write_task}, return_when=asyncio.FIRST_COMPLETED
            )
            if read_task in done:
                write_task.cancel()
                await asyncio.gather(write_task, return_exceptions=True)
            else:
                error = write_task.exception()
                if error is not None:
                    read_task.cancel()
                    await asyncio.gather(read_task, return_exceptions=True)
                    raise error
                await read_task
            for task in done:
                task.result()
        except asyncio.CancelledError:
            read_task.cancel()
            write_task.cancel()
            await asyncio.gather(read_task, write_task, return_exceptions=True)
            raise

    async def _pump_output(self, output_stream) -> None:
        async for message in self:
            # Only stdout/stderr are actual terminal output. Other kinds
            # carry non-output payloads that happen to look similar: the
            # initial "setup" message is a JSON object, and "disconnect"
            # carries a diagnostic *description* of the failure (a str) in
            # its data field, not terminal output; neither belongs in an
            # external output sink.
            if message.kind not in ("stdout", "stderr"):
                continue
            result = output_stream(message.data)
            if inspect.isawaitable(result):
                await result

    async def _pump_input(self, input_stream) -> None:
        async for chunk in input_stream:
            try:
                await self.write(chunk)
            except RuntimeError:
                return

    async def __aenter__(self) -> "HubTerminal":
        return self

    async def __aexit__(self, *exc_info) -> None:
        await self.close()
