"""Session recovery for hubterm: reattach to a terminal after its
connection dropped. Duck-typed on `args` (`reconnect_attempts`,
`reconnect_delay`), so it knows nothing of the command line.
"""

import asyncio
import inspect


async def write_status(write, chunk: str) -> None:
    result = write(chunk)
    if inspect.isawaitable(result):
        await result


async def reconnect(server, name, args, write):
    """Try to reattach to the terminal `name` after its connection dropped,
    with exponential backoff. `write` is a chunk-writing sink with the same
    shape `attach()`'s `output_stream` expects (sync or async), used to
    report progress -- `LocalConsole.output_stream` for `terminal`,
    `process.stdout.write` for `ssh-server`. Returns the new
    `HubTerminal` on success, or `None` once `args.reconnect_attempts`
    consecutive attempts have failed."""
    delay = args.reconnect_delay
    for attempt in range(1, args.reconnect_attempts + 1):
        await write_status(
            write,
            f"\r\n[hubterm] reconnecting (attempt {attempt}/{args.reconnect_attempts})...\r\n",
        )
        try:
            return await server.open_terminal(name)
        except Exception as error:
            await write_status(write, f"\r[hubterm] reconnect failed: {error}\r\n")
            if attempt < args.reconnect_attempts:
                await asyncio.sleep(delay)
                delay = min(delay * 2, 30.0)
    return None
