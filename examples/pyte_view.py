"""Render a Jupyter terminal's raw output as an actual terminal screen,
using pyte (a Python terminal emulator).

hubterm deliberately does not interpret ANSI escape sequences;
TerminalMessage.data for "stdout"/"stderr" is opaque text, exactly as the
remote PTY sent it. pyte is what turns that raw stream into a rendered
screen: it consumes cursor moves, colors, and control sequences and keeps
a character grid you can read back as plain lines.

pyte.Stream.feed(str) is a plain sync callable accepting str; it already
satisfies attach()'s output_stream contract with no adapter code, the same
way asyncssh's stdout.write did in examples/ssh_bridge.py.

Requires `pip install pyte` (not a hubterm dependency).
Not covered by the test suite; verify it still works if pyte's API
changes.

Connection details come from the environment; see examples/_common.py:
    export JUPYTER_BASE_URL="https://HOST/PATH/TO/JUPYTER/"
    export JUPYTER_TOKEN="a-short-lived-jupyterhub-token"

Run:
    python3 pyte_view.py
"""

import asyncio

import _common
import pyte

from hubterm import JupyterServer

COLUMNS, ROWS = 80, 24


async def scripted_commands():
    """Stand-in for real input (a local TTY, an SSH session, etc.); see
    examples/ssh_bridge.py for input coming from somewhere real."""
    yield "echo hello from pyte\r"
    await asyncio.sleep(0.3)
    yield "ls\r"
    await asyncio.sleep(0.3)


async def main() -> None:
    server = await JupyterServer.connect(
        _common.base_url(),
        _common.token(),
        ssl_context=_common.ssl_context(),
    )
    terminal = await server.open_terminal()
    await terminal.resize(ROWS, COLUMNS)

    screen = pyte.Screen(COLUMNS, ROWS)
    stream = pyte.Stream(screen)

    pump = asyncio.ensure_future(terminal.attach(scripted_commands(), stream.feed))
    await asyncio.sleep(1.0)
    await terminal.close()
    await pump

    # screen.display is the rendered grid: one plain str per row, already
    # free of the ANSI/cursor noise a raw TerminalMessage.data would have.
    for line in screen.display:
        if line.strip():
            print(line.rstrip())


if __name__ == "__main__":
    asyncio.run(main())
