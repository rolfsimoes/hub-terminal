"""An actual interactive terminal session against a remote Jupyter
terminal, driven by your real keyboard.

Raw bytes flow both ways with zero interpretation, exactly like `ssh`
does; cursor movement, colors, and every other ANSI sequence the remote
shell sends arrive untouched at your real stdout, which is already a
terminal emulator and renders all of that natively. hubterm
never touches any of it either way, by design.

The local-tty plumbing (raw mode, reading keystrokes, watching window
resizes) has nothing to do with Jupyter; it's generic "wire a real
terminal into async str streams" work every such client needs, so it
lives in the optional, opt-in hubterm.local_console.LocalConsole
helper instead of being reinvented here. See that module's docstring:
HubTerminal/JupyterServer never import it and know nothing about it.

(Contrast with examples/pyte_view.py, which uses pyte (a *Python*
terminal emulator) to parse that same raw output into a programmatically
readable screen buffer. That's for when you want to inspect or automate
against the screen state, not for a normal interactive session.)

Not covered by the test suite. Connection details come from the
environment; see examples/_common.py:
    export JUPYTER_BASE_URL="https://HOST/PATH/TO/JUPYTER/"
    export JUPYTER_TOKEN="a-short-lived-jupyterhub-token"

Ctrl-] detaches (the remote shell keeps running, so you can reattach
later with JupyterServer.open_terminal(name), see README).

Run:
    python3 interactive.py
"""

import asyncio

import _common

from hubterm import JupyterServer
from hubterm.local_console import LocalConsole


async def main() -> None:
    server = await JupyterServer.connect(
        _common.base_url(),
        _common.token(),
        ssl_context=_common.ssl_context(),
    )
    terminal = await server.open_terminal()

    detached_locally = False

    async def on_local_input_end():
        # attach() only stops once both directions finish, and the read
        # side would otherwise keep waiting for remote output forever
        # after local input ends, so end the session ourselves. Also
        # records that *we* ended it, as opposed to the remote terminal
        # ending the session first (e.g. the remote shell exited): only
        # in the former case is it still running server-side afterwards.
        nonlocal detached_locally
        detached_locally = True
        await terminal.close()

    async with LocalConsole() as console:
        print(f"[hubterm] attached to terminal {terminal.name!r} (Ctrl-] detaches)\r")
        resize_watcher = asyncio.ensure_future(console.watch_resize(terminal))
        try:
            await terminal.attach(
                console.input_stream(on_end=on_local_input_end),
                console.output_stream,
            )
        finally:
            resize_watcher.cancel()
            if not terminal.closed:
                await terminal.close()
    # Print only after LocalConsole restores normal ("cooked") tty mode:
    # while still raw, a bare "\n" doesn't return the cursor to column 0
    # (that translation, OPOST, is off in raw mode), leaving the next
    # thing printed (your shell's own prompt) glued to the end of this
    # line instead of starting a fresh one.
    if detached_locally:
        print(f"detached from terminal {terminal.name!r} (still running on the server)")
    else:
        print(f"session ended (terminal {terminal.name!r} may no longer be running)")


if __name__ == "__main__":
    asyncio.run(main())
