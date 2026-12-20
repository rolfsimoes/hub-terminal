"""Bridge an SSH session to a Jupyter terminal, using asyncssh.

Demonstrates why HubTerminal.attach(input_stream, output_stream) is
duck-typed rather than tied to a particular process/console/PTY
abstraction: asyncssh's SSHServerProcess.stdin is read chunk by chunk (with
the line editor off, iterating it would wait for `\\n`), and its stdout.write
is already a plain sync callable accepting str.

Requires `pip install asyncssh` (not a hubterm dependency).
Covered by tests/integration/test_ssh_exec.py (test_example_ssh_bridge_*); re-run them if
asyncssh's process API changes.

Connection details come from the environment; see examples/_common.py:
    export JUPYTER_BASE_URL="https://HOST/PATH/TO/JUPYTER/"
    export JUPYTER_TOKEN="a-short-lived-jupyterhub-token"

Clients must authenticate with a key listed in `authorized_keys`.

Run:
    ssh-keygen -t ed25519 -f ssh_host_key -N ""
    ssh-keygen -t ed25519 -f ssh_client_key -N ""
    cp ssh_client_key.pub authorized_keys
    python3 ssh_bridge.py
    ssh -i ssh_client_key -p 8022 -o StrictHostKeyChecking=no localhost
"""

import asyncio
import os

import _common
import asyncssh

from hubterm import JupyterServer


class BridgeServer(asyncssh.SSHServer):
    """Accepts only a key listed in `authorized_keys`. Listens on 127.0.0.1."""

    def begin_auth(self, username):
        return True


async def handle_client(process: asyncssh.SSHServerProcess) -> None:
    server = await JupyterServer.connect(
        _common.base_url(),
        _common.token(),
        ssl_context=_common.ssl_context(),
    )
    terminal = await server.open_terminal()

    # Set the first size; later resizes arrive as TerminalSizeChanged in ssh_input().
    width, height, _pxwidth, _pxheight = process.get_terminal_size()
    if height and width:
        await terminal.resize(height, width)

    async def ssh_input():
        while not process.stdin.at_eof():
            try:
                chunk = await process.stdin.read(1024)
            except asyncssh.TerminalSizeChanged as exc:
                await terminal.resize(exc.height, exc.width)
                continue
            if not chunk:
                break
            yield chunk

    try:
        await terminal.attach(ssh_input(), process.stdout.write)
    finally:
        await terminal.close()
        process.exit(0)


async def main() -> None:
    authorized_keys = "authorized_keys"
    if not os.path.isfile(authorized_keys):
        raise SystemExit("create authorized_keys (see the module docstring)")
    await asyncssh.listen(
        "127.0.0.1",
        8022,
        server_factory=BridgeServer,
        server_host_keys=["ssh_host_key"],
        authorized_client_keys=authorized_keys,
        process_factory=handle_client,
        # asyncssh's line editor would rewrite newlines and echo locally; the remote
        # PTY already echoes and handles line endings, so turn the editor off.
        line_editor=False,
    )
    print("SSH bridge listening on 127.0.0.1:8022")
    await asyncio.Event().wait()


if __name__ == "__main__":
    asyncio.run(main())
