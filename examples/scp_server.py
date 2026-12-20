"""Start the SSH listener with SCP on and the terminal off.

Same call as `hubterm scp-server`. The listener only accepts the
connection. SCP is filled in by the file service. Clients must
authenticate with a key listed in `authorized_keys`.

Connection details come from the environment; see examples/_common.py:
    export JUPYTER_BASE_URL="https://HOST/PATH/TO/JUPYTER/"
    export JUPYTER_TOKEN="a-short-lived-jupyterhub-token"

Run:
    ssh-keygen -t ed25519 -f ssh_host_key -N ""
    ssh-keygen -t ed25519 -f scp_client_key -N ""
    cp scp_client_key.pub authorized_keys
    python3 scp_server.py
    scp -i scp_client_key -P 8022 -o StrictHostKeyChecking=no \\
        local.bin scp@127.0.0.1:remote.bin
"""

import asyncio
import os
from types import SimpleNamespace

import _common

from hubterm import ssh_listen


def _args():
    port = os.environ.get("JUPYTER_SOCKS_PORT")
    return SimpleNamespace(
        base_url=_common.base_url(),
        socks_host=os.environ.get("JUPYTER_SOCKS_HOST"),
        socks_port=int(port) if port else None,
        insecure_tls=os.environ.get("JUPYTER_INSECURE_TLS") == "1",
        timeout=15.0,
        listen_host="127.0.0.1",
        listen_port=8022,
        host_key="ssh_host_key",
    )


async def main() -> None:
    authorized_keys = "authorized_keys"
    if not os.path.isfile(authorized_keys):
        raise SystemExit("create authorized_keys (see the module docstring)")
    acceptor = await ssh_listen.listen(
        _args(),
        authorized_keys=authorized_keys,
        resolve_token=_common.token,
        terminal=False,
        scp=True,
    )
    print(f"scp server listening on 127.0.0.1:{acceptor.get_port()}")
    await asyncio.Event().wait()


if __name__ == "__main__":
    asyncio.run(main())
