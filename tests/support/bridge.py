"""`hubterm` SSH listeners run as real subprocesses, for the stop tests.

`bridge_process` starts `hubterm ssh-server` or `hubterm scp-server` on a
free 127.0.0.1 port against the fake Jupyter, with an authorized client
key, and kills it at the end if it is still running. `Bridge.send`
signals it; `Bridge.exit` waits for the exit and returns
(status, elapsed, stderr).
"""

import asyncio
import contextlib
import os
import socket
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import pytest

from tests.support.fake_jupyter import TOKEN

REPO_ROOT = Path(__file__).resolve().parents[2]
# --timeout given to the bridge; the stop must end within it plus MARGIN.
TIMEOUT = 1.5
MARGIN = 1.5
BOUND = TIMEOUT + MARGIN
# Well under the per-test timeout, so a hang fails as an assertion.
WAIT = 4.0
COMMANDS = {
    "ssh-server": ["ssh-server"],
    "ssh-server-scp": ["ssh-server", "--enable-scp"],
    "scp-server": ["scp-server"],
}


def free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


async def eventually(predicate, timeout=WAIT):
    """Poll `predicate` until true; False if `timeout` passes first."""
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            return False
        await asyncio.sleep(0.05)
    return True


async def accepts_connections(port):
    try:
        _reader, writer = await asyncio.wait_for(asyncio.open_connection("127.0.0.1", port), 1)
    except (OSError, TimeoutError):
        return False
    writer.close()
    with contextlib.suppress(OSError):
        await writer.wait_closed()
    return True


@dataclass
class Bridge:
    process: asyncio.subprocess.Process
    port: int
    client_key: Path
    signalled_at: float | None = None

    def send(self, signum):
        if self.signalled_at is None:
            self.signalled_at = time.monotonic()
        self.process.send_signal(signum)

    async def exit(self, bound=BOUND):
        """Wait for the exit after `send`; return (status, elapsed, stderr).
        Fails if the process outlives `bound` + 1 s."""
        try:
            await asyncio.wait_for(self.process.wait(), bound + 1)
        except TimeoutError:
            pytest.fail(f"the bridge did not exit within {bound + 1} s of the signal")
        elapsed = time.monotonic() - self.signalled_at
        stderr = (await self.process.stderr.read()).decode(errors="replace")
        return self.process.returncode, elapsed, stderr


def assert_clean_exit(status, elapsed, stderr, bound=BOUND):
    assert status == 0, f"exit status {status}; stderr:\n{stderr}"
    assert elapsed <= bound, f"exit took {elapsed:.2f} s, bound {bound} s"
    for text in ("Traceback", "Task was destroyed", "Exception ignored"):
        assert text not in stderr, stderr


def _authorized_client(asyncssh, directory):
    client_key = directory / "client_key"
    authorized = directory / "authorized_keys"
    key = asyncssh.generate_private_key("ssh-ed25519")
    key.write_private_key(str(client_key))
    client_key.chmod(0o600)
    public = key.export_public_key()
    authorized.write_bytes(public if isinstance(public, bytes) else public.encode())
    authorized.chmod(0o600)
    return client_key, authorized


@contextlib.asynccontextmanager
async def bridge_process(tmp_path, base_url, *, command="ssh-server", timeout=TIMEOUT):
    asyncssh = pytest.importorskip("asyncssh")
    host_key = tmp_path / "host_key"
    asyncssh.generate_private_key("ssh-ed25519").write_private_key(str(host_key))
    client_key, authorized = _authorized_client(asyncssh, tmp_path)
    port = free_port()
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in ("JUPYTER_SOCKS_HOST", "JUPYTER_SOCKS_PORT", "JUPYTER_SESSION_TIMEOUT")
    }
    env["JUPYTER_TOKEN"] = TOKEN
    env["PYTHONPATH"] = os.pathsep.join(
        part for part in (str(REPO_ROOT), env.get("PYTHONPATH")) if part
    )
    extra = [] if command == "scp-server" else ["--no-reconnect"]
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "hubterm.cli",
        *COMMANDS[command],
        "--base-url",
        base_url,
        "--insecure-tls",
        "--timeout",
        str(timeout),
        *extra,
        "--host-key",
        str(host_key),
        "--authorized-keys",
        str(authorized),
        "--listen-host",
        "127.0.0.1",
        "--listen-port",
        str(port),
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.PIPE,
        env=env,
    )
    try:
        deadline = time.monotonic() + WAIT
        while not await accepts_connections(port):
            if process.returncode is not None or time.monotonic() > deadline:
                stderr = (await process.stderr.read()).decode(errors="replace")
                pytest.fail(f"the bridge did not start listening; stderr:\n{stderr}")
            await asyncio.sleep(0.05)
        yield Bridge(process, port, client_key)
    finally:
        if process.returncode is None:
            process.kill()
        await process.wait()


def ssh_connect(asyncssh, bridge, username="exec"):
    return asyncssh.connect(
        "127.0.0.1",
        bridge.port,
        username=username,
        known_hosts=None,
        client_keys=[str(bridge.client_key)],
        agent_path=None,
    )


def events(fake_jupyter, kind):
    return [event for event in fake_jupyter.transcript.events if event.kind == kind]
