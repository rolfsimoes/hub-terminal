"""SCP and SFTP sessions when the listener is stopped by SIGTERM or SIGINT.

The bridge runs as a real subprocess; the client is OpenSSH `scp`, in SFTP
mode (the default) and in legacy mode (`-O`). The contract on a stop:

- an upload still sending data is aborted: the client exits non-zero, the
  file is deleted, and no final chunk (`-1`, or an unchunked PUT) is ever
  sent, so a truncated file is never committed as complete;
- an upload whose final PUT is already in flight is awaited and completes;
- a download in progress ends the client with a non-zero status and leaves
  the file on the server as it was;
- an idle SFTP session is closed at once, without waiting for `--timeout`;
- all cleanups (exec and SCP) run together, within one `--timeout` bound;
- the bridge exits 0 without a traceback.
"""

import asyncio
import contextlib
import json
import secrets
import shutil
import signal
import sys

import pytest

from tests.support.bridge import (
    BOUND,
    TIMEOUT,
    WAIT,
    assert_clean_exit,
    bridge_process,
    events,
    eventually,
    ssh_connect,
)

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not sys.platform.startswith("linux"), reason="needs Linux"),
    pytest.mark.skipif(shutil.which("scp") is None, reason="OpenSSH scp not installed"),
    pytest.mark.timeout(20),
]

MODES = {"sftp": [], "legacy": ["-O"]}
SCP_COMMANDS = ["scp-server", "ssh-server-scp"]
MIB = 1024 * 1024


async def start_scp(bridge, mode, source, destination):
    # -F /dev/null avoids broken system ssh_config.d includes in some environments.
    return await asyncio.create_subprocess_exec(
        "scp",
        *MODES[mode],
        "-F",
        "/dev/null",
        "-i",
        str(bridge.client_key),
        "-P",
        str(bridge.port),
        "-o",
        "IdentitiesOnly=yes",
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        "UserKnownHostsFile=/dev/null",
        "-o",
        "BatchMode=yes",
        "-o",
        "PasswordAuthentication=no",
        source,
        destination,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.PIPE,
    )


async def scp_status(process):
    try:
        await asyncio.wait_for(process.wait(), BOUND + 2)
    except TimeoutError:
        process.kill()
        await process.wait()
        pytest.fail("scp did not end after the stop")
    stderr = (await process.stderr.read()).decode(errors="replace")
    return process.returncode, stderr


def file_puts(fake_jupyter, name):
    """The `chunk` field of every file PUT for `name`, in arrival order
    (None for an unchunked PUT)."""
    chunks = []
    for event in events(fake_jupyter, "http"):
        if event.method == "PUT" and event.path.endswith("/api/contents/" + name):
            model = json.loads(event.body)
            if model.get("type") == "file":
                chunks.append(model.get("chunk"))
    return chunks


def stored(fake_jupyter, name):
    with contextlib.suppress(KeyError):
        return fake_jupyter.file_bytes(name)
    return None


@contextlib.asynccontextmanager
async def scenario(fake_jupyter, values):
    fake_jupyter.reset(values)
    try:
        yield
    finally:
        await asyncio.to_thread(fake_jupyter.reset)
        await asyncio.to_thread(fake_jupyter.wait_idle)


@pytest.mark.parametrize("command", SCP_COMMANDS)
@pytest.mark.parametrize("mode", list(MODES))
async def test_upload_in_progress_at_the_signal_is_aborted_and_deleted(
    fake_jupyter, tmp_path, mode, command
):
    source = tmp_path / "big.bin"
    source.write_bytes(secrets.token_bytes(4 * MIB))
    async with scenario(fake_jupyter, {"put_delay": 0.4}):
        async with bridge_process(tmp_path, fake_jupyter.base_url, command=command) as bridge:
            scp = await start_scp(bridge, mode, str(source), "scp@127.0.0.1:big.bin")
            assert await eventually(lambda: file_puts(fake_jupyter, "big.bin"))
            bridge.send(signal.SIGTERM)
            status, scp_stderr = await scp_status(scp)
            result = await bridge.exit()
        assert status != 0, scp_stderr
        assert_clean_exit(*result)
        chunks = file_puts(fake_jupyter, "big.bin")
        assert None not in chunks and -1 not in chunks, chunks
        assert await eventually(lambda: stored(fake_jupyter, "big.bin") is None, 2)


@pytest.mark.parametrize("mode", list(MODES))
async def test_upload_whose_final_put_is_in_flight_is_awaited_and_completes(
    fake_jupyter, tmp_path, mode
):
    original = secrets.token_bytes(200 * 1024)
    source = tmp_path / "small.bin"
    source.write_bytes(original)
    async with scenario(fake_jupyter, {"final_put_delay": 1.0}):
        async with bridge_process(tmp_path, fake_jupyter.base_url, command="scp-server") as bridge:
            scp = await start_scp(bridge, mode, str(source), "scp@127.0.0.1:small.bin")
            assert await eventually(lambda: file_puts(fake_jupyter, "small.bin"))
            bridge.send(signal.SIGTERM)
            status, scp_stderr = await scp_status(scp)
            result = await bridge.exit()
        assert status == 0, scp_stderr
        assert_clean_exit(*result)
        assert stored(fake_jupyter, "small.bin") == original


async def test_aborted_upload_whose_delete_hangs_still_exits_within_the_bound(
    fake_jupyter, tmp_path
):
    source = tmp_path / "big.bin"
    source.write_bytes(secrets.token_bytes(4 * MIB))
    values = {"put_delay": 0.4, "hang_contents_delete": True}
    async with scenario(fake_jupyter, values):
        async with bridge_process(tmp_path, fake_jupyter.base_url, command="scp-server") as bridge:
            scp = await start_scp(bridge, "sftp", str(source), "scp@127.0.0.1:big.bin")
            assert await eventually(lambda: file_puts(fake_jupyter, "big.bin"))
            bridge.send(signal.SIGTERM)
            status, scp_stderr = await scp_status(scp)
            result = await bridge.exit()
        assert status != 0, scp_stderr
        assert_clean_exit(*result)


@pytest.mark.parametrize("command", SCP_COMMANDS)
@pytest.mark.parametrize("mode", list(MODES))
async def test_download_in_progress_at_the_signal_ends_the_client_and_keeps_the_file(
    fake_jupyter, tmp_path, mode, command
):
    original = secrets.token_bytes(2 * MIB)
    destination = tmp_path / "down.bin"
    values = {"download_delay": 0.05, "files": {"remote.bin": original}}
    async with scenario(fake_jupyter, values):
        async with bridge_process(tmp_path, fake_jupyter.base_url, command=command) as bridge:
            scp = await start_scp(bridge, mode, "scp@127.0.0.1:remote.bin", str(destination))
            assert await eventually(
                lambda: any(
                    event.method == "GET" and event.path.endswith("/files/remote.bin")
                    for event in events(fake_jupyter, "http")
                )
            )
            await asyncio.sleep(0.3)
            bridge.send(signal.SIGTERM)
            status, scp_stderr = await scp_status(scp)
            result = await bridge.exit()
        assert status != 0, scp_stderr
        assert_clean_exit(*result)
        assert stored(fake_jupyter, "remote.bin") == original
        modifying = [
            event
            for event in events(fake_jupyter, "http")
            if event.method in ("PUT", "DELETE") and "remote.bin" in event.path
        ]
        assert modifying == []


@pytest.mark.parametrize("command", SCP_COMMANDS)
async def test_idle_sftp_session_is_closed_at_once(fake_jupyter, tmp_path, command):
    asyncssh = pytest.importorskip("asyncssh")
    async with bridge_process(
        tmp_path, fake_jupyter.base_url, command=command, timeout=3
    ) as bridge:
        async with ssh_connect(asyncssh, bridge, username="scp") as connection:
            sftp = await asyncio.wait_for(connection.start_sftp_client(), WAIT)
            await asyncio.wait_for(sftp.listdir("."), WAIT)
            bridge.send(signal.SIGTERM)
            result = await bridge.exit(bound=1.5)
    assert_clean_exit(*result, bound=1.5)


async def test_exec_and_upload_are_stopped_together_within_one_bound(fake_jupyter, tmp_path):
    asyncssh = pytest.importorskip("asyncssh")
    source = tmp_path / "big.bin"
    source.write_bytes(secrets.token_bytes(4 * MIB))
    values = {
        "pty_shell": True,
        "hang_delete": True,
        "put_delay": 0.4,
        "hang_contents_delete": True,
    }
    async with scenario(fake_jupyter, values):
        async with bridge_process(
            tmp_path, fake_jupyter.base_url, command="ssh-server-scp"
        ) as bridge:
            async with ssh_connect(asyncssh, bridge) as connection:
                await connection.create_process("printf 'jt_%s\\n' busy; sleep 30")
                assert await eventually(
                    lambda: (
                        "jt_busy"
                        in "".join(event.message[1] for event in events(fake_jupyter, "wss_sent"))
                    )
                )
                scp = await start_scp(bridge, "sftp", str(source), "scp@127.0.0.1:big.bin")
                assert await eventually(lambda: file_puts(fake_jupyter, "big.bin"))
                bridge.send(signal.SIGTERM)
                status, _ = await scp_status(scp)
                result = await bridge.exit()
        assert status != 0
        # Each cleanup alone would take TIMEOUT; in sequence they would pass BOUND.
        assert result[1] < 2 * TIMEOUT
        assert_clean_exit(*result)
