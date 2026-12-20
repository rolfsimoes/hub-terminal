"""An SCP/SFTP upload cut by the client, without any stop of the listener.

When the client goes away in the middle of an upload (killed, network
drop), asyncssh's channel cleanup closes every handle still open. That
close is not the client's: the file was not fully sent, so it must be
deleted and never committed as complete (no final chunk `-1`, no
unchunked PUT). The listener keeps serving: a later upload of the same
name completes. Both OpenSSH scp modes: SFTP (default) and legacy `-O`.
"""

import asyncio
import json
import secrets
import shutil
import signal
import sys

import pytest

from tests.support.bridge import assert_clean_exit, bridge_process, events, eventually

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not sys.platform.startswith("linux"), reason="needs Linux"),
    pytest.mark.skipif(shutil.which("scp") is None, reason="OpenSSH scp not installed"),
    pytest.mark.timeout(20),
]

MODES = {"sftp": [], "legacy": ["-O"]}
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


def file_puts(fake_jupyter, name):
    """The `chunk` of every file PUT for `name`, in order (None: unchunked)."""
    chunks = []
    for event in events(fake_jupyter, "http"):
        if event.method == "PUT" and event.path.endswith("/api/contents/" + name):
            model = json.loads(event.body)
            if model.get("type") == "file":
                chunks.append(model.get("chunk"))
    return chunks


def stored(fake_jupyter, name):
    try:
        return fake_jupyter.file_bytes(name)
    except KeyError:
        return None


@pytest.mark.parametrize("mode", list(MODES))
async def test_an_upload_cut_by_the_client_is_deleted_and_never_committed(
    fake_jupyter, tmp_path, mode
):
    source = tmp_path / "big.bin"
    source.write_bytes(secrets.token_bytes(4 * MIB))
    fake_jupyter.reset({"put_delay": 0.4})
    try:
        async with bridge_process(tmp_path, fake_jupyter.base_url, command="scp-server") as bridge:
            scp = await start_scp(bridge, mode, str(source), "scp@127.0.0.1:big.bin")
            assert await eventually(lambda: file_puts(fake_jupyter, "big.bin"))
            scp.kill()
            await scp.wait()
            assert await eventually(lambda: stored(fake_jupyter, "big.bin") is None, 4)
            # Give a late final PUT the time it would take to arrive.
            await asyncio.sleep(1.0)
            chunks = file_puts(fake_jupyter, "big.bin")
            assert None not in chunks and -1 not in chunks, chunks
            assert stored(fake_jupyter, "big.bin") is None
            assert bridge.process.returncode is None
            bridge.send(signal.SIGTERM)
            result = await bridge.exit()
        assert_clean_exit(*result)
    finally:
        await asyncio.to_thread(fake_jupyter.reset)
        await asyncio.to_thread(fake_jupyter.wait_idle)


@pytest.mark.parametrize("mode", list(MODES))
async def test_the_listener_still_serves_after_an_upload_was_cut(fake_jupyter, tmp_path, mode):
    first = tmp_path / "first.bin"
    first.write_bytes(secrets.token_bytes(4 * MIB))
    original = secrets.token_bytes(300 * 1024)
    second = tmp_path / "second.bin"
    second.write_bytes(original)
    fake_jupyter.reset({"put_delay": 0.4})
    try:
        async with bridge_process(tmp_path, fake_jupyter.base_url, command="scp-server") as bridge:
            cut = await start_scp(bridge, mode, str(first), "scp@127.0.0.1:same.bin")
            assert await eventually(lambda: file_puts(fake_jupyter, "same.bin"))
            cut.kill()
            await cut.wait()
            assert await eventually(lambda: stored(fake_jupyter, "same.bin") is None, 4)
            await asyncio.sleep(1.0)
            again = await start_scp(bridge, mode, str(second), "scp@127.0.0.1:same.bin")
            status = await asyncio.wait_for(again.wait(), 10)
            stderr = (await again.stderr.read()).decode(errors="replace")
            assert status == 0, stderr
            assert stored(fake_jupyter, "same.bin") == original
            bridge.send(signal.SIGTERM)
            result = await bridge.exit()
        assert_clean_exit(*result)
    finally:
        await asyncio.to_thread(fake_jupyter.reset)
        await asyncio.to_thread(fake_jupyter.wait_idle)
