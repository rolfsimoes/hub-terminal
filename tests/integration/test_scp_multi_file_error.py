"""Legacy `scp -O` with several files: a failed final PUT must not desync the stream.

In the legacy SCP protocol the source sends, for each file, a `C` line, the data,
then one status byte (`\\0`); the sink answers with its own status. asyncssh's sink
(`_SCPSink._recv_file`, asyncssh 2.24) closes the file in a `finally` and only
then reads that status byte. When the bridge's `close` raises (the final PUT of
the file failed) the status byte is never read: the sink sends the error, then
reads the next request line with a stray `\\0` in front ("Unknown request"). The
next `C` line is refused, and an `E` (end of directory) is lost, so the sink
stays one directory too deep and the files after it land under the wrong path.

OpenSSH `scp -O` goes on after an error on one file. The protocol allows two
clean outcomes, and either passes: the session goes on in step (the next file is
stored complete under its own path), or it stops at the failed file with an
error. Never a file under the wrong path, never a hang. In both, the failed file
is not stored and scp exits non-zero.

The bridge runs as a real subprocess; the fake Jupyter answers HTTP 500 to the
final PUT of one file only (scenario `fail_final_put`).
"""

import asyncio
import secrets
import shutil
import signal
import sys

import pytest

from tests.integration.test_scp_disconnect import stored
from tests.support.bridge import assert_clean_exit, bridge_process

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not sys.platform.startswith("linux"), reason="needs Linux"),
    pytest.mark.skipif(shutil.which("scp") is None, reason="OpenSSH scp not installed"),
    pytest.mark.timeout(20),
]

KIB = 1024


async def _legacy_upload(fake_jupyter, tmp_path, sources, failing):
    """Run `scp -O -r <sources> dest` with the final PUT of `failing` refused.

    Returns (scp exit status, scp stderr). A hang fails the test (10 s).
    """
    fake_jupyter.reset({"directories": ["dest"], "fail_final_put": failing})
    async with bridge_process(tmp_path, fake_jupyter.base_url, command="scp-server") as bridge:
        scp = await asyncio.create_subprocess_exec(
            *_scp_command(bridge, sources, "scp@127.0.0.1:dest"),
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
        )
        status = await asyncio.wait_for(scp.wait(), 10)
        stderr = (await scp.stderr.read()).decode(errors="replace")
        # Give a late PUT the time it would take to arrive.
        await asyncio.sleep(0.5)
        bridge.send(signal.SIGTERM)
        result = await bridge.exit()
    assert_clean_exit(*result)
    return status, stderr


def _scp_command(bridge, sources, destination):
    return [
        "scp",
        "-O",
        "-r",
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
        *sources,
        destination,
    ]


def _all_files(fake_jupyter):
    return {path: fake_jupyter.file_bytes(path) for path in fake_jupyter.file_paths()}


async def test_legacy_multi_file_after_a_failed_final_put_stays_in_step(fake_jupyter, tmp_path):
    first = tmp_path / "a.bin"
    first.write_bytes(secrets.token_bytes(1536 * KIB))
    second = tmp_path / "b.bin"
    original = secrets.token_bytes(200 * KIB)
    second.write_bytes(original)
    try:
        status, stderr = await _legacy_upload(
            fake_jupyter, tmp_path, [str(first), str(second)], ["dest/a.bin"]
        )
        files = _all_files(fake_jupyter)
        assert status != 0, stderr
        assert stored(fake_jupyter, "dest/a.bin") is None, sorted(files)
        # b.bin is either stored whole under its own name or not sent at all.
        assert set(files) <= {"dest/b.bin"}, sorted(files)
        assert files.get("dest/b.bin", original) == original
        # The sink must not read b.bin's request with a's status byte in front.
        assert "Unknown request" not in stderr, stderr
    finally:
        await asyncio.to_thread(fake_jupyter.reset)
        await asyncio.to_thread(fake_jupyter.wait_idle)


async def test_legacy_recursive_after_a_failed_final_put_keeps_every_file_in_place(
    fake_jupyter, tmp_path
):
    # Sources in argument order: directory sub/ (one file, whose final PUT fails),
    # then z.bin at the top. A lost `E` would put z.bin under dest/sub/.
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "a.bin").write_bytes(secrets.token_bytes(1536 * KIB))
    last = tmp_path / "z.bin"
    original = secrets.token_bytes(200 * KIB)
    last.write_bytes(original)
    try:
        status, stderr = await _legacy_upload(
            fake_jupyter, tmp_path, [str(sub), str(last)], ["dest/sub/a.bin"]
        )
        files = _all_files(fake_jupyter)
        assert status != 0, stderr
        assert stored(fake_jupyter, "dest/sub/a.bin") is None, sorted(files)
        assert "dest/sub/z.bin" not in files, sorted(files)
        assert set(files) <= {"dest/z.bin"}, sorted(files)
        assert files.get("dest/z.bin", original) == original
    finally:
        await asyncio.to_thread(fake_jupyter.reset)
        await asyncio.to_thread(fake_jupyter.wait_idle)
