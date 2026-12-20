"""An SCP/SFTP upload whose chunk PUT fails is never committed.

The bridge runs as a real subprocess; the client is OpenSSH `scp`, in SFTP
mode (the default) and in legacy mode (`-O`). The fake Jupyter answers HTTP
500 to chunk 2. From then on no PUT is sent for that file (no final chunk
`-1`), the partial file is removed, and scp exits non-zero.
"""

import asyncio
import secrets
import shutil
import signal
import sys

import pytest

from tests.integration.test_scp_disconnect import MODES, file_puts, start_scp, stored
from tests.support.bridge import assert_clean_exit, bridge_process

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not sys.platform.startswith("linux"), reason="needs Linux"),
    pytest.mark.skipif(shutil.which("scp") is None, reason="OpenSSH scp not installed"),
    pytest.mark.timeout(20),
]

MIB = 1024 * 1024


@pytest.mark.parametrize("mode", list(MODES))
async def test_an_upload_whose_chunk_put_fails_is_removed_and_never_finished(
    fake_jupyter, tmp_path, mode
):
    source = tmp_path / "big.bin"
    source.write_bytes(secrets.token_bytes(4 * MIB))
    fake_jupyter.reset({"fail_put_chunk": 2})
    try:
        async with bridge_process(tmp_path, fake_jupyter.base_url, command="scp-server") as bridge:
            scp = await start_scp(bridge, mode, str(source), "scp@127.0.0.1:big.bin")
            status = await asyncio.wait_for(scp.wait(), 10)
            stderr = (await scp.stderr.read()).decode(errors="replace")
            # Give a late PUT the time it would take to arrive.
            await asyncio.sleep(0.5)
            chunks = file_puts(fake_jupyter, "big.bin")
            assert chunks == [1, 2], chunks
            assert stored(fake_jupyter, "big.bin") is None
            assert status != 0, stderr
            bridge.send(signal.SIGTERM)
            result = await bridge.exit()
        assert_clean_exit(*result)
    finally:
        await asyncio.to_thread(fake_jupyter.reset)
        await asyncio.to_thread(fake_jupyter.wait_idle)
