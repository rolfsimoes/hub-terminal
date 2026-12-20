"""In-place writes are refused, and a write open without CREAT never creates a file.

- A write open without FXF_TRUNC on an existing non-empty file (sshfs `dd conv=notrunc`,
  `rsync --inplace`) is refused at the first write with FX_OP_UNSUPPORTED: no PUT, no
  DELETE, the CLOSE fails, the session ends with status 1 and the file stays as it was.
  This also holds when the client writes more than 1 MiB.
- Controls: the same open on an existing empty file, or on a missing file with CREAT,
  uploads normally; an open with TRUNC sends no stat request and replaces the file.
- A write open without FXF_CREAT on a missing file is answered with FX_NO_SUCH_FILE: no
  PUT, nothing created. With CREAT the file is created.
"""

import pytest

from tests.unit.test_sftp_append import (
    FXF_CREAT,
    FXF_TRUNC,
    FXF_WRITE,
    ORIGINAL,
    _failed,
    _finish,
    _open,
    _session,
    _write,
)
from tests.unit.test_sftp_upload_errors import (
    FXP_CLOSE,
    FXP_OPEN,
    FXP_STATUS,
    KIB,
    _Api,
    _connect,
    _string,
    _u32,
)

pytestmark = pytest.mark.unit

FX_NO_SUCH_FILE = 2
FX_OP_UNSUPPORTED = 8


class _StatApi(_Api):
    """The `_Api` fake that also records the stat requests."""

    def __init__(self):
        super().__init__()
        self.stats = []

    async def stat(self, path):
        self.stats.append(path)
        return await super().stat(path)


async def _upload(files, name, flags, writes):
    """Open `name`, write each (offset, data), CLOSE: (api, write replies, close, status)."""
    api = _StatApi()
    api.files.update(files)
    _asyncssh, client, server = await _connect(api)
    try:
        sftp = await _session(client)
        handle = await _open(sftp, name, flags)
        replies = [await _write(sftp, handle, offset, data) for offset, data in writes]
        close = await sftp.request(FXP_CLOSE, _string(handle))
        status = await _finish(sftp)
        return api, replies, close, status
    finally:
        client.close()
        server.cancel()


def _status_is(reply, code):
    return reply[0] == FXP_STATUS and reply[5:9] == _u32(code)


# --- (a) in-place writes are refused ---

IN_PLACE_FLAGS = [FXF_WRITE, FXF_WRITE | FXF_CREAT]
IN_PLACE_IDS = ["write", "write-creat"]


@pytest.mark.parametrize("flags", IN_PLACE_FLAGS, ids=IN_PLACE_IDS)
@pytest.mark.parametrize("offset", [0, 10])
async def test_an_in_place_write_is_refused_and_the_file_stays_as_it_was(flags, offset):
    api, replies, close, status = await _upload(
        {"keep.bin": ORIGINAL}, b"keep.bin", flags, [(offset, b"new")]
    )
    assert _status_is(replies[0], FX_OP_UNSUPPORTED), replies[0]
    assert _failed(close), close
    assert api.ops == [], api.ops
    assert api.files["keep.bin"] == ORIGINAL
    assert status == 1, status


@pytest.mark.parametrize("flags", IN_PLACE_FLAGS, ids=IN_PLACE_IDS)
async def test_an_in_place_write_of_more_than_one_mib_puts_no_chunk(flags):
    block = b"x" * (256 * KIB)
    writes = [(index * len(block), block) for index in range(6)]  # 1.5 MiB
    api, replies, close, status = await _upload({"keep.bin": ORIGINAL}, b"keep.bin", flags, writes)
    assert _status_is(replies[0], FX_OP_UNSUPPORTED), replies[0]
    assert api.puts("keep.bin") == [], api.ops
    assert ("delete", "keep.bin") not in api.ops, api.ops
    assert _failed(close), close
    assert api.files["keep.bin"] == ORIGINAL
    assert status == 1, status


# --- controls for (a) ---


@pytest.mark.parametrize("flags", IN_PLACE_FLAGS, ids=IN_PLACE_IDS)
async def test_control_an_existing_empty_file_opened_without_trunc_uploads_normally(flags):
    api, replies, close, status = await _upload(
        {"empty.bin": b""}, b"empty.bin", flags, [(0, b"abcd"), (4, b"efgh")]
    )
    assert all(reply[5:9] == _u32(0) for reply in replies), replies
    assert close[5:9] == _u32(0), close
    assert api.files["empty.bin"] == b"abcdefgh", api.ops
    assert status == 0, status


async def test_control_a_missing_file_opened_with_creat_without_trunc_uploads_normally():
    api, replies, close, status = await _upload(
        {}, b"new.bin", FXF_WRITE | FXF_CREAT, [(0, b"abcd"), (4, b"efgh")]
    )
    assert all(reply[5:9] == _u32(0) for reply in replies), replies
    assert close[5:9] == _u32(0), close
    assert api.files["new.bin"] == b"abcdefgh", api.ops
    assert status == 0, status


async def test_control_an_open_with_trunc_sends_no_stat_and_replaces_the_file():
    flags = FXF_WRITE | FXF_CREAT | FXF_TRUNC
    api, replies, close, status = await _upload(
        {"keep.bin": ORIGINAL}, b"keep.bin", flags, [(0, b"new")]
    )
    assert replies[0][5:9] == _u32(0), replies
    assert close[5:9] == _u32(0), close
    assert api.stats == [], api.stats
    assert api.files["keep.bin"] == b"new", api.ops
    assert status == 0, status


# --- (b) open without CREAT ---


@pytest.mark.parametrize("flags", [FXF_WRITE, FXF_WRITE | FXF_TRUNC], ids=["write", "write-trunc"])
async def test_a_write_open_without_creat_on_a_missing_file_is_refused(flags):
    api = _StatApi()
    _asyncssh, client, server = await _connect(api)
    try:
        sftp = await _session(client)
        reply = await sftp.request(FXP_OPEN, _string(b"new.bin") + _u32(flags) + _u32(0))
        await _finish(sftp)
    finally:
        client.close()
        server.cancel()
    assert _status_is(reply, FX_NO_SUCH_FILE), reply
    assert api.ops == [], api.ops
    assert "new.bin" not in api.files


async def test_a_write_open_with_creat_on_a_missing_file_creates_it():
    api, replies, close, status = await _upload(
        {}, b"new.bin", FXF_WRITE | FXF_CREAT | FXF_TRUNC, [(0, b"abcd")]
    )
    assert replies[0][5:9] == _u32(0), replies
    assert close[5:9] == _u32(0), close
    assert api.files["new.bin"] == b"abcd", api.ops
    assert status == 0, status


async def test_a_write_open_without_creat_on_an_existing_file_with_trunc_replaces_it():
    api, replies, close, status = await _upload(
        {"keep.bin": ORIGINAL}, b"keep.bin", FXF_WRITE | FXF_TRUNC, [(0, b"new")]
    )
    assert replies[0][5:9] == _u32(0), replies
    assert close[5:9] == _u32(0), close
    assert api.files["keep.bin"] == b"new", api.ops
    assert status == 0, status
