"""A rejected (non-sequential) SFTP write aborts the upload; the CLOSE commits nothing.

`sftp reput` and `put -a` open an existing file for writing without FXF_TRUNC and
write at offset = remote size. The bridge only streams from offset 0, so the
write fails. The upload is then aborted:

- the CLOSE that follows is answered with a failure (never FX_OK: the client
  must not think the file was saved) and sends no PUT and no DELETE of a file
  that was never touched, so an existing file stays as it was;
- when valid chunks were already PUT, the partial file is deleted as for any
  abort, and no final PUT is sent;
- the session ends with exit status 1.

Controls: a normal sequential upload still commits (status 0), and opening an
existing file with FXF_TRUNC and writing from 0 still replaces it.
Also, when the final PUT fails in SFTP mode the session exit status is 1.
"""

import asyncio

import pytest

from tests.unit.test_sftp_upload_errors import (
    FXP_CLOSE,
    FXP_HANDLE,
    FXP_OPEN,
    FXP_STATUS,
    FXP_WRITE,
    KIB,
    _Api,
    _connect,
    _partial_sftp_upload,
    _RawSftp,
    _string,
    _u32,
)

pytestmark = pytest.mark.unit

FXF_WRITE = 0x02
FXF_CREAT = 0x08
FXF_TRUNC = 0x10
ORIGINAL = b"k" * 1000


async def _open(sftp, path, flags):
    reply = await sftp.request(FXP_OPEN, _string(path) + _u32(flags) + _u32(0))
    assert reply[0] == FXP_HANDLE, reply
    return reply[9 : 9 + int.from_bytes(reply[5:9], "big")]


async def _write(sftp, handle, offset, data):
    body = _string(handle) + offset.to_bytes(8, "big") + _string(data)
    return await sftp.request(FXP_WRITE, body)


def _failed(reply):
    return reply[0] == FXP_STATUS and reply[5:9] != _u32(0)


async def _session(client):
    writer, reader, _stderr = await client.open_session(subsystem="sftp", encoding=None)
    sftp = _RawSftp(writer, reader)
    await sftp.init()
    return sftp


async def _finish(sftp):
    sftp.writer.write_eof()
    await asyncio.wait_for(sftp.writer.channel.wait_closed(), 5)
    await asyncio.sleep(0.2)
    return sftp.writer.channel.get_exit_status()


async def _append_to_existing():
    """Open keep.bin without TRUNC, write at its size, CLOSE: (api, write, close, status)."""
    api = _Api()
    api.files["keep.bin"] = ORIGINAL
    _asyncssh, client, server = await _connect(api)
    try:
        sftp = await _session(client)
        handle = await _open(sftp, b"keep.bin", FXF_WRITE)
        write = await _write(sftp, handle, 1000, b"more")
        close = await sftp.request(FXP_CLOSE, _string(handle))
        status = await _finish(sftp)
        return api, write, close, status
    finally:
        client.close()
        server.cancel()


async def test_an_append_write_to_an_existing_file_is_refused():
    _api, write, _close, _status = await _append_to_existing()
    assert _failed(write), write


async def test_the_close_after_a_refused_append_fails():
    """The CLOSE is answered with a failure: the client must not think the file was saved."""
    _api, _write_reply, close, _status = await _append_to_existing()
    assert _failed(close), close


async def test_a_refused_append_leaves_the_existing_file_untouched():
    api, _write_reply, _close, _status = await _append_to_existing()
    assert api.puts("keep.bin") == [], api.ops
    assert ("delete", "keep.bin") not in api.ops, api.ops
    assert api.files["keep.bin"] == ORIGINAL, api.ops


async def test_a_refused_append_ends_with_status_one():
    _api, _write_reply, _close, status = await _append_to_existing()
    assert status == 1, status


async def _wrong_offset_after_a_chunk():
    api = _Api()
    _asyncssh, client, server = await _connect(api)
    try:
        sftp, handle = await _partial_sftp_upload(client, 1536 * KIB)
        assert api.puts("part.bin") == [1], api.ops
        write = await _write(sftp, handle, 5, b"oops")
        close = await sftp.request(FXP_CLOSE, _string(handle))
        status = await _finish(sftp)
        return api, write, close, status
    finally:
        client.close()
        server.cancel()


async def test_a_refused_write_after_a_chunk_deletes_the_partial_file():
    api, write, _close, _status = await _wrong_offset_after_a_chunk()
    assert _failed(write), write
    assert api.puts("part.bin") == [1], api.ops
    assert "part.bin" not in api.files, api.ops
    assert ("delete", "part.bin") in api.ops, api.ops


async def test_the_close_after_a_refused_write_after_a_chunk_fails():
    _api, _write_reply, close, _status = await _wrong_offset_after_a_chunk()
    assert _failed(close), close


async def test_a_refused_write_after_a_chunk_ends_with_status_one():
    _api, _write_reply, _close, status = await _wrong_offset_after_a_chunk()
    assert status == 1, status


async def test_a_sequential_upload_of_a_new_file_still_commits_with_status_zero():
    api = _Api()
    _asyncssh, client, server = await _connect(api)
    try:
        sftp = await _session(client)
        handle = await _open(sftp, b"new.bin", FXF_WRITE | FXF_CREAT)
        for offset in (0, 4):
            reply = await _write(sftp, handle, offset, b"abcd")
            assert reply[5:9] == _u32(0), reply
        close = await sftp.request(FXP_CLOSE, _string(handle))
        status = await _finish(sftp)
    finally:
        client.close()
        server.cancel()
    assert close[5:9] == _u32(0), close
    assert api.files["new.bin"] == b"abcdabcd", api.ops
    assert status == 0, status


async def test_an_existing_file_opened_with_trunc_is_still_replaced():
    api = _Api()
    api.files["keep.bin"] = ORIGINAL
    _asyncssh, client, server = await _connect(api)
    try:
        sftp = await _session(client)
        handle = await _open(sftp, b"keep.bin", FXF_WRITE | FXF_CREAT | FXF_TRUNC)
        reply = await _write(sftp, handle, 0, b"new")
        assert reply[5:9] == _u32(0), reply
        close = await sftp.request(FXP_CLOSE, _string(handle))
        status = await _finish(sftp)
    finally:
        client.close()
        server.cancel()
    assert close[5:9] == _u32(0), close
    assert api.files["keep.bin"] == b"new", api.ops
    assert status == 0, status


async def test_sftp_a_failed_final_put_ends_with_status_one():
    api = _Api(fail_chunk=-1)
    _asyncssh, client, server = await _connect(api)
    try:
        sftp, handle = await _partial_sftp_upload(client, 1536 * KIB)
        close = await sftp.request(FXP_CLOSE, _string(handle))
        status = await _finish(sftp)
    finally:
        client.close()
        server.cancel()
    assert _failed(close), close
    assert api.puts("part.bin") == [1, -1], api.ops
    assert status == 1, status
