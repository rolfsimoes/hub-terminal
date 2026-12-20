"""A file that already existed stays as it was unless the client really replaces it.

- FXF_APPEND at open is refused (FX_OP_UNSUPPORTED): no PUT, no DELETE.
- Open without TRUNC, no write, CLOSE: nothing changes. Controls: a missing file
  opened with CREAT is created empty; an existing file opened with TRUNC becomes empty.
- When nothing was PUT, no abort path (malformed packet, EOF, server stop) sends a
  DELETE, so an existing file is intact and a new file is never created.
- The client's CLOSE of an upload aborted by a server stop gets an error status.
"""

import asyncio
import socket

import pytest
from hubclient import contents

from hubterm import sftp_bridge
from tests.unit.test_sftp_append import (
    FXF_CREAT,
    FXF_TRUNC,
    FXF_WRITE,
    ORIGINAL,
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
    MALFORMED,
    _Api,
    _connect,
    _RawSftp,
    _string,
    _u32,
)

pytestmark = pytest.mark.unit

FXF_APPEND = 0x04
FX_OP_UNSUPPORTED = 8


# --- 1. FXF_APPEND is refused ---


@pytest.mark.parametrize(
    "flags",
    [
        FXF_WRITE | FXF_APPEND,
        FXF_WRITE | FXF_APPEND | FXF_CREAT,
        FXF_WRITE | FXF_APPEND | FXF_TRUNC,
    ],
    ids=["write-append", "write-append-creat", "write-append-trunc"],
)
async def test_open_with_append_is_refused_and_the_file_is_untouched(flags):
    api = _Api()
    api.files["keep.bin"] = ORIGINAL
    _asyncssh, client, server = await _connect(api)
    try:
        sftp = await _session(client)
        reply = await sftp.request(FXP_OPEN, _string(b"keep.bin") + _u32(flags) + _u32(0))
        await _finish(sftp)
    finally:
        client.close()
        server.cancel()
    assert reply[0] == FXP_STATUS and reply[5:9] == _u32(FX_OP_UNSUPPORTED), reply
    assert api.ops == [], api.ops
    assert api.files["keep.bin"] == ORIGINAL


async def test_the_asyncssh_client_cannot_open_a_file_for_append():
    asyncssh = pytest.importorskip("asyncssh")
    api = _Api()
    api.files["keep.bin"] = ORIGINAL
    _asyncssh, client, server = await _connect(api)
    try:
        async with client.start_sftp_client() as sftp:
            with pytest.raises(asyncssh.SFTPError):
                async with sftp.open("keep.bin", "ab") as handle:
                    await handle.write(b"more")
    finally:
        client.close()
        server.cancel()
    assert api.ops == [], api.ops
    assert api.files["keep.bin"] == ORIGINAL


# --- 2. open without TRUNC, no write, CLOSE ---


async def _open_and_close(files, name, flags):
    api = _Api()
    api.files.update(files)
    _asyncssh, client, server = await _connect(api)
    try:
        sftp = await _session(client)
        handle = await _open(sftp, name, flags)
        close = await sftp.request(FXP_CLOSE, _string(handle))
        status = await _finish(sftp)
    finally:
        client.close()
        server.cancel()
    return api, close, status


@pytest.mark.parametrize("flags", [FXF_WRITE, FXF_WRITE | FXF_CREAT], ids=["write", "write-creat"])
async def test_close_without_a_write_or_trunc_leaves_an_existing_file_alone(flags):
    api, close, status = await _open_and_close({"keep.bin": ORIGINAL}, b"keep.bin", flags)
    assert close[0] == FXP_STATUS and close[5:9] == _u32(0), close
    assert api.ops == [], api.ops
    assert api.files["keep.bin"] == ORIGINAL
    assert status == 0, status


async def test_control_a_missing_file_opened_with_creat_and_closed_is_created_empty():
    api, close, status = await _open_and_close({}, b"new.bin", FXF_WRITE | FXF_CREAT)
    assert close[5:9] == _u32(0), close
    assert api.puts("new.bin") == [None], api.ops
    assert api.files["new.bin"] == b""
    assert status == 0, status


async def test_control_an_existing_file_opened_with_trunc_and_closed_becomes_empty():
    flags = FXF_WRITE | FXF_CREAT | FXF_TRUNC
    api, close, status = await _open_and_close({"keep.bin": ORIGINAL}, b"keep.bin", flags)
    assert close[5:9] == _u32(0), close
    assert api.files["keep.bin"] == b""
    assert status == 0, status


# --- 3. no DELETE when nothing was PUT, on every abort path ---


async def _cut(name, flags, written, how):
    """Open `name` with `flags`, write `written` bytes (if any), then cut the session."""
    api = _Api()
    api.files["keep.bin"] = ORIGINAL
    _asyncssh, client, server = await _connect(api)
    try:
        sftp = await _session(client)
        handle = await _open(sftp, name, flags)
        if written:
            reply = await _write(sftp, handle, 0, b"s" * written)
            assert reply[5:9] == _u32(0), reply
        if how == "eof":
            sftp.writer.write_eof()
        else:
            sftp.writer.write(MALFORMED[how])
        await asyncio.wait_for(sftp.writer.channel.wait_closed(), 5)
        await asyncio.sleep(0.2)
        return api, sftp.writer.channel.get_exit_status()
    finally:
        client.close()
        server.cancel()


CUTS = ["truncated-header", "oversized-length", "eof"]


@pytest.mark.parametrize("how", CUTS)
async def test_a_cut_after_open_without_trunc_leaves_the_existing_file_alone(how):
    api, status = await _cut(b"keep.bin", FXF_WRITE, 0, how)
    assert api.ops == [], api.ops
    assert api.files["keep.bin"] == ORIGINAL
    assert status == 1, status


@pytest.mark.parametrize("how", CUTS)
async def test_a_cut_after_a_small_write_with_trunc_leaves_the_existing_file_alone(how):
    flags = FXF_WRITE | FXF_CREAT | FXF_TRUNC
    api, status = await _cut(b"keep.bin", flags, 100, how)
    assert api.ops == [], api.ops
    assert api.files["keep.bin"] == ORIGINAL
    assert status == 1, status


@pytest.mark.parametrize("how", CUTS)
async def test_a_new_file_cut_before_its_first_chunk_is_not_created_or_deleted(how):
    flags = FXF_WRITE | FXF_CREAT | FXF_TRUNC
    api, status = await _cut(b"new.bin", flags, 100, how)
    assert api.ops == [], api.ops
    assert "new.bin" not in api.files
    assert status == 1, status


class _Channel:
    """The channel half the bridge uses, recording exit status and close."""

    def __init__(self):
        self.exits = []
        self.closed = False

    def get_subsystem(self):
        return "sftp"

    def exit(self, status):
        self.exits.append(status)

    def close(self):
        self.closed = True


@pytest.mark.parametrize("flags", [FXF_WRITE, FXF_WRITE | FXF_TRUNC], ids=["write", "write-trunc"])
async def test_a_stop_between_open_and_the_first_write_leaves_the_file_alone(flags):
    asyncssh = pytest.importorskip("asyncssh")
    api = _Api()
    api.files["keep.bin"] = ORIGINAL
    scp = sftp_bridge._ScpService()
    channel = _Channel()
    server = sftp_bridge.server_class(asyncssh)(channel, api, scp)
    await server.open(b"keep.bin", flags, None)
    await asyncio.wait_for(scp.stop(), 5)
    assert api.ops == [], api.ops
    assert api.files["keep.bin"] == ORIGINAL
    assert server._status == 1
    assert channel.closed


# --- 4. the CLOSE of an upload aborted by a stop fails in SFTP mode ---


class _SlowDeleteApi(_Api):
    """A DELETE that waits for `gate`, so a stop stays in progress."""

    def __init__(self):
        super().__init__()
        self.gate = asyncio.Event()
        self.delete_started = asyncio.Event()

    async def delete(self, path):
        self.delete_started.set()
        await self.gate.wait()
        await super().delete(path)


async def test_the_clients_close_of_an_upload_aborted_by_a_stop_fails():
    asyncssh = pytest.importorskip("asyncssh")
    api = _SlowDeleteApi()
    scp = sftp_bridge._ScpService()
    server_cls = sftp_bridge.server_class(asyncssh)
    server_sock, client_sock = socket.socketpair()

    class Server(asyncssh.SSHServer):
        def begin_auth(self, username):
            return False

    server_task = asyncio.ensure_future(
        asyncssh.run_server(
            server_sock,
            server_factory=Server,
            server_host_keys=[asyncssh.generate_private_key("ssh-ed25519")],
            sftp_factory=lambda chan: server_cls(chan, api, scp),
            allow_scp=True,
        )
    )
    client = await asyncssh.run_client(
        client_sock,
        host="127.0.0.1",
        known_hosts=None,
        username="u",
        client_keys=None,
        agent_path=None,
    )
    stopping = None
    try:
        writer, reader, _stderr = await client.open_session(subsystem="sftp", encoding=None)
        sftp = _RawSftp(writer, reader)
        await sftp.init()
        handle = await sftp.open_upload(b"part.bin")
        block = b"x" * (256 * KIB)
        for index in range(6):  # 1.5 MiB: the first chunk is PUT
            await sftp.write(handle, index * len(block), block)
        assert api.puts("part.bin") == [1], api.ops
        stopping = asyncio.ensure_future(scp.stop())
        await asyncio.wait_for(api.delete_started.wait(), 5)
        # The stop is waiting for the DELETE; the client's CLOSE arrives now and
        # is answered without waiting for it.
        close = await sftp.request(FXP_CLOSE, _string(handle))
        assert close[0] == FXP_STATUS and close[5:9] != _u32(0), close
    finally:
        api.gate.set()
        if stopping is not None:
            await asyncio.wait_for(stopping, 5)
        client.close()
        server_task.cancel()
    assert api.puts("part.bin") == [1], api.ops
    assert "part.bin" not in api.files


async def test_aborting_an_upload_with_nothing_put_sends_no_delete():
    """Control: aborting an upload with nothing PUT sends nothing and does not raise."""
    api = _Api(fail_delete=True)
    upload = contents.StreamingUpload(api, "keep.bin")
    await upload.write(0, b"x" * 10)
    await upload.abort()
    assert api.ops == [], api.ops
