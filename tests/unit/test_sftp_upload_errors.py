"""Uploads that end in an error are never committed as complete files.

A real asyncssh server (the bridge's `JupyterSFTPServer`, `allow_scp`) and a
real asyncssh client talk over a socketpair; the Jupyter contents API is an
in-memory double that records every PUT and DELETE.

- A malformed SFTP packet in the middle of an upload makes asyncssh end the
  session through its error path, which closes every open handle. That close
  is not the client's: the upload is aborted, the partial file deleted, no
  final chunk (`-1`, or an unchunked PUT) is sent, and the exit status is
  non-zero.
- In legacy SCP (asyncssh's scp sink over `sftp_factory`), once a write fails
  no further PUT is sent for that file, the partial file is removed and the
  client sees the failure.
- A well-formed upload still commits (control).
- A failed DELETE of an aborted upload is not silent: the bridge logs a warning
  and never the "deleted" line. `StreamingUpload.abort` reports it by raising
  `ContentsError`, and sends at most one DELETE.
- The malformed-packet fix relies on asyncssh's private
  `SFTPServerHandler._cleanup`; a guard test pins it, and building the server
  class without it fails loudly (`RuntimeError` naming `_cleanup`), also when
  the handler only inherits the base `SFTPHandler._cleanup`.
- A failed final PUT followed by a failed DELETE logs a warning too.
- A client that pipelines FXP_CLOSE and EOF (or channel close) without waiting
  for the CLOSE reply gets its complete upload committed; EOF without a CLOSE
  is still a cut.
"""

import asyncio
import logging
import socket
import types

import pytest
from hubclient import contents

from hubterm.sftp_bridge import server_class

pytestmark = pytest.mark.unit

KIB = 1024
MIB = 1024 * KIB
FINAL = (None, -1)

FXP_INIT = 1
FXP_OPEN = 3
FXP_CLOSE = 4
FXP_WRITE = 6
FXP_STATUS = 101
FXP_HANDLE = 102


class _Api:
    """In-memory contents API: `ops` lists ("put", path, chunk) and ("delete", path)."""

    def __init__(self, fail_chunk=None, fail_delete=False):
        self.files = {}
        self.ops = []
        self.fail_chunk = fail_chunk
        self.fail_delete = fail_delete

    async def stat(self, path):
        if path == "":
            return {"type": "directory", "name": ""}
        if path in self.files:
            return {"type": "file", "name": path, "size": len(self.files[path])}
        return None

    async def put_chunk(self, path, piece, chunk):
        self.ops.append(("put", path, chunk))
        if chunk is not None and chunk == self.fail_chunk:
            raise contents.ContentsError(500, "PUT /api/contents returned HTTP 500")
        if chunk is None or chunk == 1:
            self.files[path] = bytes(piece)
        else:
            self.files[path] = self.files.get(path, b"") + bytes(piece)

    async def delete(self, path):
        self.ops.append(("delete", path))
        if self.fail_delete:
            raise contents.ContentsError(500, "DELETE /api/contents returned HTTP 500")
        if path not in self.files:
            raise contents.ContentsError(404, "no such file")
        del self.files[path]

    def puts(self, path):
        return [op[2] for op in self.ops if op[0] == "put" and op[1] == path]


async def _connect(api):
    """A bridge SFTP/SCP server on a socketpair; returns (asyncssh, client, server_task)."""
    asyncssh = pytest.importorskip("asyncssh")
    server_cls = server_class(asyncssh)
    server_sock, client_sock = socket.socketpair()

    class Server(asyncssh.SSHServer):
        def begin_auth(self, username):
            return False

    server_task = asyncio.ensure_future(
        asyncssh.run_server(
            server_sock,
            server_factory=Server,
            server_host_keys=[asyncssh.generate_private_key("ssh-ed25519")],
            sftp_factory=lambda chan: server_cls(chan, api),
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
    return asyncssh, client, server_task


def _u32(value):
    return value.to_bytes(4, "big")


def _string(data):
    return _u32(len(data)) + data


def _packet(payload):
    return _u32(len(payload)) + payload


class _RawSftp:
    """SFTP v3 spoken by hand, so the test can send a malformed packet."""

    def __init__(self, writer, reader):
        self.writer = writer
        self.reader = reader
        self.next_id = 0

    async def recv(self):
        length = int.from_bytes(await self.reader.readexactly(4), "big")
        return await self.reader.readexactly(length)

    async def request(self, pkttype, body):
        self.next_id += 1
        self.writer.write(_packet(bytes([pkttype]) + _u32(self.next_id) + body))
        return await asyncio.wait_for(self.recv(), 5)

    async def init(self):
        self.writer.write(_packet(bytes([FXP_INIT]) + _u32(3)))
        await asyncio.wait_for(self.recv(), 5)

    async def open_upload(self, path):
        flags = 0x02 | 0x08 | 0x10  # FXF_WRITE | FXF_CREAT | FXF_TRUNC
        reply = await self.request(FXP_OPEN, _string(path) + _u32(flags) + _u32(0))
        assert reply[0] == FXP_HANDLE, reply
        return reply[9 : 9 + int.from_bytes(reply[5:9], "big")]

    async def write(self, handle, offset, data):
        body = _string(handle) + offset.to_bytes(8, "big") + _string(data)
        reply = await self.request(FXP_WRITE, body)
        assert reply[0] == FXP_STATUS and reply[5:9] == _u32(0), reply

    async def close(self, handle):
        reply = await self.request(FXP_CLOSE, _string(handle))
        assert reply[0] == FXP_STATUS and reply[5:9] == _u32(0), reply


async def _partial_sftp_upload(client, size):
    """Open an SFTP session, upload `size` bytes of part.bin without closing it."""
    writer, reader, _stderr = await client.open_session(subsystem="sftp", encoding=None)
    sftp = _RawSftp(writer, reader)
    await sftp.init()
    handle = await sftp.open_upload(b"part.bin")
    block = b"x" * (256 * KIB)
    offset = 0
    while offset < size:
        await sftp.write(handle, offset, block)
        offset += len(block)
    return sftp, handle


# Malformed packets that end the session in asyncssh's recv_packets:
# a packet too short for its request id (PacketDecodeError), and a length
# over MAX_SFTP_PACKET_LEN (SFTPBadMessage).
MALFORMED = {
    "truncated-header": _packet(bytes([FXP_WRITE])),
    "oversized-length": _u32(0x7FFFFFFF),
}


async def _malformed_mid_upload(kind, api=None):
    api = api or _Api()
    _asyncssh, client, server = await _connect(api)
    try:
        sftp, _handle = await _partial_sftp_upload(client, 1536 * KIB)
        assert api.puts("part.bin") == [1], api.ops
        sftp.writer.write(MALFORMED[kind])
        await asyncio.wait_for(sftp.writer.channel.wait_closed(), 5)
        # Let a cleanup still running reach the contents API.
        await asyncio.sleep(0.2)
        return api, sftp.writer.channel.get_exit_status()
    finally:
        client.close()
        server.cancel()


@pytest.mark.parametrize("kind", list(MALFORMED))
async def test_a_malformed_packet_mid_upload_deletes_the_partial_file(kind):
    api, _status = await _malformed_mid_upload(kind)
    puts = api.puts("part.bin")
    assert not any(chunk in FINAL for chunk in puts), api.ops
    assert "part.bin" not in api.files, api.ops
    assert ("delete", "part.bin") in api.ops, api.ops


@pytest.mark.parametrize("kind", list(MALFORMED))
async def test_a_malformed_packet_mid_upload_ends_with_a_nonzero_status(kind):
    _api, status = await _malformed_mid_upload(kind)
    assert status not in (None, 0), status


async def test_a_well_formed_sftp_upload_still_commits():
    api = _Api()
    _asyncssh, client, server = await _connect(api)
    try:
        sftp, handle = await _partial_sftp_upload(client, 1536 * KIB)
        await sftp.close(handle)
        assert api.puts("part.bin") == [1, -1], api.ops
        assert api.files["part.bin"] == b"x" * (1536 * KIB)
    finally:
        client.close()
        server.cancel()


async def _legacy_scp(api, tmp_path, size):
    asyncssh, client, server = await _connect(api)
    source = tmp_path / "big.bin"
    source.write_bytes(b"y" * size)
    try:
        error = None
        try:
            await asyncio.wait_for(asyncssh.scp(str(source), (client, "big.bin")), 5)
        except (OSError, asyncssh.SFTPError) as exc:
            error = exc
        await asyncio.sleep(0.2)
        return error
    finally:
        client.close()
        server.cancel()


async def test_legacy_scp_sends_no_put_after_a_failed_write(tmp_path):
    api = _Api(fail_chunk=2)
    error = await _legacy_scp(api, tmp_path, 3 * MIB)
    puts = api.puts("big.bin")
    assert puts == [1, 2], api.ops
    assert error is not None


async def test_legacy_scp_leaves_no_file_after_a_failed_write(tmp_path):
    api = _Api(fail_chunk=2)
    error = await _legacy_scp(api, tmp_path, 3 * MIB)
    assert "big.bin" not in api.files, api.ops
    assert error is not None


async def test_legacy_scp_upload_without_errors_still_commits(tmp_path):
    api = _Api()
    error = await _legacy_scp(api, tmp_path, 3 * MIB)
    assert error is None
    assert api.puts("big.bin") == [1, 2, -1], api.ops
    assert api.files["big.bin"] == b"y" * (3 * MIB)


# A failed DELETE of an aborted upload is reported, not swallowed.


def _delete_logs(caplog):
    """(warnings about a failed delete, "not saved" info lines) from the bridge."""
    records = [r for r in caplog.records if r.name.startswith("hubterm")]
    warnings = [
        r.getMessage()
        for r in records
        if r.levelno == logging.WARNING and "delet" in r.getMessage().lower()
    ]
    deleted = [r.getMessage() for r in records if r.getMessage().endswith("not saved")]
    return warnings, deleted


@pytest.mark.parametrize("kind", list(MALFORMED))
async def test_a_failed_delete_after_a_cut_upload_logs_a_warning(kind, caplog):
    caplog.set_level(logging.INFO)
    api = _Api(fail_delete=True)
    await _malformed_mid_upload(kind, api)
    warnings, deleted = _delete_logs(caplog)
    assert ("delete", "part.bin") in api.ops, api.ops
    assert warnings, [r.getMessage() for r in caplog.records]
    assert deleted == [], deleted


async def test_a_successful_delete_after_a_cut_upload_logs_not_saved(caplog):
    caplog.set_level(logging.INFO)
    api = _Api()
    await _malformed_mid_upload("truncated-header", api)
    warnings, deleted = _delete_logs(caplog)
    assert len(deleted) == 1, [r.getMessage() for r in caplog.records]
    assert warnings == [], warnings


async def test_a_cut_before_the_first_put_logs_not_saved_and_not_deleted(caplog):
    caplog.set_level(logging.INFO)
    api = _Api()
    _asyncssh, client, server = await _connect(api)
    try:
        sftp, _handle = await _partial_sftp_upload(client, 100 * KIB)
        sftp.writer.write(MALFORMED["truncated-header"])
        await asyncio.wait_for(sftp.writer.channel.wait_closed(), 5)
        await asyncio.sleep(0.2)
    finally:
        client.close()
        server.cancel()
    records = [r.getMessage() for r in caplog.records if r.name.startswith("hubterm")]
    _warnings, not_saved = _delete_logs(caplog)
    assert api.ops == [], api.ops
    assert len(not_saved) == 1, records
    assert not [line for line in records if line.endswith("deleted")], records


async def test_a_failed_put_then_a_failed_delete_logs_a_warning(tmp_path, caplog):
    caplog.set_level(logging.INFO)
    api = _Api(fail_chunk=2, fail_delete=True)
    error = await _legacy_scp(api, tmp_path, 3 * MIB)
    warnings, deleted = _delete_logs(caplog)
    assert error is not None
    assert api.puts("big.bin") == [1, 2], api.ops
    assert warnings, [r.getMessage() for r in caplog.records]
    assert deleted == [], deleted


async def test_abort_reports_a_failed_delete_by_raising_contents_error():
    """Contract: `StreamingUpload.abort()` raises `ContentsError` when the DELETE fails."""
    api = _Api(fail_delete=True)
    upload = contents.StreamingUpload(api, "part.bin")
    # A chunk is PUT first: with nothing PUT there is nothing to delete.
    await upload.write(0, b"x" * (contents.CHUNK_SIZE + 1))
    with pytest.raises(contents.ContentsError):
        await upload.abort()
    assert api.ops == [("put", "part.bin", 1), ("delete", "part.bin")], api.ops


async def test_abort_sends_at_most_one_delete_after_a_failed_put_and_delete():
    api = _Api(fail_chunk=1, fail_delete=True)
    upload = contents.StreamingUpload(api, "part.bin")
    with pytest.raises(contents.ContentsError):
        await upload.write(0, b"x" * (contents.CHUNK_SIZE + 1))
    try:
        await upload.abort()
    except contents.ContentsError:
        pass
    assert api.ops.count(("delete", "part.bin")) == 1, api.ops


# The malformed-packet fix depends on asyncssh's private SFTPServerHandler._cleanup.


def test_asyncssh_still_has_the_private_sftp_handler_cleanup():
    asyncssh = pytest.importorskip("asyncssh")
    cleanup = getattr(asyncssh.sftp.SFTPServerHandler, "_cleanup", None)
    assert cleanup is not None, "asyncssh renamed SFTPServerHandler._cleanup: fix sftp_bridge"
    assert asyncio.iscoroutinefunction(cleanup)


def test_building_the_server_class_without_the_handler_cleanup_fails_loudly():
    handler = type("SFTPServerHandler", (), {})
    fake = types.SimpleNamespace(
        SFTPServer=object,
        sftp=types.SimpleNamespace(SFTPServerHandler=handler),
    )
    with pytest.raises(RuntimeError, match="_cleanup"):
        server_class(fake)


# Follow-up: the guard accepts only a `_cleanup` that SFTPServerHandler defines itself.
# The base SFTPHandler._cleanup never awaits `close`, so its code object would never match.


async def _base_cleanup(self, exc):
    return None


def test_asyncssh_sftp_server_handler_defines_its_own_cleanup():
    asyncssh = pytest.importorskip("asyncssh")
    handler = asyncssh.sftp.SFTPServerHandler
    assert "_cleanup" in vars(handler), "asyncssh moved SFTPServerHandler._cleanup: fix sftp_bridge"
    assert asyncio.iscoroutinefunction(vars(handler)["_cleanup"])


def test_building_the_server_class_with_an_inherited_handler_cleanup_fails_loudly():
    base = type("SFTPHandler", (), {"_cleanup": _base_cleanup})
    handler = type("SFTPServerHandler", (base,), {})
    fake = types.SimpleNamespace(
        SFTPServer=object,
        sftp=types.SimpleNamespace(SFTPServerHandler=handler),
    )
    with pytest.raises(RuntimeError, match="_cleanup"):
        server_class(fake)


def test_building_the_server_class_with_its_own_handler_cleanup_succeeds():
    """Control: a handler that defines `_cleanup` itself is accepted."""
    base = type("SFTPHandler", (), {"_cleanup": _base_cleanup})
    handler = type("SFTPServerHandler", (base,), {"_cleanup": _base_cleanup})
    fake = types.SimpleNamespace(
        SFTPServer=object,
        sftp=types.SimpleNamespace(SFTPServerHandler=handler),
    )
    assert server_class(fake) is not None


# Follow-up: the final PUT fails and the DELETE that follows fails too.
# The client is told about the PUT, and the failed delete is logged as a warning.


async def test_sftp_a_failed_final_put_then_a_failed_delete_logs_a_warning(caplog):
    caplog.set_level(logging.INFO)
    api = _Api(fail_chunk=-1, fail_delete=True)
    _asyncssh, client, server = await _connect(api)
    try:
        sftp, handle = await _partial_sftp_upload(client, 1536 * KIB)
        reply = await sftp.request(FXP_CLOSE, _string(handle))
        await asyncio.sleep(0.2)
    finally:
        client.close()
        server.cancel()
    warnings, deleted = _delete_logs(caplog)
    assert reply[0] == FXP_STATUS and reply[5:9] != _u32(0), reply
    assert api.puts("part.bin") == [1, -1], api.ops
    assert api.ops.count(("delete", "part.bin")) <= 1, api.ops
    assert warnings, [r.getMessage() for r in caplog.records]
    assert deleted == [], deleted


async def test_legacy_scp_a_failed_final_put_then_a_failed_delete_logs_a_warning(tmp_path, caplog):
    caplog.set_level(logging.INFO)
    api = _Api(fail_chunk=-1, fail_delete=True)
    error = await _legacy_scp(api, tmp_path, 3 * MIB)
    warnings, deleted = _delete_logs(caplog)
    assert error is not None
    assert api.puts("big.bin") == [1, 2, -1], api.ops
    assert api.ops.count(("delete", "big.bin")) <= 1, api.ops
    assert warnings, [r.getMessage() for r in caplog.records]
    assert deleted == [], deleted


# Follow-up: a client may pipeline FXP_CLOSE and EOF (or channel close) without
# waiting for the CLOSE reply. That CLOSE is the client's own: the upload is
# complete and is committed. Only asyncssh's `_cleanup` closes count as a cut.


async def _close_then_leave(how):
    """Upload 1.5 MiB, then write CLOSE and EOF/close in the same tick.

    Returns (api, CLOSE reply or None, exit status).
    """
    api = _Api()
    _asyncssh, client, server = await _connect(api)
    try:
        sftp, handle = await _partial_sftp_upload(client, 1536 * KIB)
        sftp.next_id += 1
        sftp.writer.write(_packet(bytes([FXP_CLOSE]) + _u32(sftp.next_id) + _string(handle)))
        if how == "eof":
            sftp.writer.write_eof()
        else:
            sftp.writer.channel.close()
        reply = None
        if how == "eof":
            reply = await asyncio.wait_for(sftp.recv(), 5)
        await asyncio.wait_for(sftp.writer.channel.wait_closed(), 5)
        await asyncio.sleep(0.2)
        return api, reply, sftp.writer.channel.get_exit_status()
    finally:
        client.close()
        server.cancel()


@pytest.mark.parametrize("how", ["eof", "close"])
async def test_a_close_pipelined_with_the_client_leaving_commits_the_upload(how):
    api, reply, _status = await _close_then_leave(how)
    assert api.puts("part.bin") == [1, -1], api.ops
    assert ("delete", "part.bin") not in api.ops, api.ops
    assert api.files.get("part.bin") == b"x" * (1536 * KIB), api.ops
    if reply is not None:
        assert reply[0] == FXP_STATUS and reply[5:9] == _u32(0), reply


async def test_a_close_pipelined_with_eof_ends_with_status_zero():
    _api, _reply, status = await _close_then_leave("eof")
    assert status == 0, status


async def test_eof_mid_upload_without_a_close_still_deletes_the_partial_file():
    """Control: no CLOSE, then EOF: asyncssh's `_cleanup` closes it; it is a cut."""
    api = _Api()
    _asyncssh, client, server = await _connect(api)
    try:
        sftp, _handle = await _partial_sftp_upload(client, 1536 * KIB)
        sftp.writer.write_eof()
        await asyncio.wait_for(sftp.writer.channel.wait_closed(), 5)
        await asyncio.sleep(0.2)
        status = sftp.writer.channel.get_exit_status()
    finally:
        client.close()
        server.cancel()
    puts = api.puts("part.bin")
    assert not any(chunk in FINAL for chunk in puts), api.ops
    assert "part.bin" not in api.files, api.ops
    assert status not in (None, 0), status
