"""SFTP/SCP filesystem adapter over the Jupyter contents API.

Does not import asyncssh. `server_class` builds the server class from the
library object the listener passes in. `service` gives the listener its
acceptor options and the stop of every SFTP/SCP session.
"""

import asyncio
import logging
import sys

from hubclient import contents

logger = logging.getLogger(__name__)

# How long a session whose last close the stop awaited may take to end by
# itself (the client then sees exit status 0) before the stop ends it.
_END_GRACE = 0.5


def _client_done(chan):
    """Whether the client already sent EOF or close on `chan`, or the connection is gone.

    A close seen once the client is done is not the client's: asyncssh closes the
    handles the client left open after its reader saw EOF or a lost connection.
    Used for legacy `scp -O` only: there the sink closes the file before it reads
    the client's status byte, so EOF at that point means the client left mid-file.
    In SFTP mode a client may pipeline CLOSE and EOF without waiting for the CLOSE
    reply, so only asyncssh's `_cleanup` (see `_called_from`) marks a cut there.
    `_recv_state` (private, asyncssh 2.24) covers a client that sent EOF or close;
    `is_closing()` covers a lost connection (asyncssh leaves `_recv_state` alone).
    tests/unit/test_sftp_client_done.py fails in the commit check if either changes.
    An object without them (not an asyncssh channel) counts as still connected.
    """
    if getattr(chan, "_recv_state", "open") != "open":
        return True
    is_closing = getattr(chan, "is_closing", None)
    return bool(is_closing()) if callable(is_closing) else False


def _called_from(code):
    """Whether the coroutine that called this helper was awaited directly by `code`.

    `close` uses it to tell asyncssh's `SFTPServerHandler._cleanup` (private,
    asyncssh 2.24) from a client CLOSE: on a malformed packet (and on EOF or a
    lost connection) `_cleanup` awaits `close` for every handle still open, then
    `exit`, while the channel may still be open. Without `sys._getframe` this
    returns False (the close counts as the client's).
    tests/unit/test_sftp_upload_errors.py::test_asyncssh_still_has_the_private_sftp_handler_cleanup
    fails in the commit check if asyncssh drops `_cleanup`.
    """
    getframe = getattr(sys, "_getframe", None)
    if getframe is None:
        return False
    try:
        caller = getframe(1).f_back
    except ValueError:
        return False
    return caller is not None and caller.f_code is code


def _sftp_attrs(asyncssh, meta):
    kind = (
        asyncssh.FILEXFER_TYPE_DIRECTORY
        if meta.kind == "directory"
        else asyncssh.FILEXFER_TYPE_REGULAR
    )
    return asyncssh.SFTPAttrs(
        type=kind,
        size=meta.size,
        permissions=meta.permissions,
        atime=meta.atime,
        mtime=meta.mtime,
    )


class _OpenFile:
    def __init__(self, path, data, upload):
        self.path = path
        self.data = bytearray(data)
        self.upload = upload


class _Download:
    """One GET /files body. Each read drops the bytes it returns."""

    def __init__(self, stream):
        self.stream = stream
        self.offset = 0

    async def read(self, offset, size):
        if offset < self.offset:
            raise RuntimeError("download is sequential")
        while self.offset < offset:
            skipped = await self.stream.read(min(65536, offset - self.offset))
            if not skipped:
                return b""
            self.offset += len(skipped)
        data = await self.stream.read(size)
        self.offset += len(data)
        return data


def server_class(asyncssh):
    """SFTP server class bound to this asyncssh library object."""
    handler = getattr(getattr(asyncssh, "sftp", None), "SFTPServerHandler", None)
    # Only a `_cleanup` the server handler defines itself awaits `close`; an
    # inherited one (the base SFTPHandler's) never would, so its code never matches.
    own = vars(handler) if isinstance(handler, type) else {}
    cleanup_code = getattr(own.get("_cleanup"), "__code__", None)
    if cleanup_code is None:
        raise RuntimeError(
            "asyncssh.sftp.SFTPServerHandler does not define _cleanup: the SCP bridge "
            "cannot tell a cut upload from a complete one"
        )

    class JupyterSFTPServer(asyncssh.SFTPServer):
        """Filesystem for `allow_scp`: every call is a Jupyter contents request."""

        def __init__(self, chan, api, service=None):
            super().__init__(chan)
            self._api = api
            self._service = service
            # Exit status sent by `exit`: 1 once a stop interrupted this session.
            self._status = 0
            self._ended = asyncio.Event()
            # Uploads still open; those whose close (final PUT) is running.
            self._uploads = set()
            self._closing = {}
            self._aborted = set()
            # Uploads opened in place (no TRUNC, on a non-empty file): refused at the first write.
            self._in_place = set()
            if service is not None:
                service.sessions.add(self)

        def exit(self):
            self._ended.set()
            if self._service is not None:
                self._service.sessions.discard(self)
            # OpenSSH `scp` (SFTP) treats a missing exit-status as failure.
            try:
                self._chan.exit(self._status)
            except OSError:
                pass

        def _stopping(self):
            return self._service is not None and self._service.stopping

        def _refuse_if_stopping(self):
            if self._stopping():
                raise asyncssh.SFTPFailure("the server is stopping")

        async def _abort(self, upload):
            """Delete an aborted upload (status 1); it is never committed.

            Returns whether this call deleted it; a failed delete logs a warning.
            """
            self._status = 1
            return await self._delete_once(upload)

        async def _delete_once(self, upload):
            """Delete `upload` once (at most one DELETE); a failed delete logs a warning."""
            if upload in self._aborted:
                return False
            self._aborted.add(upload)
            try:
                await upload.abort()
            except contents.ContentsError as error:
                logger.warning("deleting the aborted upload %r failed: %s", upload.path, error)
                return False
            finally:
                self._uploads.discard(upload)
            return True

        def _sftp_mode(self):
            """Whether this session is the SFTP subsystem (not legacy `scp -O`)."""
            get_subsystem = getattr(self._chan, "get_subsystem", None)
            return callable(get_subsystem) and get_subsystem() == "sftp"

        def end_now(self):
            if not self._ended.is_set():
                self._status = 1
                try:
                    self._chan.exit(self._status)
                except OSError:
                    pass
            self._chan.close()

        async def stop_session(self):
            """Await closes already running, abort the other uploads, end the session."""
            try:
                closing = list(self._closing.values())
                aborting = [
                    self._abort(upload)
                    for upload in list(self._uploads)
                    if upload not in self._closing
                ]
                await asyncio.gather(*closing, *aborting, return_exceptions=True)
                if closing and not self._status:
                    # Give the client the chance to end with status 0.
                    try:
                        await asyncio.wait_for(self._ended.wait(), _END_GRACE)
                    except TimeoutError:
                        pass
            finally:
                self.end_now()

        def _fail(self, error: contents.ContentsError):
            if error.status == 404:
                raise asyncssh.SFTPNoSuchFile(str(error)) from error
            raise asyncssh.SFTPFailure(str(error)) from error

        async def stat(self, path):
            try:
                model = await self._api.stat(contents.api_path(path))
            except contents.ContentsError as error:
                self._fail(error)
            if model is None:
                raise asyncssh.SFTPNoSuchFile("no such file")
            try:
                meta = contents.file_attrs(model)
            except contents.ContentsError as error:
                self._fail(error)
            return _sftp_attrs(asyncssh, meta)

        async def lstat(self, path):
            return await self.stat(path)

        def realpath(self, path):
            api_path = contents.api_path(path)
            return api_path.encode() if api_path else b"."

        async def scandir(self, path):
            try:
                entries = await self._api.listdir(contents.api_path(path))
            except contents.ContentsError as error:
                self._fail(error)
            for model in entries:
                name = model["name"].encode("utf-8")
                attrs = _sftp_attrs(asyncssh, contents.file_attrs(model))
                yield asyncssh.SFTPName(name, attrs=attrs)

        async def mkdir(self, path, attrs):
            self._refuse_if_stopping()
            try:
                await self._api.mkdir(contents.api_path(path))
            except contents.ContentsError as error:
                self._fail(error)

        async def open(self, path, pflags, attrs):
            self._refuse_if_stopping()
            api_path = contents.api_path(path)
            if pflags & asyncssh.FXF_APPEND:
                # Contents has no append; streaming from 0 would replace the file.
                raise asyncssh.SFTPOpUnsupported("append is not supported")
            upload = bool(pflags & asyncssh.FXF_WRITE)
            if upload and (pflags & asyncssh.FXF_READ):
                raise asyncssh.SFTPOpUnsupported("read-write open is not supported")
            truncate = bool(pflags & asyncssh.FXF_TRUNC)
            existing = None
            if (pflags & asyncssh.FXF_EXCL) or (
                upload and not (pflags & asyncssh.FXF_CREAT and truncate)
            ):
                # One stat serves the EXCL check and the checks of a write open.
                try:
                    existing = await self._api.stat(api_path)
                except contents.ContentsError as error:
                    self._fail(error)
                if existing is not None and (pflags & asyncssh.FXF_EXCL):
                    raise asyncssh.SFTPFailure("file exists")
            if upload:
                if existing is None and not (pflags & asyncssh.FXF_CREAT):
                    raise asyncssh.SFTPNoSuchFile("no such file")
                streaming = contents.StreamingUpload(self._api, api_path, truncate=truncate)
                if existing is not None and not truncate:
                    try:
                        size = contents.file_attrs(existing).size
                    except contents.ContentsError as error:
                        self._fail(error)
                    if size:
                        self._in_place.add(streaming)
                self._uploads.add(streaming)
                return streaming
            try:
                stream = await self._api.open_download(api_path)
            except contents.ContentsError as error:
                if error.status == 404 and (pflags & asyncssh.FXF_CREAT):
                    return _OpenFile(api_path, b"", False)
                self._fail(error)
            return _Download(stream)

        async def read(self, file_obj, offset, size):
            if isinstance(file_obj, contents.StreamingUpload):
                raise asyncssh.SFTPFailure("streaming upload is write-only")
            if isinstance(file_obj, _Download):
                self._refuse_if_stopping()
                try:
                    return await file_obj.read(offset, size)
                except (OSError, ConnectionError, RuntimeError) as error:
                    raise asyncssh.SFTPFailure(str(error)) from error
            return bytes(file_obj.data[offset : offset + size])

        async def write(self, file_obj, offset, data):
            if not isinstance(file_obj, contents.StreamingUpload):
                raise asyncssh.SFTPFailure("streaming download is read-only")
            if file_obj in self._aborted:
                raise asyncssh.SFTPFailure("the upload was aborted: the server is stopping")
            self._refuse_if_stopping()
            if file_obj in self._in_place:
                # Contents has no in-place write. Nothing was PUT, so no DELETE is sent.
                await file_obj.abort()
                raise asyncssh.SFTPOpUnsupported("in-place write is not supported")
            try:
                return await file_obj.write(offset, data)
            except contents.ContentsError as error:
                self._fail(error)

        async def close(self, file_obj):
            if isinstance(file_obj, _Download):
                await file_obj.stream.close()
                return
            if isinstance(file_obj, contents.StreamingUpload):
                if file_obj in self._closing:
                    await self._closing[file_obj]
                    return
                if file_obj in self._aborted or self._stopping():
                    # A stop is under way: never commit it. asyncssh's channel
                    # cleanup also lands here for every handle still open.
                    if file_obj not in self._aborted:
                        await self._abort(file_obj)
                    else:
                        # The stop's DELETE may still run; do not wait for it.
                        self._status = 1
                    if self._sftp_mode() and not _called_from(cleanup_code):
                        # The client's own CLOSE: tell it the file was not saved.
                        raise asyncssh.SFTPFailure("the upload was aborted: the server is stopping")
                    return
                if file_obj.aborted:
                    # A chunk PUT failed or a write was refused (non-sequential):
                    # the partial file, if any, is already deleted. Never commit it.
                    await self._abort(file_obj)
                    if self._sftp_mode() and not _called_from(cleanup_code):
                        # The client's own CLOSE: it must not think the file was
                        # saved. Legacy scp closes in the sink's `finally`, where
                        # raising would skip the handshake; the failed write
                        # already told that client.
                        raise asyncssh.SFTPFailure("the upload was aborted")
                    return
                # Not the client's close: asyncssh closes what the client left
                # open when it went away or sent a malformed packet. In SFTP every
                # such close comes from `_cleanup`; a CLOSE the client pipelined
                # with EOF is its own. Legacy scp has no `_cleanup`: there a close
                # once the client is done is the cut.
                cut = _called_from(cleanup_code) or (
                    not self._sftp_mode() and _client_done(self._chan)
                )
                if cut:
                    # The file is not whole.
                    if await self._abort(file_obj):
                        logger.info("upload %r cut by the client: not saved", file_obj.path)
                    return
                closing = asyncio.ensure_future(file_obj.finish())
                self._closing[file_obj] = closing
                try:
                    await closing
                except contents.ContentsError as error:
                    # The partial file is already deleted (or a warning says why not).
                    # Status 1, in SFTP mode too.
                    await self._abort(file_obj)
                    if not self._sftp_mode():
                        # asyncssh's scp sink calls `close` in a `finally` and skips
                        # reading the client's status byte when it raises; the next
                        # request would be misread. It sends this error, then the
                        # session ends (status 1) before the client sends more.
                        asyncio.get_running_loop().call_soon(self.end_now)
                    self._fail(error)
                finally:
                    self._closing.pop(file_obj, None)
                    self._uploads.discard(file_obj)

        async def setstat(self, path, attrs):
            # Contents cannot store POSIX mode/mtime; acknowledge the request.
            return None

        async def lsetstat(self, path, attrs):
            return None

        async def fsetstat(self, file_obj, attrs):
            return None

        async def remove(self, path):
            self._refuse_if_stopping()
            try:
                await self._api.delete(contents.api_path(path))
            except contents.ContentsError as error:
                self._fail(error)

        async def rmdir(self, path):
            await self.remove(path)

        async def rename(self, oldpath, newpath):
            raise asyncssh.SFTPOpUnsupported("rename is not supported")

        async def posix_rename(self, oldpath, newpath):
            raise asyncssh.SFTPOpUnsupported("rename is not supported")

        async def symlink(self, oldpath, newpath):
            raise asyncssh.SFTPOpUnsupported("symlink is not supported")

        async def link(self, oldpath, newpath):
            raise asyncssh.SFTPOpUnsupported("link is not supported")

        async def readlink(self, path):
            raise asyncssh.SFTPOpUnsupported("symlink is not supported")

    return JupyterSFTPServer


class _ScpService:
    """The SCP service of one listener: acceptor options and `stop()`."""

    def __init__(self):
        self.options = {}
        self.stopping = False
        self.sessions = set()

    async def stop(self):
        """End every SFTP/SCP session at once.

        An upload still sending data is aborted (deleted, never committed);
        a close already running is awaited. Sessions end with status 1,
        except one that ends by itself right after an awaited close.
        """
        self.stopping = True
        await asyncio.gather(
            *(session.stop_session() for session in list(self.sessions)),
            return_exceptions=True,
        )


async def service(asyncssh, *, args, token):
    """The SCP service: what it adds to the acceptor, and its stop. It does not listen."""
    if not getattr(args, "base_url", None):
        raise SystemExit("provide --base-url or set JUPYTER_BASE_URL")
    api = await contents.connect(args, token)
    server_cls = server_class(asyncssh)
    scp = _ScpService()

    def factory(chan):
        server = server_cls(chan, api, scp)
        if scp.stopping:
            # Opened while stopping: end it as soon as it has started.
            asyncio.get_running_loop().call_soon(server.end_now)
        return server

    scp.options = {"sftp_factory": factory, "allow_scp": True}
    return scp
