import pytest

from hubterm.sftp_bridge import _Download, server_class

pytestmark = pytest.mark.unit


class _Bytes:
    def __init__(self, data):
        self.data = data
        self.pos = 0

    async def read(self, size):
        piece = self.data[self.pos : self.pos + size]
        self.pos += len(piece)
        return piece


async def test_read_write_open_is_refused():
    asyncssh = pytest.importorskip("asyncssh")
    server = server_class(asyncssh)(object(), None)
    flags = asyncssh.FXF_READ | asyncssh.FXF_WRITE
    with pytest.raises(asyncssh.SFTPOpUnsupported, match="read-write"):
        await server.open("a.bin", flags, None)


async def test_download_drops_bytes_already_sent():
    download = _Download(_Bytes(b"abcdefghij"))
    assert await download.read(0, 3) == b"abc"
    assert await download.read(5, 2) == b"fg"
    with pytest.raises(RuntimeError, match="sequential"):
        await download.read(0, 1)
