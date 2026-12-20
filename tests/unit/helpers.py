import asyncio


class FakeReader:
    """Minimal async reader double: readexactly() over pre-fed bytes."""

    def __init__(self, chunks=()):
        self._buffer = bytearray()
        for chunk in chunks:
            self._buffer.extend(chunk)
        self.requested_sizes = []

    async def readexactly(self, size):
        self.requested_sizes.append(size)
        if len(self._buffer) < size:
            data = bytes(self._buffer)
            self._buffer.clear()
            raise asyncio.IncompleteReadError(data, size)
        data = bytes(self._buffer[:size])
        del self._buffer[:size]
        return data


class FakeWriter:
    """Minimal async writer double: records writes, tracks close()."""

    def __init__(self):
        self.sent = []
        self.closed = False

    def write(self, data):
        self.sent.append(data)

    async def drain(self):
        pass

    def close(self):
        self.closed = True

    async def wait_closed(self):
        pass
