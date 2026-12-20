"""A deterministic HTTPS/WSS Jupyter Server double for package tests."""

from __future__ import annotations

import asyncio
import base64
import codecs
import errno
import fcntl
import json
import os
import secrets
import signal
import socket
import ssl
import struct
import subprocess
import tempfile
import termios
import threading
from dataclasses import dataclass
from http.client import HTTPSConnection
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import unquote

import trustme
from aiohttp import WSMsgType, web

TOKEN = "test-token"
XSRF = "test-xsrf"


def _read_http_response(sock):
    """Self-contained, blocking HTTP/1.1 response reader for test-side raw
    protocol checks. Deliberately independent of hubclient.http so
    this double doesn't depend on the async client it exercises."""
    data = bytearray()
    while b"\r\n\r\n" not in data:
        chunk = sock.recv(1)
        if not chunk:
            raise ConnectionError("connection closed")
        data.extend(chunk)
    headers_raw, body = bytes(data).split(b"\r\n\r\n", 1)
    lines = headers_raw.decode("iso-8859-1").split("\r\n")
    status = int(lines[0].split()[1])
    headers = {}
    for line in lines[1:]:
        key, value = line.split(":", 1)
        headers[key.strip().lower()] = value.strip()
    length = int(headers.get("content-length", "0"))
    while len(body) < length:
        chunk = sock.recv(length - len(body))
        if not chunk:
            raise ConnectionError("connection closed")
        body += chunk
    return SimpleNamespace(status=status, headers=headers, body=bytes(body[:length]))


class _RawWebSocket:
    """Self-contained, blocking WebSocket frame codec for test-side raw
    protocol checks (ping, close, malformed frames) against the fake."""

    def __init__(self, sock):
        self._sock = sock

    def _exactly(self, size):
        data = bytearray()
        while len(data) < size:
            chunk = self._sock.recv(size - len(data))
            if not chunk:
                raise ConnectionError("connection closed")
            data.extend(chunk)
        return bytes(data)

    def send(self, opcode, payload=b""):
        mask = secrets.token_bytes(4)
        length = len(payload)
        if length < 126:
            header = bytes([0x80 | opcode, 0x80 | length])
        elif length < 65536:
            header = bytes([0x80 | opcode, 0x80 | 126]) + struct.pack("!H", length)
        else:
            header = bytes([0x80 | opcode, 0x80 | 127]) + struct.pack("!Q", length)
        masked = bytes(byte ^ mask[index % 4] for index, byte in enumerate(payload))
        self._sock.sendall(header + mask + masked)

    def recv(self):
        first, second = self._exactly(2)
        opcode = first & 0x0F
        size = second & 0x7F
        if size == 126:
            size = struct.unpack("!H", self._exactly(2))[0]
        elif size == 127:
            size = struct.unpack("!Q", self._exactly(8))[0]
        masked = bool(second & 0x80)
        mask = self._exactly(4) if masked else None
        payload = self._exactly(size)
        if mask:
            payload = bytes(byte ^ mask[index % 4] for index, byte in enumerate(payload))
        return opcode, payload


@dataclass(frozen=True)
class JupyterEvent:
    kind: str
    method: str | None = None
    path: str | None = None
    headers: dict | None = None
    body: bytes | None = None
    terminal: str | None = None
    message: object | None = None


class JupyterTranscript:
    """Thread-safe, ordered records of the fake's public protocol surface."""

    def __init__(self):
        self._lock = threading.Lock()
        self.events: list[JupyterEvent] = []

    @property
    def http(self):
        with self._lock:
            return [event for event in self.events if event.kind == "http"]

    def add(self, event: JupyterEvent):
        with self._lock:
            self.events.append(event)

    def clear(self):
        with self._lock:
            self.events.clear()


class _WebSocketClient:
    def __init__(self, sock):
        self._socket = sock
        self._wire = _RawWebSocket(sock)
        self.closed = False

    def send_text(self, text):
        self._wire.send(1, text.encode())

    def send_bytes(self, payload):
        self._wire.send(2, payload)

    def send_json(self, value):
        self.send_text(json.dumps(value))

    def ping(self):
        self._wire.send(9, b"ping")

    def receive(self):
        try:
            opcode, payload = self._wire.recv()
        except (ConnectionError, OSError):
            self.closed = True
            return SimpleNamespace(type=SimpleNamespace(name="CLOSED"), data=None)
        names = {8: "CLOSE", 9: "PING", 10: "PONG"}
        if opcode == 8:
            self.closed = True
            self._socket.close()
        return SimpleNamespace(type=SimpleNamespace(name=names.get(opcode, "TEXT")), data=payload)

    def receive_json(self):
        message = self.receive()
        if message.type.name != "TEXT":
            return (message.type.name.lower(), None)
        return json.loads(message.data.decode("utf-8"))

    def close(self):
        if self.closed:
            try:
                self._socket.close()
            except OSError:
                pass
            return
        self.closed = True
        try:
            self._wire.send(8, b"")
        finally:
            self._socket.close()


# Every process a pty_shell starts inherits this variable, also one that
# leaves the shell's process group or session (`setsid`, `&`).
PTY_MARKER_VARIABLE = "FAKE_JUPYTER_PTY_SHELL"


def _processes_with_marker(markers):
    """PIDs of live (non-zombie) processes whose environment carries one
    of `markers` in `PTY_MARKER_VARIABLE`."""
    wanted = {f"{PTY_MARKER_VARIABLE}={marker}".encode() for marker in markers}
    found = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            with open(f"/proc/{entry}/stat", "rb") as stat:
                if stat.read().rsplit(b")", 1)[1].split()[0] == b"Z":
                    continue
            with open(f"/proc/{entry}/environ", "rb") as environ:
                variables = environ.read().split(b"\0")
        except OSError:
            continue
        if wanted.intersection(variables):
            found.append(int(entry))
    return found


def _take_controlling_tty():
    # Runs in the child after setsid(): make the PTY slave (fd 0) its
    # controlling terminal, as a terminal emulator does.
    fcntl.ioctl(0, termios.TIOCSCTTY, 0)


class _PtyShell:
    """A real `/bin/sh` on a real PTY, as terminado runs one: default
    termios (so `onlcr` is on and `\n` comes back as `\r\n`).

    The end of the terminal is EOF/EIO on the master, i.e. every slave fd
    is closed -- not the shell's exit alone: a process the shell left
    behind still holding the slave keeps the terminal open, as in
    terminado. Output is read only while a websocket is attached; while
    none is, it waits in the kernel's PTY buffer.

    `kill()` also kills every process the shell started, even detached
    ones, so a test leaves no stray process behind."""

    def __init__(self, home):
        self.marker = secrets.token_hex(8)
        master, slave = os.openpty()
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": home,
            "SHELL": "/bin/sh",
            "TERM": "xterm",
            "PS1": "$ ",
            "LANG": "C.UTF-8",
            PTY_MARKER_VARIABLE: self.marker,
        }
        try:
            self.process = subprocess.Popen(
                ["/bin/sh"],
                stdin=slave,
                stdout=slave,
                stderr=slave,
                cwd=home,
                env=env,
                start_new_session=True,
                preexec_fn=_take_controlling_tty,
            )
        finally:
            os.close(slave)
        os.set_blocking(master, False)
        self.master = master
        self._reader_loop = None
        self._decoder = codecs.getincrementaldecoder("utf-8")("replace")

    async def read(self):
        """Next output text, or None at EOF/EIO on the master or once
        `kill()` has closed it."""
        loop = asyncio.get_running_loop()
        while True:
            master = self.master
            if master is None:
                return None
            try:
                data = os.read(master, 65536)
            except BlockingIOError:
                data = None
            except OSError as error:
                if error.errno != errno.EIO:
                    raise
                data = b""
            if data == b"":
                return None
            if data:
                text = self._decoder.decode(data)
                if text:
                    return text
                continue
            ready = loop.create_future()
            loop.add_reader(master, lambda ready=ready: ready.done() or ready.set_result(None))
            self._reader_loop = loop
            try:
                await ready
            finally:
                # After kill() the fd number may already belong to another
                # file, whose reader must not be removed.
                if self.master == master:
                    loop.remove_reader(master)

    def write(self, text):
        data = text.encode()
        while data:
            try:
                written = os.write(self.master, data)
            except BlockingIOError:
                continue
            data = data[written:]

    def resize(self, rows, cols):
        fcntl.ioctl(self.master, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))

    def kill(self):
        try:
            os.killpg(self.process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        self.process.wait()
        for _ in range(50):
            pids = _processes_with_marker({self.marker})
            if not pids:
                break
            for pid in pids:
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        if self.master is not None:
            # Unregister before closing, while the fd number is still ours.
            if self._reader_loop is not None:
                self._reader_loop.remove_reader(self.master)
            os.close(self.master)
            self.master = None


class FakeJupyterService:
    """Long-lived, loopback-only fake implementing the relevant Jupyter API."""

    host = "127.0.0.1"

    def __init__(self, base_path=""):
        self._base_path = "/" + base_path.strip("/") if base_path else ""
        self.port: int | None = None
        self.base_url = ""
        self.client_ssl_context: ssl.SSLContext | None = None
        self.transcript = JupyterTranscript()
        self.ready = threading.Event()
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._runner = None
        self._websockets: set[web.WebSocketResponse] = set()
        self._terminal_websockets: dict[str, set[web.WebSocketResponse]] = {}
        self._tempdir: tempfile.TemporaryDirectory | None = None
        self._certificate_paths: tuple[Path, ...] = ()
        self._terminals: list[str] = []
        # Scenario "pty_shell": one real shell per terminal name.
        self._pty_shells: dict[str, _PtyShell] = {}
        self._pty_markers: set[str] = set()
        self._scenario: dict = {}
        self._directories: set[str] = {""}
        self._files: dict[str, bytes] = {}
        self._start_error: BaseException | None = None
        self._state_lock = threading.RLock()

    @property
    def terminal_names(self):
        with self._state_lock:
            return list(self._terminals)

    def pty_processes(self):
        """PIDs of processes still running from any pty_shell terminal
        this fake has started: the shells and everything they left."""
        with self._state_lock:
            markers = set(self._pty_markers)
        return _processes_with_marker(markers) if markers else []

    @property
    def certificate_paths(self):
        return self._certificate_paths

    @property
    def pending_tasks(self):
        if not self._loop or self._loop.is_closed():
            return []
        future = asyncio.run_coroutine_threadsafe(self._pending(), self._loop)
        return future.result(2)

    async def _pending(self):
        current = asyncio.current_task()
        return [task for task in asyncio.all_tasks() if task is not current and not task.done()]

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *_):
        self.stop()

    def start(self):
        if self._thread and self._thread.is_alive():
            raise RuntimeError("FakeJupyterService ja esta iniciado")
        self.ready.clear()
        self._start_error = None
        self._tempdir = tempfile.TemporaryDirectory(prefix="fake-jupyter-")
        directory = Path(self._tempdir.name)
        ca = trustme.CA()
        certificate = ca.issue_cert("localhost", "127.0.0.1")
        cert_path, key_path, ca_path = (
            directory / "server.pem",
            directory / "server.key",
            directory / "ca.pem",
        )
        certificate.cert_chain_pems[0].write_to_path(cert_path)
        certificate.private_key_pem.write_to_path(key_path)
        ca.cert_pem.write_to_path(ca_path)
        self._certificate_paths = (cert_path, key_path, ca_path)
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(cert_path, key_path)
        self.client_ssl_context = ssl.create_default_context(cafile=str(ca_path))

        def run():
            self._loop = asyncio.new_event_loop()
            asyncio.set_event_loop(self._loop)
            try:
                self._loop.run_until_complete(self._serve(context))
                self.ready.set()
                self._loop.run_forever()
            except BaseException as error:
                self._start_error = error
                self.ready.set()
            finally:
                self._loop.close()

        self._thread = threading.Thread(target=run, name="fake-jupyter", daemon=True)
        self._thread.start()
        if not self.ready.wait(2):
            self.stop()
            raise TimeoutError("FakeJupyterService did not become ready")
        if self._start_error:
            self.stop()
            raise RuntimeError("FakeJupyterService did not start") from self._start_error

    async def _serve(self, context):
        # Contents chunk uploads are 1 MiB of file bytes as base64 in JSON (~1.3 MiB).
        app = web.Application(client_max_size=4 * 1024 * 1024)
        app.router.add_get(self._base_path + "/", self._root)
        app.router.add_get(self._base_path + "/api/me", self._me)
        app.router.add_get(self._base_path + "/api/terminals", self._list_terminals)
        app.router.add_post(self._base_path + "/api/terminals", self._create_terminal)
        app.router.add_delete(self._base_path + "/api/terminals/{terminal}", self._delete_terminal)
        contents = self._base_path + "/api/contents"
        app.router.add_get(contents, self._get_contents)
        app.router.add_get(contents + "/{tail:.*}", self._get_contents)
        app.router.add_put(contents, self._put_contents)
        app.router.add_put(contents + "/{tail:.*}", self._put_contents)
        app.router.add_delete(contents, self._delete_contents)
        app.router.add_delete(contents + "/{tail:.*}", self._delete_contents)
        app.router.add_get(self._base_path + "/files/{tail:.*}", self._get_file)
        app.router.add_get(self._base_path + "/terminals/websocket/{terminal}", self._websocket)
        self._runner = web.AppRunner(app)
        await self._runner.setup()
        site = web.TCPSite(self._runner, self.host, 0, ssl_context=context)
        await site.start()
        server = site._server
        self.port = server.sockets[0].getsockname()[1]
        self.base_url = f"https://{self.host}:{self.port}{self._base_path}"

    def stop(self):
        if not self._thread:
            return
        if self._loop and not self._loop.is_closed() and self._thread.is_alive():
            asyncio.run_coroutine_threadsafe(self._shutdown(), self._loop).result(2)
            self._loop.call_soon_threadsafe(self._loop.stop)
            self._thread.join(2)
        self._thread = None
        self._loop = None
        self._runner = None
        self.port = None
        if self._tempdir:
            self._tempdir.cleanup()
            self._tempdir = None

    async def _shutdown(self):
        self._scenario = {}
        for ws in list(self._websockets):
            await ws.close()
        self._websockets.clear()
        self._terminal_websockets.clear()
        self._kill_pty_shells()
        if self._runner:
            await self._runner.cleanup()

    def reset(self, scenario=None):
        if not self._loop or self._loop.is_closed():
            with self._state_lock:
                self._scenario = dict(scenario or {})
                self._terminals = list(self._scenario.pop("terminals", []))
                self._load_tree()
                self.transcript.clear()
            return
        asyncio.run_coroutine_threadsafe(self._reset(scenario), self._loop).result(2)

    async def _reset(self, scenario):
        for ws in list(self._websockets):
            await ws.close()
        self._websockets.clear()
        self._terminal_websockets.clear()
        self._kill_pty_shells()
        with self._state_lock:
            self._scenario = dict(scenario or {})
            self._terminals = list(self._scenario.pop("terminals", []))
            self._load_tree()
            self.transcript.clear()

    def _kill_pty_shells(self):
        shells, self._pty_shells = self._pty_shells, {}
        for shell in shells.values():
            shell.kill()

    def wait_idle(self, timeout=2.0):
        if self._loop and not self._loop.is_closed():
            asyncio.run_coroutine_threadsafe(self._wait_idle(), self._loop).result(timeout)

    async def _wait_idle(self):
        for _ in range(200):
            current = asyncio.current_task()
            pending = [
                task for task in asyncio.all_tasks() if task is not current and not task.done()
            ]
            if not pending:
                return
            await asyncio.sleep(0.01)
        raise TimeoutError("FakeJupyterService did not become idle")

    def file_bytes(self, path: str) -> bytes:
        with self._state_lock:
            return self._files[path]

    def file_paths(self) -> list[str]:
        """Every stored file's API path, sorted."""
        with self._state_lock:
            return sorted(self._files)

    def _load_tree(self):
        """Replace the contents tree from the current scenario.

        `files` maps an API path to bytes. `directories` lists directory
        paths. Parents of either are created. The root directory is `""`.
        """
        self._directories = {""}
        self._files = {}
        for directory in self._scenario.pop("directories", []):
            self._add_directory(directory)
        for path, data in self._scenario.pop("files", {}).items():
            parent = path.rsplit("/", 1)[0] if "/" in path else ""
            self._add_directory(parent)
            self._files[path] = data

    def _add_directory(self, path):
        if path == "":
            return
        current = ""
        for part in path.split("/"):
            current = part if current == "" else f"{current}/{part}"
            self._directories.add(current)

    def _contents_tail(self, request, marker):
        prefix = self._base_path + marker
        if request.path == prefix or request.path == prefix + "/":
            return ""
        return unquote(request.path[len(prefix) + 1 :])

    def _model(self, path, with_content):
        if path in self._files:
            return {
                "name": path.rsplit("/", 1)[-1],
                "path": path,
                "type": "file",
                "format": None,
                "content": None,
                "size": len(self._files[path]),
                "writable": True,
                "created": "2020-01-01T00:00:00Z",
                "last_modified": "2020-01-01T00:00:00Z",
                "mimetype": "application/octet-stream",
            }
        if path not in self._directories:
            return None
        content = None
        if with_content:
            content = [self._model(child, False) for child in self._children(path)]
        return {
            "name": path.rsplit("/", 1)[-1] if path else "",
            "path": path,
            "type": "directory",
            "format": "json" if with_content else None,
            "content": content,
            "size": None,
            "writable": True,
            "created": "2020-01-01T00:00:00Z",
            "last_modified": "2020-01-01T00:00:00Z",
            "mimetype": None,
        }

    def _children(self, path):
        prefix = f"{path}/" if path else ""
        children = []
        for directory in self._directories:
            if directory != path and directory.startswith(prefix):
                rest = directory[len(prefix) :]
                if "/" not in rest:
                    children.append(directory)
        for file in self._files:
            if file.startswith(prefix) and "/" not in file[len(prefix) :]:
                children.append(file)
        return sorted(children)

    def _parent(self, path):
        return path.rsplit("/", 1)[0] if "/" in path else ""

    async def _get_contents(self, request):
        self._record_http(request, b"")
        if not self._authorized(request):
            return web.Response(status=403, text="forbidden")
        path = self._contents_tail(request, "/api/contents")
        with_content = request.query.get("content", "1") != "0"
        with self._state_lock:
            model = self._model(path, with_content)
        if model is None:
            return web.json_response({"message": "not found", "reason": None}, status=404)
        return web.json_response(model)

    async def _put_contents(self, request):
        body = await request.read()
        self._record_http(request, body)
        if not self._authorized(request, xsrf=True):
            return web.Response(status=403, text="forbidden")
        path = self._contents_tail(request, "/api/contents")
        if path == "":
            return web.Response(status=400, text="refusing the root")
        try:
            model = json.loads(body)
        except json.JSONDecodeError:
            return web.Response(status=400, text="bad json")
        # Scenarios "put_delay" (every file PUT) and "final_put_delay" (the
        # last one: chunk -1, or no chunk): answer after that many seconds.
        # A client that leaves first counts as a request never sent.
        delay = self._scenario.get("put_delay", 0)
        if model.get("type") == "file" and model.get("chunk") in (None, -1):
            delay += self._scenario.get("final_put_delay", 0)
        if model.get("type") == "file" and delay:
            await asyncio.sleep(delay)
            if request.transport is None or request.transport.is_closing():
                return web.Response(status=499, text="client left")
        # Scenario "fail_put_chunk": answer HTTP 500 to the file PUT with that chunk.
        failing = self._scenario.get("fail_put_chunk")
        if model.get("type") == "file" and failing is not None and model.get("chunk") == failing:
            return web.Response(status=500, text="chunk refused")
        # Scenario "fail_final_put": answer HTTP 500 to the last file PUT (chunk -1,
        # or no chunk) of the API paths listed; other files and chunks succeed.
        final = model.get("chunk") in (None, -1)
        if (
            model.get("type") == "file"
            and final
            and path in self._scenario.get("fail_final_put", ())
        ):
            return web.Response(status=500, text="final chunk refused")
        with self._state_lock:
            if self._parent(path) not in self._directories:
                return web.json_response({"message": "not found", "reason": None}, status=404)
            kind = model.get("type")
            if kind == "directory":
                if path in self._files:
                    return web.Response(status=400, text="not a directory")
                self._directories.add(path)
                stored = self._model(path, False)
            elif kind == "file":
                if path in self._directories:
                    return web.Response(status=400, text="not a file")
                encoded = model.get("content", "")
                try:
                    data = base64.b64decode(encoded, validate=True)
                except (ValueError, TypeError):
                    return web.Response(status=400, text="bad base64")
                # LargeFileManager: chunk 1 (or no chunk) replaces; later chunks append.
                chunk = model.get("chunk")
                if chunk is None or chunk == 1:
                    self._files[path] = data
                else:
                    self._files[path] = self._files.get(path, b"") + data
                stored = self._model(path, False)
            else:
                return web.Response(status=400, text="bad type")
        return web.json_response(stored, status=201)

    async def _delete_contents(self, request):
        self._record_http(request, b"")
        if not self._authorized(request, xsrf=True):
            return web.Response(status=403, text="forbidden")
        # Scenario "hang_contents_delete": accept and never answer, until the
        # next reset() or the shutdown replaces the scenario.
        scenario = self._scenario
        while scenario.get("hang_contents_delete") and scenario is self._scenario:
            await asyncio.sleep(0.05)
        path = self._contents_tail(request, "/api/contents")
        with self._state_lock:
            if path in self._files:
                del self._files[path]
            elif path in self._directories and path != "":
                if self._children(path):
                    return web.Response(status=400, text="directory not empty")
                self._directories.remove(path)
            else:
                return web.json_response({"message": "not found", "reason": None}, status=404)
        return web.Response(status=204)

    async def _get_file(self, request):
        self._record_http(request, b"")
        if not self._authorized(request):
            return web.Response(status=403, text="forbidden")
        path = self._contents_tail(request, "/files")
        with self._state_lock:
            data = self._files.get(path)
        if data is None:
            return web.json_response({"message": "not found", "reason": None}, status=404)
        name = path.rsplit("/", 1)[-1]
        headers = {"Content-Disposition": f"attachment; filename*=utf-8''{name}"}
        delay = self._scenario.get("download_delay")
        if not delay:
            return web.Response(body=data, content_type="application/octet-stream", headers=headers)
        # Scenario "download_delay": send the body in 64 KiB pieces, that many
        # seconds apart; "download_closed" records a client that left early.
        response = web.StreamResponse(headers=headers)
        response.content_type = "application/octet-stream"
        response.content_length = len(data)
        await response.prepare(request)
        try:
            for start in range(0, len(data), 65536):
                await response.write(data[start : start + 65536])
                await asyncio.sleep(delay)
            await response.write_eof()
        except (ConnectionError, RuntimeError):
            self.transcript.add(JupyterEvent("download_closed", path=path))
        return response

    def _record_http(self, request, body):
        self.transcript.add(
            JupyterEvent("http", request.method, request.path, dict(request.headers), body)
        )

    def _authorized(self, request, xsrf=False):
        forced = any(key in self._scenario for key in ("token", "cookie", "xsrf"))
        if forced or request.headers.get("Authorization") != f"token {TOKEN}":
            return False
        if request.headers.get("Cookie") != f"_xsrf={XSRF}":
            return False
        return not xsrf or request.headers.get("X-XSRFToken") == XSRF

    async def _me(self, request):
        self._record_http(request, b"")
        calls = self._scenario.get("_me_calls", 0)
        self._scenario["_me_calls"] = calls + 1
        reject_after = self._scenario.get("reject_me_after")
        rejected = (
            request.headers.get("Authorization") != f"token {TOKEN}"
            or reject_after is not None
            and calls >= reject_after
        )
        if rejected:
            return web.json_response(
                {"message": "Forbidden", "reason": None},
                status=403,
            )
        return web.json_response(
            {
                "identity": {
                    "username": "test-user",
                    "name": "Test User",
                    "display_name": "Test User",
                    "initials": "TU",
                    "avatar_url": None,
                    "color": None,
                },
                "permissions": {},
            }
        )

    async def _root(self, request):
        body = await request.read()
        self._record_http(request, body)
        status = self._scenario.get("root_status")
        if status is not None:
            return web.Response(status=status, text=f"configured {status}")
        if (
            self._scenario.get("require_root_token")
            and request.headers.get("Authorization") != f"token {TOKEN}"
        ):
            return web.Response(status=403, text="forbidden")
        redirects = self._scenario.get("redirects", 0)
        if redirects:
            self._scenario["redirects"] = redirects - 1
            return web.Response(status=302, headers={"Location": request.path})
        headers = (
            {} if self._scenario.get("missing_xsrf") else {"Set-Cookie": f"_xsrf={XSRF}; Path=/"}
        )
        return web.Response(text="{}", content_type="application/json", headers=headers)

    async def _create_terminal(self, request):
        body = await request.read()
        self._record_http(request, body)
        if not self._authorized(request, xsrf=True):
            return web.Response(status=403, text="forbidden")
        if self._scenario.get("delay"):
            await asyncio.sleep(self._scenario["delay"])
        status = self._scenario.get("status", 200)
        if status != 200:
            return web.Response(status=status, text=f"configured {status}")
        if self._scenario.get("malformed_json"):
            return web.Response(body=b"{", content_type="application/json")
        if self._scenario.get("without_name"):
            return web.json_response({})
        with self._state_lock:
            name = f"terminal-{len(self._terminals) + 1}"
            self._terminals.append(name)
        self.transcript.add(JupyterEvent("terminal_created", terminal=name))
        return web.json_response({"name": name})

    async def _list_terminals(self, request):
        self._record_http(request, b"")
        if not self._authorized(request):
            return web.Response(status=403, text="forbidden")
        status = self._scenario.get("list_status")
        if status is not None:
            return web.Response(status=status, text=f"configured {status}")
        return web.json_response(
            [{"name": name, "last_activity": ""} for name in self.terminal_names]
        )

    async def _delete_terminal(self, request):
        self._record_http(request, b"")
        if not self._authorized(request, xsrf=True):
            return web.Response(status=403, text="forbidden")
        terminal = request.match_info["terminal"]
        scenario = self._scenario
        # Scenario "hang_delete": accept the request and never answer it,
        # until the next reset() or the shutdown replaces the scenario.
        while scenario.get("hang_delete") and scenario is self._scenario:
            await asyncio.sleep(0.05)
        # Scenario "delete_delay": answer after that many seconds. A client
        # that leaves before the answer counts as a request never sent, so
        # the terminal stays.
        if scenario.get("delete_delay"):
            await asyncio.sleep(scenario["delete_delay"])
            if request.transport is None or request.transport.is_closing():
                return web.Response(status=499, text="client left")
        with self._state_lock:
            if terminal not in self._terminals:
                return web.Response(status=404, text="unknown terminal")
            self._terminals.remove(terminal)
            attached = self._terminal_websockets.pop(terminal, set())
        for ws in list(attached):
            await ws.close()
        shell = self._pty_shells.pop(terminal, None)
        if shell:
            shell.kill()
        self.transcript.add(JupyterEvent("terminal_deleted", terminal=terminal))
        return web.Response(status=204)

    async def _websocket(self, request):
        self._record_http(request, b"")
        terminal = request.match_info["terminal"]
        origin = f"{request.scheme}://{request.host}"
        if not self._authorized(request) or request.headers.get("Origin") != origin:
            return web.Response(status=403, text="forbidden")
        status = self._scenario.get("websocket_status")
        if status is not None:
            return web.Response(status=status, text=f"configured {status}")
        # Scenario "hang_websocket": never answer the handshake, until the
        # next reset() or the shutdown replaces the scenario.
        scenario = self._scenario
        while scenario.get("hang_websocket") and scenario is self._scenario:
            await asyncio.sleep(0.05)
        if terminal not in self.terminal_names:
            return web.Response(status=404, text="unknown terminal")
        ws = web.WebSocketResponse(autoping=False)
        # Record the event before prepare() sends the 101: the client (and a
        # test reading the transcript from another thread) may act the moment
        # it sees the handshake. Register the socket only after prepare(),
        # since close() on an unprepared WebSocketResponse raises.
        self.transcript.add(JupyterEvent("wss_open", terminal=terminal))
        await ws.prepare(request)
        self._websockets.add(ws)
        self._terminal_websockets.setdefault(terminal, set()).add(ws)
        try:
            for message in self._scenario.get("initial_messages", []):
                if isinstance(message, bytes):
                    await ws.send_bytes(message)
                else:
                    await ws.send_json(message)
            for message in self._scenario.get("initial_raw_text", []):
                await ws.send_str(message)
            if self._scenario.get("send_ping"):
                await ws.ping(b"ping")
            if self._scenario.get("server_close"):
                await ws.close()
                return ws
            if self._scenario.get("abrupt_close"):
                request.transport.close()
                return ws
            if self._scenario.get("pty_shell"):
                await self._pty_session(ws, terminal)
                return ws
            async for message in ws:
                if message.type == WSMsgType.PING:
                    await ws.pong(message.data)
                    continue
                if message.type == WSMsgType.PONG:
                    self.transcript.add(
                        JupyterEvent("wss_pong", terminal=terminal, message=message.data)
                    )
                    continue
                if message.type == WSMsgType.BINARY:
                    await ws.close(code=1003)
                    break
                if message.type != WSMsgType.TEXT:
                    continue
                try:
                    payload = json.loads(message.data)
                except (TypeError, ValueError):
                    await ws.send_json(["invalid", None])
                    continue
                self.transcript.add(
                    JupyterEvent("wss_received", terminal=terminal, message=payload)
                )
                if isinstance(payload, list) and len(payload) == 2 and payload[0] == "stdin":
                    if self._scenario.get("delay"):
                        await asyncio.sleep(self._scenario["delay"])
                    output = payload[1]
                    if self._scenario.get("split_stdout"):
                        split = max(1, len(output) // 2)
                        await ws.send_json(["stdout", output[:split]])
                        await ws.send_json(["stdout", output[split:]])
                    else:
                        await ws.send_json(["stdout", output])
                        await ws.send_json(["stderr", ""])
                    self.transcript.add(
                        JupyterEvent("wss_sent", terminal=terminal, message=["stdout", output])
                    )
        finally:
            self._websockets.discard(ws)
            self._terminal_websockets.get(terminal, set()).discard(ws)
            self.transcript.add(JupyterEvent("wss_close", terminal=terminal))
        return ws

    async def _pty_session(self, ws, terminal):
        """Terminado's protocol over a real shell: "setup" first, then
        "stdin"/"set_size" in and "stdout" out; at EOF/EIO on the master,
        "disconnect" and close. The client leaving does not end the shell."""
        shell = self._pty_shells.get(terminal)
        if shell is None:
            home = Path(self._tempdir.name) / f"home-{terminal}"
            home.mkdir(exist_ok=True)
            shell = self._pty_shells[terminal] = _PtyShell(str(home))
            with self._state_lock:
                self._pty_markers.add(shell.marker)
        await ws.send_json(["setup", {}])

        async def pump_output():
            while (text := await shell.read()) is not None:
                await ws.send_json(["stdout", text])
                self.transcript.add(
                    JupyterEvent("wss_sent", terminal=terminal, message=["stdout", text])
                )
            await ws.send_json(["disconnect", 1])
            await ws.close()

        output = asyncio.ensure_future(pump_output())
        try:
            async for message in ws:
                if message.type == WSMsgType.PING:
                    await ws.pong(message.data)
                    continue
                if message.type != WSMsgType.TEXT:
                    continue
                try:
                    payload = json.loads(message.data)
                except (TypeError, ValueError):
                    continue
                self.transcript.add(
                    JupyterEvent("wss_received", terminal=terminal, message=payload)
                )
                if not isinstance(payload, list) or not payload:
                    continue
                if payload[0] == "stdin" and len(payload) == 2:
                    shell.write(payload[1])
                elif payload[0] == "set_size" and len(payload) >= 3:
                    shell.resize(int(payload[1]), int(payload[2]))
        finally:
            if not output.done():
                output.cancel()
            await asyncio.gather(output, return_exceptions=True)

    def request(self, method, path, headers=None, body=b""):
        connection = HTTPSConnection(
            self.host, self.port, context=self.client_ssl_context, timeout=2
        )
        connection.request(method, path, body=body, headers=headers or {})
        response = connection.getresponse()
        data = response.read()
        result_headers = {}
        for key, value in response.getheaders():
            key = key.lower()
            if key == "set-cookie":
                result_headers.setdefault(key, []).append(value)
            else:
                result_headers[key] = value
        connection.close()
        return SimpleNamespace(status=response.status, headers=result_headers, body=data)

    def open_tls(self, hostname):
        raw = socket.create_connection((self.host, self.port), timeout=2)
        return self.client_ssl_context.wrap_socket(raw, server_hostname=hostname)

    def open_plain_http(self):
        raw = socket.create_connection((self.host, self.port), timeout=0.2)
        try:
            raw.sendall(b"GET / HTTP/1.1\r\nHost: localhost\r\n\r\n")
            return raw.recv(1)
        finally:
            raw.close()

    def websocket(self, terminal, headers, origin):
        try:
            client = self.connect_websocket(terminal, headers, origin)
        except RuntimeError as error:
            return int(str(error))
        client.close()
        return 101

    def connect_websocket(self, terminal, headers, origin):
        raw = socket.create_connection((self.host, self.port), timeout=2)
        sock = self.client_ssl_context.wrap_socket(raw, server_hostname=self.host)
        key = base64.b64encode(b"0123456789abcdef").decode()
        request_headers = {
            "Host": f"{self.host}:{self.port}",
            "Origin": origin,
            **headers,
            "Upgrade": "websocket",
            "Connection": "Upgrade",
            "Sec-WebSocket-Key": key,
            "Sec-WebSocket-Version": "13",
        }
        head = (
            f"GET {self._base_path}/terminals/websocket/{terminal} HTTP/1.1\r\n"
            + "".join(f"{key}: {value}\r\n" for key, value in request_headers.items())
            + "\r\n"
        )
        sock.sendall(head.encode())
        response = _read_http_response(sock)
        if response.status != 101:
            sock.close()
            raise RuntimeError(str(response.status))
        return _WebSocketClient(sock)
