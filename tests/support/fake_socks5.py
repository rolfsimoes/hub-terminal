"""A small, deterministic SOCKS5 server restricted to loopback targets."""

from __future__ import annotations

import select
import socket
import threading
import time
from dataclasses import dataclass


@dataclass(frozen=True)
class SocksConnectRecord:
    order: int
    negotiation: bytes
    command: int | None
    address_type: int | None
    hostname: str | None
    address: str | None
    port: int | None
    result: int


class FakeSocks5Server:
    """Threaded SOCKS5 CONNECT relay for the local integration-test stack."""

    host = "127.0.0.1"

    def __init__(self, timeout=0.25):
        self.port: int | None = None
        self.timeout = timeout
        self.ready = threading.Event()
        self.transcript: list[SocksConnectRecord] = []
        self._listener = None
        self._acceptor = None
        self._workers: set[threading.Thread] = set()
        self._clients: set[socket.socket] = set()
        self._upstreams: set[socket.socket] = set()
        self._lock = threading.RLock()
        self._stopping = threading.Event()
        self._scenario = {}

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *_):
        self.stop()

    @property
    def worker_count(self):
        with self._lock:
            return len(self._workers)

    def start(self):
        if self._acceptor and self._acceptor.is_alive():
            raise RuntimeError("FakeSocks5Server ja esta iniciado")
        self._stopping.clear()
        self.ready.clear()
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind((self.host, 0))
        listener.listen()
        listener.settimeout(0.1)
        self._listener = listener
        self.port = listener.getsockname()[1]
        self._acceptor = threading.Thread(target=self._accept, name="fake-socks5", daemon=True)
        self._acceptor.start()
        self.ready.set()

    def stop(self):
        self._stopping.set()
        if self._listener:
            self._close(self._listener)
            self._listener = None
        with self._lock:
            sockets = [*self._clients, *self._upstreams]
            workers = list(self._workers)
        for item in sockets:
            self._close(item)
        if self._acceptor:
            self._acceptor.join(2)
            self._acceptor = None
        for worker in workers:
            worker.join(2)
        self.port = None

    def reset(self, scenario=None):
        with self._lock:
            self.transcript.clear()
            self._scenario = dict(scenario or {})

    def wait_idle(self, timeout=2.0):
        deadline = time.monotonic() + timeout
        while self.worker_count:
            if time.monotonic() >= deadline:
                raise TimeoutError("FakeSocks5Server did not become idle")
            time.sleep(0.005)

    @staticmethod
    def encode_reply(result, address="127.0.0.1", port=0):
        return (
            b"\x05"
            + bytes([result])
            + b"\x00\x01"
            + socket.inet_aton(address)
            + port.to_bytes(2, "big")
        )

    def _accept(self):
        while not self._stopping.is_set():
            try:
                client, _ = self._listener.accept()
            except (TimeoutError, OSError):
                continue
            client.settimeout(self.timeout)
            worker = threading.Thread(
                target=self._handle, args=(client,), name="fake-socks5-client", daemon=True
            )
            with self._lock:
                self._clients.add(client)
                self._workers.add(worker)
            worker.start()

    def _handle(self, client):
        upstream = None
        negotiation = b""
        command = atyp = port = None
        hostname = address = None
        result = 1
        try:
            header = self._exactly(client, 2)
            if header is None:
                return
            version, count = header
            methods = self._exactly(client, count)
            negotiation = header + (methods or b"")
            if version != 5 or methods is None:
                return
            if not count or 0 not in methods:
                client.sendall(b"\x05\xff")
                result = 1
                return
            if self._scenario.get("refuse_negotiation"):
                client.sendall(b"\x05\xff")
                result = 1
                return
            client.sendall(b"\x05\x00")
            request = self._exactly(client, 4)
            if request is None:
                return
            version, command, reserved, atyp = request
            if version != 5 or reserved != 0:
                return
            try:
                hostname, address, port = self._parse_destination(client, atyp)
            except ValueError:
                result = 8
                client.sendall(self.encode_reply(result))
                return
            if command != 1:
                result = 7
                client.sendall(self.encode_reply(result))
                return
            if not self._allowed(hostname, address):
                result = 2
                client.sendall(self.encode_reply(result))
                return
            if "connect_refusal" in self._scenario:
                result = self._scenario["connect_refusal"]
                client.sendall(self.encode_reply(result))
                return
            target = address or hostname
            try:
                upstream = socket.create_connection((target, port), timeout=self.timeout)
            except ConnectionRefusedError:
                result = 5
                client.sendall(self.encode_reply(result))
                return
            except OSError:
                result = 1
                client.sendall(self.encode_reply(result))
                return
            upstream.setblocking(False)
            client.setblocking(False)
            with self._lock:
                self._upstreams.add(upstream)
            result = 0
            client.sendall(self.encode_reply(0))
            if self._scenario.get("disconnect_after_connect"):
                return
            self._relay(client, upstream)
        except (TimeoutError, ConnectionError, OSError, ValueError):
            pass
        finally:
            self._record(negotiation, command, atyp, hostname, address, port, result)
            if upstream:
                with self._lock:
                    self._upstreams.discard(upstream)
                self._close(upstream)
            with self._lock:
                self._clients.discard(client)
                self._workers.discard(threading.current_thread())
            self._close(client)

    def _parse_destination(self, client, atyp):
        if atyp == 1:
            address = socket.inet_ntoa(self._need(client, 4))
            return None, address, int.from_bytes(self._need(client, 2), "big")
        if atyp == 4:
            address = socket.inet_ntop(socket.AF_INET6, self._need(client, 16))
            return None, address, int.from_bytes(self._need(client, 2), "big")
        if atyp == 3:
            length = self._need(client, 1)[0]
            hostname = self._need(client, length).decode("idna") if length else ""
            return hostname, None, int.from_bytes(self._need(client, 2), "big")
        raise ValueError("unknown address type")

    def _relay(self, client, upstream):
        readers = [client, upstream]
        while readers and not self._stopping.is_set():
            readable, _, _ = select.select(readers, [], [], 0.1)
            for source in readable:
                target = upstream if source is client else client
                try:
                    data = source.recv(65536)
                except (BlockingIOError, InterruptedError):
                    continue
                if not data:
                    readers.remove(source)
                    try:
                        target.shutdown(socket.SHUT_WR)
                    except OSError:
                        pass
                    continue
                target.sendall(data)

    @staticmethod
    def _allowed(hostname, address):
        return (
            hostname is not None and hostname.lower() in {"localhost", "127.0.0.1"}
        ) or address in {"127.0.0.1", "::1"}

    @staticmethod
    def _close(sock):
        try:
            sock.close()
        except OSError:
            pass

    @staticmethod
    def _exactly(sock, size):
        data = bytearray()
        while len(data) < size:
            try:
                block = sock.recv(size - len(data))
            except TimeoutError:
                return None
            if not block:
                return None
            data.extend(block)
        return bytes(data)

    def _need(self, sock, size):
        data = self._exactly(sock, size)
        if data is None:
            raise ConnectionError("entrada SOCKS5 truncada")
        return data

    def _record(self, negotiation, command, atyp, hostname, address, port, result):
        with self._lock:
            self.transcript.append(
                SocksConnectRecord(
                    len(self.transcript) + 1,
                    negotiation,
                    command,
                    atyp,
                    hostname,
                    address,
                    port,
                    result,
                )
            )
