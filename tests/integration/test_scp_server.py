"""SCP against a Jupyter contents API through `hubterm scp-server`.

File bytes move through `GET /files` and `PUT /api/contents` on the fake
Jupyter Server. The client is `asyncssh.scp`, the same package the SSH
bridge uses, plus the OpenSSH `scp` client where it is installed.
"""

import asyncio
import base64
import contextvars
import hashlib
import json
import os
import secrets
import shutil
import subprocess
import tracemalloc

import pytest
from hubclient.contents import CHUNK_SIZE

from hubterm import cli
from tests.support.fake_jupyter import TOKEN

pytestmark = pytest.mark.integration

HAS_OPENSSH_SCP = shutil.which("scp") is not None
_CLIENT_KEY = contextvars.ContextVar("hubterm_scp_test_client_key")


def _client_authorized(asyncssh, directory):
    client_key = directory / "client_key"
    authorized = directory / "authorized_keys"
    key = asyncssh.generate_private_key("ssh-ed25519")
    key.write_private_key(str(client_key))
    client_key.chmod(0o600)
    public = key.export_public_key()
    authorized.write_bytes(public if isinstance(public, bytes) else public.encode())
    authorized.chmod(0o600)
    return client_key, authorized


def _scp_args(fake_jupyter, host_key, authorized_keys):
    return cli.build_parser().parse_args(
        [
            "scp-server",
            "--base-url",
            fake_jupyter.base_url,
            "--insecure-tls",
            "--timeout",
            "2",
            "--host-key",
            str(host_key),
            "--authorized-keys",
            str(authorized_keys),
            "--listen-host",
            "127.0.0.1",
            "--listen-port",
            "0",
        ]
    )


@pytest.fixture
async def scp_port(fake_jupyter, tmp_path, monkeypatch):
    asyncssh = pytest.importorskip("asyncssh")
    monkeypatch.setenv("JUPYTER_TOKEN", TOKEN)
    monkeypatch.delenv("JUPYTER_SOCKS_HOST", raising=False)
    monkeypatch.delenv("JUPYTER_SOCKS_PORT", raising=False)
    host_key = tmp_path / "host_key"
    asyncssh.generate_private_key("ssh-ed25519").write_private_key(str(host_key))
    client_key, authorized = _client_authorized(asyncssh, tmp_path)
    args = _scp_args(fake_jupyter, host_key, authorized)
    acceptor = await cli._start_scp_server(args)
    token = _CLIENT_KEY.set(str(client_key))
    try:
        yield acceptor.get_port()
    finally:
        _CLIENT_KEY.reset(token)
        acceptor.close()
        await acceptor.wait_closed()


def connect(asyncssh, port):
    return asyncssh.connect(
        "127.0.0.1",
        port,
        username="scp",
        known_hosts=None,
        client_keys=[_CLIENT_KEY.get()],
        agent_path=None,
    )


@pytest.fixture
async def openssh_scp(fake_jupyter, tmp_path, monkeypatch):
    """Listen with a real authorized key so the OpenSSH `scp` client can auth."""
    asyncssh = pytest.importorskip("asyncssh")
    monkeypatch.setenv("JUPYTER_TOKEN", TOKEN)
    monkeypatch.delenv("JUPYTER_SOCKS_HOST", raising=False)
    monkeypatch.delenv("JUPYTER_SOCKS_PORT", raising=False)
    host_key = tmp_path / "openssh_host_key"
    client_key = tmp_path / "openssh_client_key"
    authorized = tmp_path / "authorized_keys"
    asyncssh.generate_private_key("ssh-ed25519").write_private_key(str(host_key))
    key = asyncssh.generate_private_key("ssh-ed25519")
    key.write_private_key(str(client_key))
    os.chmod(client_key, 0o600)
    authorized.write_bytes(key.export_public_key())
    os.chmod(authorized, 0o600)
    args = _scp_args(fake_jupyter, host_key, authorized_keys=authorized)
    acceptor = await cli._start_scp_server(args)
    try:
        yield {
            "port": acceptor.get_port(),
            "client_key": client_key,
            "workdir": tmp_path,
        }
    finally:
        acceptor.close()
        await acceptor.wait_closed()


def _openssh_scp_blocking(port, client_key, *extra, sources, destination, timeout=60):
    # -F /dev/null avoids broken system ssh_config.d includes in some environments.
    command = [
        "scp",
        *extra,
        "-F",
        "/dev/null",
        "-i",
        str(client_key),
        "-P",
        str(port),
        "-o",
        "IdentitiesOnly=yes",
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        "UserKnownHostsFile=/dev/null",
        "-o",
        "BatchMode=yes",
        "-o",
        "PasswordAuthentication=no",
        *sources,
        destination,
    ]
    try:
        subprocess.run(command, check=True, timeout=timeout, capture_output=True)
    except subprocess.CalledProcessError as error:
        stderr = error.stderr.decode() if isinstance(error.stderr, bytes) else error.stderr
        raise AssertionError(f"scp failed ({error.returncode}): {stderr}") from error


async def _openssh_scp(port, client_key, *extra, sources, destination, timeout=60):
    # Must not block the event loop: the asyncssh server answers on this loop.
    await asyncio.to_thread(
        _openssh_scp_blocking,
        port,
        client_key,
        *extra,
        sources=sources,
        destination=destination,
        timeout=timeout,
    )


@pytest.mark.skipif(not HAS_OPENSSH_SCP, reason="OpenSSH scp not installed")
@pytest.mark.timeout(60)
async def test_openssh_scp_default_sftp_round_trips_two_mib(fake_jupyter, openssh_scp):
    """OpenSSH scp without -O (SFTP) plus pipelined writes must preserve bytes."""
    size = 2 * 1024 * 1024
    original = secrets.token_bytes(size)
    source = openssh_scp["workdir"] / "up.bin"
    destination = openssh_scp["workdir"] / "down.bin"
    source.write_bytes(original)
    port = openssh_scp["port"]
    key = openssh_scp["client_key"]
    await _openssh_scp(
        port,
        key,
        "-X",
        "nrequests=64",
        "-X",
        "buffer=32k",
        sources=[str(source)],
        destination="scp@127.0.0.1:sftp-two.bin",
    )
    await _openssh_scp(
        port,
        key,
        "-X",
        "nrequests=64",
        "-X",
        "buffer=32k",
        sources=["scp@127.0.0.1:sftp-two.bin"],
        destination=str(destination),
    )
    assert destination.read_bytes() == original
    assert fake_jupyter.file_bytes("sftp-two.bin") == original


@pytest.mark.skipif(not HAS_OPENSSH_SCP, reason="OpenSSH scp not installed")
@pytest.mark.timeout(30)
async def test_openssh_scp_dash_p_succeeds_and_preserves_bytes(fake_jupyter, openssh_scp):
    """scp -p must not fail; Contents ignores mode/mtime (setstat is a no-op)."""
    original = secrets.token_bytes(4096)
    source = openssh_scp["workdir"] / "preserve.bin"
    destination = openssh_scp["workdir"] / "preserve.down"
    source.write_bytes(original)
    source.chmod(0o640)
    port = openssh_scp["port"]
    key = openssh_scp["client_key"]
    await _openssh_scp(
        port,
        key,
        "-p",
        sources=[str(source)],
        destination="scp@127.0.0.1:preserve.bin",
    )
    await _openssh_scp(
        port,
        key,
        "-p",
        sources=["scp@127.0.0.1:preserve.bin"],
        destination=str(destination),
    )
    assert destination.read_bytes() == original
    assert fake_jupyter.file_bytes("preserve.bin") == original


@pytest.mark.skipif(not HAS_OPENSSH_SCP, reason="OpenSSH scp not installed")
@pytest.mark.timeout(30)
async def test_openssh_scp_legacy_dash_p_download_writes_bytes(fake_jupyter, openssh_scp):
    """Legacy scp -O -p must still deliver file bytes (needs atime/mtime on stat)."""
    original = secrets.token_bytes(4096)
    source = openssh_scp["workdir"] / "legacy-p.bin"
    destination = openssh_scp["workdir"] / "legacy-p.down"
    source.write_bytes(original)
    port = openssh_scp["port"]
    key = openssh_scp["client_key"]
    await _openssh_scp(
        port,
        key,
        "-O",
        sources=[str(source)],
        destination="scp@127.0.0.1:legacy-p.bin",
    )
    await _openssh_scp(
        port,
        key,
        "-O",
        "-p",
        sources=["scp@127.0.0.1:legacy-p.bin"],
        destination=str(destination),
    )
    assert destination.exists()
    assert destination.read_bytes() == original
    assert fake_jupyter.file_bytes("legacy-p.bin") == original


async def test_scp_round_trip_preserves_binary_bytes(fake_jupyter, scp_port, tmp_path):
    asyncssh = pytest.importorskip("asyncssh")
    original = b"\0\r\n" + bytes(range(256)) + b"\n\0"
    source = tmp_path / "source.bin"
    source.write_bytes(original)
    destination = tmp_path / "destination.bin"
    async with connect(asyncssh, scp_port) as connection:
        await asyncssh.scp(str(source), (connection, "blob.bin"))
        await asyncssh.scp((connection, "blob.bin"), str(destination))
    assert destination.read_bytes() == original
    assert fake_jupyter.file_bytes("blob.bin") == original
    http = [(event.method, event.path) for event in fake_jupyter.transcript.http]
    assert ("PUT", "/user/test/api/contents/blob.bin") in http
    assert ("GET", "/user/test/files/blob.bin") in http


async def test_scp_downloads_a_file_already_on_the_server(fake_jupyter, scp_port, tmp_path):
    asyncssh = pytest.importorskip("asyncssh")
    payload = b"already-there\n"
    fake_jupyter.reset({"files": {"seed.txt": payload}})
    destination = tmp_path / "seed.txt"
    async with connect(asyncssh, scp_port) as connection:
        await asyncssh.scp((connection, "seed.txt"), str(destination))
    assert destination.read_bytes() == payload


def _traced_to_hubterm(snapshot):
    """Bytes whose allocation stack passes through the listener.

    The fake Jupyter server keeps the response in an asyncio SSL buffer. That
    stack goes through aiohttp, not through hubterm, so it is not counted.
    """
    marker = f"{os.sep}hubterm{os.sep}"
    total = 0
    for stat in snapshot.statistics("traceback"):
        if any(marker in frame.filename for frame in stat.traceback):
            total += stat.size
    return total


@pytest.mark.timeout(30)
async def test_scp_download_does_not_keep_the_file_in_memory(fake_jupyter, scp_port, tmp_path):
    """The listener must not allocate a second copy of the file while sending it.

    The payload exists before tracing starts. Samples during the transfer count
    only blocks allocated under hubterm. Joining the HTTP body would trace at
    least `size` new bytes there.
    """
    asyncssh = pytest.importorskip("asyncssh")
    size = 8 * 1024 * 1024
    payload = bytes(size)
    digest = hashlib.sha256(payload).digest()
    fake_jupyter.reset({"files": {"big.bin": payload}})
    destination = tmp_path / "big.bin"
    samples = []
    step = 1024 * 1024

    def progress(_src, _dst, offset, _total):
        bucket = offset // step
        if any(seen == bucket for seen, _total_bytes in samples):
            return
        snapshot = tracemalloc.take_snapshot()
        samples.append((bucket, _traced_to_hubterm(snapshot)))

    tracemalloc.start(25)
    try:
        async with connect(asyncssh, scp_port) as connection:
            await asyncssh.scp(
                (connection, "big.bin"),
                str(destination),
                block_size=32 * 1024,
                progress_handler=progress,
            )
    finally:
        tracemalloc.stop()
    assert samples, "download produced no progress samples"
    peak = max(total for _bucket, total in samples)
    assert peak < size // 4, f"listener traced {peak} bytes for a {size}-byte file"
    with destination.open("rb") as handle:
        assert hashlib.file_digest(handle, "sha256").digest() == digest


async def test_scp_upload_of_an_empty_file(fake_jupyter, scp_port, tmp_path):
    asyncssh = pytest.importorskip("asyncssh")
    source = tmp_path / "empty"
    source.write_bytes(b"")
    async with connect(asyncssh, scp_port) as connection:
        await asyncssh.scp(str(source), (connection, "empty.bin"))
    assert fake_jupyter.file_bytes("empty.bin") == b""


async def test_scp_recursive_copy_round_trips_a_directory(fake_jupyter, scp_port, tmp_path):
    asyncssh = pytest.importorskip("asyncssh")
    source = tmp_path / "src"
    nested = source / "nested"
    nested.mkdir(parents=True)
    (source / "one.txt").write_bytes(b"one\n")
    (nested / "two.bin").write_bytes(b"\0two")
    copied = tmp_path / "copied"
    async with connect(asyncssh, scp_port) as connection:
        await asyncssh.scp(str(source), (connection, "tree"), recurse=True)
        await asyncssh.scp((connection, "tree"), str(copied), recurse=True)
    assert (copied / "one.txt").read_bytes() == b"one\n"
    assert (copied / "nested" / "two.bin").read_bytes() == b"\0two"
    assert fake_jupyter.file_bytes("tree/one.txt") == b"one\n"
    assert fake_jupyter.file_bytes("tree/nested/two.bin") == b"\0two"


async def test_scp_of_a_missing_file_writes_nothing(fake_jupyter, scp_port, tmp_path):
    asyncssh = pytest.importorskip("asyncssh")
    destination = tmp_path / "missing.bin"
    async with connect(asyncssh, scp_port) as connection:
        with pytest.raises(asyncssh.SFTPFailure, match="No matches found"):
            await asyncssh.scp((connection, "missing.bin"), str(destination))
    assert not destination.exists()
    asked = [
        event
        for event in fake_jupyter.transcript.http
        if event.method == "GET" and event.path == "/user/test/api/contents/missing.bin"
    ]
    assert asked


def _put_chunks(fake_jupyter, name):
    puts = [
        event
        for event in fake_jupyter.transcript.http
        if event.method == "PUT" and event.path == f"/user/test/api/contents/{name}"
    ]
    return [json.loads(event.body) for event in puts]


async def _round_trip_bytes(scp_port, tmp_path, name, original):
    asyncssh = pytest.importorskip("asyncssh")
    source = tmp_path / f"{name}.src"
    destination = tmp_path / f"{name}.dst"
    source.write_bytes(original)
    async with connect(asyncssh, scp_port) as connection:
        await asyncssh.scp(str(source), (connection, name))
        await asyncssh.scp((connection, name), str(destination))
    return destination.read_bytes()


async def test_scp_upload_at_most_one_mib_has_no_chunk_field(fake_jupyter, scp_port, tmp_path):
    original = secrets.token_bytes(CHUNK_SIZE)
    assert await _round_trip_bytes(scp_port, tmp_path, "exact.bin", original) == original
    assert fake_jupyter.file_bytes("exact.bin") == original
    bodies = _put_chunks(fake_jupyter, "exact.bin")
    assert len(bodies) == 1
    assert "chunk" not in bodies[0]


async def test_scp_upload_of_two_mib_uses_chunks_1_and_minus_1(fake_jupyter, scp_port, tmp_path):
    original = secrets.token_bytes(2 * CHUNK_SIZE)
    assert await _round_trip_bytes(scp_port, tmp_path, "two.bin", original) == original
    assert fake_jupyter.file_bytes("two.bin") == original
    bodies = _put_chunks(fake_jupyter, "two.bin")
    assert [body["chunk"] for body in bodies] == [1, -1]
    assert all(body["format"] == "base64" for body in bodies)


@pytest.mark.timeout(30)
async def test_scp_upload_of_ten_mib_sends_ten_contents_chunks(fake_jupyter, scp_port, tmp_path):
    original = secrets.token_bytes(10 * CHUNK_SIZE)
    assert await _round_trip_bytes(scp_port, tmp_path, "ten.bin", original) == original
    assert fake_jupyter.file_bytes("ten.bin") == original
    bodies = _put_chunks(fake_jupyter, "ten.bin")
    assert [body["chunk"] for body in bodies] == [*range(1, 10), -1]
    joined = b"".join(base64.b64decode(body["content"]) for body in bodies)
    assert joined == original
