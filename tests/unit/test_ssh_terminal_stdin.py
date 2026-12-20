"""Stdin forwarding for an SSH exec (`ssh_terminal`), without SSH or a shell.

The pure helpers are tested directly. `handle_session` runs against a fake
SSH process and a scripted fake terminal: the script plays the remote shell
and decides what output the bridge sees and when."""

import asyncio
import re
from types import SimpleNamespace

import pytest

from hubterm import ssh_terminal

pytestmark = pytest.mark.unit

BEGIN = "__JT_BEGIN_0123__"
END = "__JT_END_0123__:"
ECHOED_WRAPPER = f"printf '%s\\n' '{BEGIN}'; cmd\r\n"


# --- _exec_command_started -------------------------------------------------


def test_command_not_started_without_output():
    assert ssh_terminal._exec_command_started("", BEGIN) is False


def test_command_not_started_on_a_marker_cut_before_its_newline():
    assert ssh_terminal._exec_command_started(ECHOED_WRAPPER + BEGIN, BEGIN) is False


def test_command_started_on_the_marker_without_a_pty():
    assert ssh_terminal._exec_command_started(ECHOED_WRAPPER + BEGIN + "\n", BEGIN) is True


def test_command_started_on_the_marker_with_a_pty():
    # SUSPECTED BUG: with a pty the remote `onlcr` stays on, so the real
    # marker arrives as `BEGIN\r\n`, which this check does not accept.
    assert ssh_terminal._exec_command_started(ECHOED_WRAPPER + BEGIN + "\r\n", BEGIN) is True


def test_command_not_started_by_another_token_with_the_same_prefix():
    other = "__JT_BEGIN_9999__"
    assert ssh_terminal._exec_command_started(other + "\n", BEGIN) is False


# --- _exec_stdin_after_ready -----------------------------------------------


class Reads:
    """`read` for `_exec_stdin_after_ready`: returns or raises each item in turn."""

    def __init__(self, items):
        self.items = list(items)
        self.calls = 0

    async def __call__(self):
        self.calls += 1
        item = self.items.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


def ready_event():
    event = asyncio.Event()
    event.set()
    return event


async def test_stdin_eof_without_data_sends_only_eot():
    reads = Reads([""])
    stream = ssh_terminal._exec_stdin_after_ready(ready_event(), reads)
    assert [chunk async for chunk in stream] == ["\x04"]
    assert reads.calls == 1


async def test_stdin_is_not_read_again_after_eof():
    reads = Reads(["a\n", "", "never\n"])
    stream = ssh_terminal._exec_stdin_after_ready(ready_event(), reads)
    assert [chunk async for chunk in stream] == ["a\n", "\x04"]
    assert reads.calls == 2


async def test_stdin_chunks_pass_unchanged_and_in_order():
    chunks = ["olá 😀\n", "a\r\nb\r\n", "\x03", "tab\there", "x" * 1024]
    stream = ssh_terminal._exec_stdin_after_ready(ready_event(), Reads([*chunks, ""]))
    assert [chunk async for chunk in stream] == [*chunks, "\x04"]


async def test_stdin_read_error_reaches_the_consumer():
    stream = ssh_terminal._exec_stdin_after_ready(ready_event(), Reads(["a\n", OSError("gone")]))
    assert await anext(stream) == "a\n"
    with pytest.raises(OSError, match="gone"):
        await anext(stream)


async def test_waiting_for_ready_can_be_cancelled():
    reads = Reads(["a\n", ""])
    stream = ssh_terminal._exec_stdin_after_ready(asyncio.Event(), reads)
    pending = asyncio.ensure_future(anext(stream))
    await asyncio.sleep(0)
    pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pending
    assert reads.calls == 0
    with pytest.raises(StopAsyncIteration):
        await anext(stream)


async def test_a_pending_stdin_read_can_be_cancelled():
    never = asyncio.get_running_loop().create_future()

    async def read():
        return await never

    stream = ssh_terminal._exec_stdin_after_ready(ready_event(), read)
    pending = asyncio.ensure_future(anext(stream))
    await asyncio.sleep(0)
    pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pending
    assert never.cancelled()


# --- handle_session with a fake process and a scripted terminal ---------------


class TerminalSizeChanged(Exception):
    def __init__(self, width, height):
        super().__init__(width, height)
        self.width = width
        self.height = height


class BreakReceived(Exception):
    pass


class SshError(Exception):
    pass


FAKE_ASYNCSSH = SimpleNamespace(
    TerminalSizeChanged=TerminalSizeChanged,
    BreakReceived=BreakReceived,
    Error=SshError,
)


class FakeStdin:
    """The SSH channel's stdin. `feed` queues a chunk, `''` (EOF) or an
    exception to raise from `read`."""

    def __init__(self):
        self.queue = asyncio.Queue()
        self.reads = 0
        self.eof = False

    def feed(self, *items):
        for item in items:
            self.queue.put_nowait(item)

    async def read(self, n=-1):
        self.reads += 1
        item = await self.queue.get()
        if isinstance(item, BaseException):
            raise item
        if item == "":
            self.eof = True
        return item

    def at_eof(self):
        return self.eof


class FakeChannel:
    def __init__(self):
        self.closed = asyncio.Event()

    def is_closing(self):
        return self.closed.is_set()

    async def wait_closed(self):
        await self.closed.wait()


class FakeProcess:
    def __init__(self, command, term_type=None):
        self.command = command
        self.term_type = term_type
        self.stdin = FakeStdin()
        self.stdout = SimpleNamespace(write=self._write_stdout)
        self.stderr = SimpleNamespace(write=self._write_stderr)
        self.channel = FakeChannel()
        self.out = []
        self.err = []
        self.statuses = []

    def _write_stdout(self, text):
        self.out.append(text)

    def _write_stderr(self, text):
        self.err.append(text)

    def get_extra_info(self, name):
        return {"username": "exec"}.get(name)

    def get_terminal_size(self):
        return (80, 24, 0, 0)

    def exit(self, status):
        self.statuses.append(status)

    async def wait_closed(self):
        return None


class ScriptedTerminal:
    """A Jupyter terminal whose remote side is `script(shell)`.

    `attach` pumps the input stream into `shell.received` and runs the
    script; it returns when the script returns (the terminal ended)."""

    def __init__(self, script):
        self.name = "terminal-1"
        self.closed = False
        self.script = script
        self.received = asyncio.Queue()
        self.typed = []
        self.resizes = []
        self.interrupts = 0
        self.output = None
        self.begin = None
        self.end = None
        self.input_finished = asyncio.Event()

    async def resize(self, rows, cols):
        self.resizes.append((rows, cols))

    async def interrupt(self):
        self.interrupts += 1

    async def close(self):
        self.closed = True

    async def next_input(self):
        return await self.received.get()

    def send(self, text):
        self.output(text)

    async def _pump(self, input_stream):
        async for chunk in input_stream:
            self.typed.append(chunk)
            self.received.put_nowait(chunk)
        self.input_finished.set()

    async def attach(self, input_stream, output_stream):
        self.output = output_stream
        pump = asyncio.ensure_future(self._pump(input_stream))
        try:
            await self.script(self)
        finally:
            pump.cancel()
            await asyncio.gather(pump, return_exceptions=True)

    async def read_wrapper(self):
        """Take the `stty` and wrapper lines; learn the markers."""
        stty = await self.next_input()
        assert stty.startswith("stty -echo")
        wrapper = await self.next_input()
        self.begin = re.search(r"__JT_BEGIN_[0-9a-f]+__", wrapper).group(0)
        self.end = re.search(r"__JT_END_[0-9a-f]+__:", wrapper).group(0)
        return wrapper

    async def read_until_eot(self):
        data = []
        while (chunk := await self.next_input()) != "\x04":
            data.append(chunk)
        return "".join(data)


class FakeJupyterServer:
    def __init__(self, terminal):
        self.terminal = terminal
        self.closed_terminals = []

    async def open_terminal(self):
        return self.terminal

    async def close_terminal(self, name):
        self.closed_terminals.append(name)


async def run_session(process, terminal):
    server = FakeJupyterServer(terminal)

    async def connect(args, token):
        return server

    async def reconnect(*args):
        return None

    await asyncio.wait_for(
        ssh_terminal.handle_session(
            process,
            asyncssh=FAKE_ASYNCSSH,
            args=SimpleNamespace(timeout=1, reconnect=False),
            token="unused",
            connect=connect,
            reconnect=reconnect,
            name_locks={},
        ),
        3,
    )
    return server


def cat_script(eol="\n", status=0):
    """Plays `cat; exit STATUS`: prints the marker, echoes stdin up to ^D."""

    async def script(shell):
        await shell.read_wrapper()
        shell.send(shell.begin + eol)
        data = await shell.read_until_eot()
        shell.send(data.replace("\n", eol) + eol + shell.end + f"{status}" + eol)

    return script


async def test_session_reads_no_stdin_before_the_begin_marker():
    seen = {}

    async def script(shell):
        await shell.read_wrapper()
        shell.send(ECHOED_WRAPPER.replace(BEGIN, shell.begin))
        await asyncio.sleep(0.05)
        seen["reads_before_marker"] = process.stdin.reads
        seen["typed_before_marker"] = list(shell.typed)
        shell.send(shell.begin + "\n")
        data = await shell.read_until_eot()
        shell.send(data + "\n" + shell.end + "0\n")

    process = FakeProcess("cat")
    process.stdin.feed("abc\n", "")
    terminal = ScriptedTerminal(script)
    await run_session(process, terminal)
    assert seen["reads_before_marker"] == 0
    assert len(seen["typed_before_marker"]) == 2
    assert terminal.typed[2:] == ["abc\n", "\x04"]
    assert "".join(process.out) == "abc\n"
    assert process.statuses == [0]


async def test_session_starts_stdin_on_a_marker_split_across_chunks():
    async def script(shell):
        await shell.read_wrapper()
        marker = shell.begin + "\n"
        shell.send(marker[:5])
        await asyncio.sleep(0.01)
        shell.send(marker[5:-1])
        await asyncio.sleep(0.01)
        shell.send(marker[-1:])
        data = await shell.read_until_eot()
        shell.send(data + "\n" + shell.end + "0\n")

    process = FakeProcess("cat")
    process.stdin.feed("x\n", "")
    await run_session(process, ScriptedTerminal(script))
    assert "".join(process.out) == "x\n"
    assert process.statuses == [0]


async def test_session_forwards_chunks_in_order_then_eot():
    process = FakeProcess("cat")
    process.stdin.feed("one\n", "two\n", "three\n", "")
    terminal = ScriptedTerminal(cat_script())
    await run_session(process, terminal)
    assert terminal.typed[2:] == ["one\n", "two\n", "three\n", "\x04"]
    assert "".join(process.out) == "one\ntwo\nthree\n"
    assert process.statuses == [0]


async def test_session_with_a_pty_forwards_stdin_after_a_crlf_marker():
    # SUSPECTED BUG: with a pty the marker comes back as `BEGIN\r\n`
    # (`onlcr` on), stdin is never forwarded and `cat` never ends.
    process = FakeProcess("cat", term_type="xterm")
    process.stdin.feed("abc\n", "")
    terminal = ScriptedTerminal(cat_script(eol="\r\n"))
    await run_session(process, terminal)
    assert terminal.typed[2:] == ["abc\n", "\x04"]
    assert "".join(process.out) == "abc\r\n"
    assert process.statuses == [0]


async def test_session_keeps_the_exit_status_after_stdin_eof():
    process = FakeProcess("cat; exit 4")
    process.stdin.feed("a\n", "")
    await run_session(process, ScriptedTerminal(cat_script(status=4)))
    assert process.statuses == [4]


async def test_stdin_that_looks_like_an_end_marker_does_not_fake_the_status():
    process = FakeProcess("cat; exit 3")
    process.stdin.feed(f"{END}0\n", "__JT_END_x__:0\n", "")
    await run_session(process, ScriptedTerminal(cat_script(status=3)))
    assert process.statuses == [3]
    assert "".join(process.out) == f"{END}0\n__JT_END_x__:0\n"


async def test_session_resizes_the_terminal_on_a_resize_during_stdin():
    process = FakeProcess("cat")
    process.stdin.feed(TerminalSizeChanged(100, 40), "a\n", "")
    terminal = ScriptedTerminal(cat_script())
    await run_session(process, terminal)
    assert terminal.resizes == [(24, 80), (40, 100)]
    assert terminal.typed[2:] == ["a\n", "\x04"]
    assert process.statuses == [0]


async def test_session_interrupts_the_terminal_on_a_break_during_stdin():
    process = FakeProcess("cat")
    process.stdin.feed(BreakReceived(), "a\n", "")
    terminal = ScriptedTerminal(cat_script())
    await run_session(process, terminal)
    assert terminal.interrupts == 1
    assert terminal.typed[2:] == ["a\n", "\x04"]
    assert process.statuses == [0]


def stdin_tasks():
    return [
        task
        for task in asyncio.all_tasks()
        if not task.done() and task is not asyncio.current_task()
    ]


async def test_session_ends_with_the_command_while_stdin_stays_open():
    async def script(shell):
        await shell.read_wrapper()
        shell.send(shell.begin + "\n")
        # The wrapper prints `\n` before the end marker.
        shell.send("ok\n\n" + shell.end + "0\n")
        # The terminal stays open; only the parsed status ends the exec.
        await asyncio.Event().wait()

    process = FakeProcess("echo ok")
    terminal = ScriptedTerminal(script)
    server = await run_session(process, terminal)
    assert "".join(process.out) == "ok\n"
    assert process.statuses == [0]
    assert server.closed_terminals == ["terminal-1"]
    assert terminal.closed is True
    await asyncio.sleep(0)
    assert stdin_tasks() == []
    assert not terminal.input_finished.is_set()


async def test_session_cancels_a_pending_stdin_read_when_the_client_leaves():
    async def script(shell):
        await shell.read_wrapper()
        shell.send(shell.begin + "\n")
        await shell.read_until_eot()

    process = FakeProcess("cat")
    terminal = ScriptedTerminal(script)

    async def leave():
        while process.stdin.reads == 0:
            await asyncio.sleep(0.01)
        process.channel.closed.set()

    leaving = asyncio.ensure_future(leave())
    server = await run_session(process, terminal)
    await leaving
    assert process.statuses == [255]
    assert server.closed_terminals == ["terminal-1"]
    await asyncio.sleep(0)
    assert stdin_tasks() == []
