"""`ssh-server` exec with the client's stdin, against a real shell on a
real PTY (the fake's `pty_shell` scenario).

Contract (README "Exec semantics"): the client's stdin is typed into the
terminal after the exec wrapper, with echo off; at stdin EOF the bridge
sends `^D` and the command sees end of input; control bytes are still
interpreted by the remote pty."""

import asyncio
import gc
import logging
import re
import sys

import pytest

from tests.integration.test_ssh_exec import (
    eventually,
    pty_shells,
    read_all,
    record_exit_statuses,
    run_with_timeout,
    running_handlers,
    shell_input,
    shell_output,
    ssh_bridge,
    ssh_connect,
)

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not sys.platform.startswith("linux"), reason="needs a Linux PTY"),
]

BEGIN_RE = re.compile(r"__JT_BEGIN_[0-9a-f]{32}__")


async def run_exec(fake_jupyter, tmp_path, monkeypatch, command, **run_kwargs):
    asyncssh = pytest.importorskip("asyncssh")
    async with pty_shells(fake_jupyter):
        async with ssh_bridge(fake_jupyter, tmp_path, monkeypatch) as port:
            async with ssh_connect(asyncssh, port) as connection:
                return await run_with_timeout(connection.run(command, **run_kwargs), "exec")


async def test_stdin_is_typed_only_after_the_command_started(fake_jupyter, tmp_path, monkeypatch):
    asyncssh = pytest.importorskip("asyncssh")
    async with pty_shells(fake_jupyter):
        async with ssh_bridge(fake_jupyter, tmp_path, monkeypatch) as port:
            async with ssh_connect(asyncssh, port) as connection:
                # The client writes stdin at once, before the shell is ready.
                result = await run_with_timeout(connection.run("cat", input="jt_in\n"), "exec")
        begin = BEGIN_RE.search(shell_input(fake_jupyter)).group(0)
        events = list(fake_jupyter.transcript.events)
    assert result.exit_status == 0
    assert result.stdout == "jt_in\n"
    output = ""
    for event in events:
        if event.kind == "wss_sent":
            output += event.message[1]
        elif event.kind == "wss_received" and event.message[:1] == ["stdin"]:
            if "jt_in" in event.message[1]:
                assert begin + "\n" in output
                break
    else:
        pytest.fail("the stdin line never reached the terminal")


async def test_stdin_written_in_pieces_arrives_in_order(fake_jupyter, tmp_path, monkeypatch):
    asyncssh = pytest.importorskip("asyncssh")
    async with pty_shells(fake_jupyter):
        async with ssh_bridge(fake_jupyter, tmp_path, monkeypatch) as port:
            async with ssh_connect(asyncssh, port) as connection:
                process = await connection.create_process("cat; exit 6")
                for piece in ("one\n", "two\n", "thr", "ee\n"):
                    process.stdin.write(piece)
                    await asyncio.sleep(0.05)
                process.stdin.write_eof()
                output = await run_with_timeout(read_all(process.stdout), "exec output")
                completed = await run_with_timeout(process.wait(), "exec")
    assert output == "one\ntwo\nthree\n"
    assert completed.exit_status == 6


async def test_large_multi_line_stdin_arrives_whole(fake_jupyter, tmp_path, monkeypatch):
    lines = [f"line {index:05d} " + "x" * 40 + "\n" for index in range(2000)]
    data = "".join(lines)
    result = await run_exec(fake_jupyter, tmp_path, monkeypatch, "wc -l -c", input=data)
    assert result.exit_status == 0
    assert result.stdout.split() == [str(len(lines)), str(len(data))]


async def test_utf8_text_on_stdin_round_trips(fake_jupyter, tmp_path, monkeypatch):
    text = "olá 😀 ünïcode\n"
    result = await run_exec(fake_jupyter, tmp_path, monkeypatch, "cat", input=text)
    assert result.exit_status == 0
    assert result.stdout == text


async def test_eof_without_any_stdin_gives_the_command_eof(fake_jupyter, tmp_path, monkeypatch):
    asyncssh = pytest.importorskip("asyncssh")
    async with pty_shells(fake_jupyter):
        async with ssh_bridge(fake_jupyter, tmp_path, monkeypatch) as port:
            async with ssh_connect(asyncssh, port) as connection:
                # `run(input="")` would send no EOF at all.
                process = await connection.create_process("cat; echo jt_done")
                process.stdin.write_eof()
                output = await run_with_timeout(read_all(process.stdout), "exec output")
                completed = await run_with_timeout(process.wait(), "exec")
    assert completed.exit_status == 0
    assert output == "jt_done\n"


async def test_stdin_closed_early_ends_the_second_read(fake_jupyter, tmp_path, monkeypatch):
    command = 'read a; read b; echo "a=$a b=$b"; exit 5'
    result = await run_exec(fake_jupyter, tmp_path, monkeypatch, command, input="1\n")
    assert result.exit_status == 5
    assert result.stdout == "a=1 b=\n"


async def test_exit_status_comes_through_after_stdin_eof(fake_jupyter, tmp_path, monkeypatch):
    command = "cat >/dev/null; exit 4"
    result = await run_exec(fake_jupyter, tmp_path, monkeypatch, command, input="a\nb\n")
    assert result.exit_status == 4
    assert result.stdout == ""


async def test_stdin_without_a_final_newline_still_reaches_eof(fake_jupyter, tmp_path, monkeypatch):
    # SUSPECTED BUG: one `^D` after a partial line only flushes that line
    # (canonical mode); the command needs a second `^D` to see EOF.
    result = await run_exec(fake_jupyter, tmp_path, monkeypatch, "wc -c", input="abc")
    assert result.exit_status == 0
    assert result.stdout.strip() == "3"


async def test_stdin_that_looks_like_an_end_marker_does_not_fake_the_status(
    fake_jupyter, tmp_path, monkeypatch
):
    fake = "__JT_END_0123__:0\n__JT_BEGIN_0123__\n"
    result = await run_exec(fake_jupyter, tmp_path, monkeypatch, "cat; exit 3", input=fake)
    assert result.exit_status == 3
    assert result.stdout == fake


async def test_unread_stdin_is_not_run_by_the_shell(fake_jupyter, tmp_path, monkeypatch):
    result = await run_exec(fake_jupyter, tmp_path, monkeypatch, "true", input="echo jt_$((6*7))\n")
    assert result.exit_status == 0
    assert result.stdout == ""
    assert "jt_42" not in shell_output(fake_jupyter)


async def test_exec_returns_when_the_command_ends_with_stdin_still_open(
    fake_jupyter, tmp_path, monkeypatch, caplog
):
    asyncssh = pytest.importorskip("asyncssh")
    caplog.set_level(logging.ERROR, logger="asyncio")
    async with pty_shells(fake_jupyter):
        async with ssh_bridge(fake_jupyter, tmp_path, monkeypatch) as port:
            async with ssh_connect(asyncssh, port) as connection:
                # The client never sends EOF.
                process = await connection.create_process("echo jt_ok")
                output = await run_with_timeout(read_all(process.stdout), "exec output")
                completed = await run_with_timeout(process.wait(), "exec")
                assert await eventually(lambda: running_handlers() == [], 3)
    gc.collect()
    await asyncio.sleep(0)
    assert output == "jt_ok\n"
    assert completed.exit_status == 0
    assert [r.getMessage() for r in caplog.records if "destroyed" in r.getMessage()] == []


async def test_client_leaving_while_the_command_reads_stdin_exits_255(
    fake_jupyter, tmp_path, monkeypatch, caplog
):
    asyncssh = pytest.importorskip("asyncssh")
    statuses = record_exit_statuses(monkeypatch, asyncssh)
    caplog.set_level(logging.ERROR, logger="asyncio")
    async with pty_shells(fake_jupyter):
        async with ssh_bridge(fake_jupyter, tmp_path, monkeypatch) as port:
            connection = await ssh_connect(asyncssh, port)
            try:
                process = await connection.create_process("cat")
                process.stdin.write("jt_partial\n")
                assert await eventually(lambda: "jt_partial" in shell_input(fake_jupyter))
            finally:
                connection.close()
                await connection.wait_closed()
            assert await eventually(lambda: running_handlers() == [], 3)
            assert await eventually(lambda: fake_jupyter.terminal_names == [])
    gc.collect()
    await asyncio.sleep(0)
    assert statuses == [255]
    assert [r.getMessage() for r in caplog.records if "destroyed" in r.getMessage()] == []


async def _exec_then_ctrl_c(fake_jupyter, tmp_path, monkeypatch, command, marker, **kwargs):
    """Start `command`, wait for `marker` in the output, type `^C`; returns
    (exit status, stdout, terminal names left on the server)."""
    asyncssh = pytest.importorskip("asyncssh")
    async with pty_shells(fake_jupyter):
        async with ssh_bridge(fake_jupyter, tmp_path, monkeypatch) as port:
            async with ssh_connect(asyncssh, port) as connection:
                process = await connection.create_process(command, **kwargs)
                assert await eventually(lambda: marker in shell_output(fake_jupyter))
                process.stdin.write("\x03")
                output = await run_with_timeout(read_all(process.stdout), "exec output after ^C")
                completed = await run_with_timeout(process.wait(), "exec after ^C")
            assert await eventually(lambda: fake_jupyter.terminal_names == [])
    return completed.exit_status, output


# `^C` on stdin reaches the remote pty, which sends SIGINT to the command.
# The exec then returns like any other command that ended: its exit status
# is the command's (130 for a command killed by SIGINT, as a shell reports
# it), the end marker is still parsed, and the exec terminal is deleted.


async def test_ctrl_c_ends_a_running_command_with_status_130(fake_jupyter, tmp_path, monkeypatch):
    status, _output = await _exec_then_ctrl_c(
        fake_jupyter, tmp_path, monkeypatch, "printf 'jt_%s\\n' up; sleep 30", "jt_up"
    )
    assert status == 130


async def test_ctrl_c_ends_a_command_that_reads_stdin(fake_jupyter, tmp_path, monkeypatch):
    status, _output = await _exec_then_ctrl_c(
        fake_jupyter, tmp_path, monkeypatch, "printf 'jt_%s\\n' up; cat", "jt_up"
    )
    assert status == 130


async def test_ctrl_c_with_a_client_pty_ends_the_command(fake_jupyter, tmp_path, monkeypatch):
    status, _output = await _exec_then_ctrl_c(
        fake_jupyter,
        tmp_path,
        monkeypatch,
        "printf 'jt_%s\\n' up; sleep 30",
        "jt_up",
        term_type="xterm",
    )
    assert status == 130


async def test_a_command_that_traps_sigint_keeps_its_own_status(
    fake_jupyter, tmp_path, monkeypatch
):
    command = "trap 'echo jt_caught; exit 7' INT; printf 'jt_%s\\n' up; sleep 30 & wait"
    status, output = await _exec_then_ctrl_c(fake_jupyter, tmp_path, monkeypatch, command, "jt_up")
    assert status == 7
    assert "jt_caught" in output


async def test_output_before_ctrl_c_is_kept(fake_jupyter, tmp_path, monkeypatch):
    status, output = await _exec_then_ctrl_c(
        fake_jupyter, tmp_path, monkeypatch, "printf 'jt_%s\\n' up; sleep 30", "jt_up"
    )
    assert status == 130
    assert output == "jt_up\n"


@pytest.mark.parametrize("term_type", ["xterm", None])
async def test_exec_with_a_pty_forwards_stdin(fake_jupyter, tmp_path, monkeypatch, term_type):
    # SUSPECTED BUG: with a pty, `onlcr` turns the begin marker's `\n`
    # into `\r\n`, `_exec_command_started` never matches, and stdin is
    # never typed, so `read` waits forever.
    result = await run_exec(
        fake_jupyter,
        tmp_path,
        monkeypatch,
        "read -r x; echo got=$x",
        input="abc\n",
        request_pty="force",
        term_type=term_type,
    )
    assert result.exit_status == 0
    assert result.stdout == "got=abc\r\n"
