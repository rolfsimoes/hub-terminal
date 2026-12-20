"""One SSH channel bridged to a Jupyter terminal.

Does not import asyncssh. The listener passes that library in so this
module can catch its channel exceptions without owning the dependency.
"""

import asyncio
import logging
import re
import secrets
import shlex

from .connection import ConnectionError_, TerminalNotFound

logger = logging.getLogger(__name__)


def _eol(process) -> str:
    """Line ending for a message to the client: `\\r\\n` with a pty, `\\n` without."""
    return "\r\n" if process.term_type is not None else "\n"


# notebook 6.x reserves the same name for "create a new terminal".
NEW_TERMINAL_USER = "new"


async def _open_ssh_terminal(jupyter_server, username, *, exec_request, name_locks):
    """Open the terminal for one SSH session.

    The SSH user name is the terminal name, so a dropped client returns to
    the same shell. User `new` gets a new terminal with a server-assigned
    name.
    """
    if exec_request:
        # The exec wrapper ends with `exit`, which would end the user's
        # terminal, so exec always gets its own.
        return await jupyter_server.open_terminal()
    if username == NEW_TERMINAL_USER:
        return await jupyter_server.open_terminal()
    async with name_locks.setdefault(username, asyncio.Lock()):
        try:
            return await jupyter_server.open_or_create_terminal(username)
        except ConnectionError_ as error:
            raise ConnectionError_(
                f"{error}; connect as user {NEW_TERMINAL_USER!r} for a new terminal"
            ) from error


def _exec_input_lines(command: str, begin: str, end: str, pty_requested: bool) -> list[str]:
    """The lines typed into the terminal for one exec request."""
    quoted = shlex.quote(command)
    # Without a pty the caller expects raw `\n`, so drop the remote PTY's `\n` -> `\r\n`.
    stty = "stty -echo\r" if pty_requested else "stty -echo -onlcr\r"
    # `^C` on stdin makes the pty send SIGINT to the whole foreground job. An
    # interactive shell drops the rest of a line whose command died of SIGINT,
    # so the command and the end marker run in a subshell that traps INT with
    # a no-op: the subshell survives and prints the end marker; whether the
    # outer shell then runs `exit` does not matter, since the terminal is
    # deleted once the marker is parsed. A trapped (not ignored) signal is reset
    # to the default in the command, which still dies of SIGINT, and `$?` is
    # then 130. The begin marker comes after the trap, so stdin (and a `^C`) is
    # only sent once the trap is in place.
    return [
        stty,
        (
            f"( trap : INT; "
            f"printf '%s\\n' '{begin}'; "
            f'"${{SHELL:-/bin/sh}}" -lc {quoted}; '
            f"__jt_status=$?; "
            f"printf '\\n%s%d\\n' '{end}' \"$__jt_status\" ); "
            f"exit\r"
        ),
    ]


def _exec_command_started(output: str, begin: str) -> bool:
    """The real begin marker is followed by a newline. The echoed wrapper is not.

    With a client pty `onlcr` stays on, so the newline arrives as `\\r\\n`.
    """
    return (begin + "\n") in output or (begin + "\r\n") in output


async def _exec_stdin_after_ready(ready, read):
    """After `ready`, yield stdin chunks, then ^D at EOF.

    `read` returns the next chunk, or `''` at EOF. Nothing is read before
    `ready` is set.
    """
    await ready.wait()
    while True:
        chunk = await read()
        if not chunk:
            yield "\x04"
            return
        yield chunk


def _parse_exec_output(output: str, begin: str, end: str) -> tuple[str, int] | None:
    """Return (body, exit status) of a finished exec run, or None if it is not complete."""
    # The interactive shell echoes the wrapper command itself,
    # which contains both marker literals. The real marker
    # output appears later, so select the last begin marker
    # and the first end marker after it.
    start = output.rfind(begin)
    stop = output.find(end, start + len(begin))

    if start < 0 or stop < 0:
        return None
    body = output[start + len(begin) : stop]
    if body.startswith("\r\n"):
        body = body[2:]
    elif body.startswith("\n"):
        body = body[1:]
    if body.endswith("\r\n"):
        body = body[:-2]
    elif body.endswith("\n"):
        body = body[:-1]

    status = re.match(r"(\d+)\r?\n", output[stop + len(end) :])
    if status is None:
        return None
    return body, int(status.group(1))


class _SessionState:
    """What the stop needs to know about one running SSH channel."""

    def __init__(self, exec_request):
        self.exec_request = exec_request
        # Set once the terminal's cleanup (the exec DELETE) has begun: from
        # then on a stop waits for it instead of cancelling it.
        self.cleaning = False
        self.done = asyncio.Event()


class _TerminalService:
    """The terminal service of one listener: acceptor options and `stop()`."""

    def __init__(self):
        self.options = {}
        self.stopping = False
        self._sessions: dict[asyncio.Task, _SessionState] = {}

    async def run(self, process, session) -> None:
        if self.stopping:
            # A channel opened during the stop (on a connection made before
            # it): no connect, no terminal; it ends with status 255.
            try:
                process.exit(255)
            except OSError:
                logger.debug("client closed before the exit status", exc_info=True)
            return
        state = _SessionState(bool(process.command))
        task = asyncio.current_task()
        self._sessions[task] = state
        try:
            await session(state)
        except asyncio.CancelledError:
            if not self.stopping:
                raise
        finally:
            state.done.set()
            self._sessions.pop(task, None)

    async def stop(self) -> None:
        """End every session. A running exec is cancelled (status 255 or none)
        and its terminal deleted; a DELETE already running is awaited.
        Interactive terminals are left on the server. The listener bounds
        this call by `--timeout`."""
        self.stopping = True
        waiting = []
        for task, state in list(self._sessions.items()):
            if state.exec_request:
                waiting.append(state.done.wait())
            if not state.cleaning:
                task.cancel()
        if waiting:
            await asyncio.gather(*waiting)


async def service(asyncssh, *, args, token, connect, reconnect):
    """The terminal service: what it adds to the acceptor, and its stop.

    It does not listen.
    """
    if connect is None or reconnect is None:
        raise SystemExit("the terminal service requires connect and reconnect")
    name_locks: dict[str, asyncio.Lock] = {}
    terminals = _TerminalService()

    async def handle_client(process) -> None:
        async def session(state):
            await handle_session(
                process,
                asyncssh=asyncssh,
                args=args,
                token=token,
                connect=connect,
                reconnect=reconnect,
                name_locks=name_locks,
                state=state,
            )

        await terminals.run(process, session)

    terminals.options = {"process_factory": handle_client, "line_editor": False}
    return terminals


async def handle_session(
    process, *, asyncssh, args, token, connect, reconnect, name_locks, state=None
):
    """Run one SSH channel against a Jupyter terminal.

    `state` (from the service) is marked `cleaning` once the cleanup begins
    and `done` once the exec terminal's DELETE is over.
    """

    async def apply_current_size(terminal) -> None:
        width, height, _pixwidth, _pixheight = process.get_terminal_size()
        if height and width:
            await terminal.resize(height, width)

    jupyter_server = await connect(args, token)
    # A terminal created for this session but never opened is deleted within this bound.
    jupyter_server.cleanup_timeout = args.timeout
    try:
        terminal = await _open_ssh_terminal(
            jupyter_server,
            process.get_extra_info("username"),
            exec_request=bool(process.command),
            name_locks=name_locks,
        )
    except ConnectionError_ as error:
        process.stderr.write(f"hubterm: {error}{_eol(process)}")
        process.exit(1)
        return
    if not process.command and process.get_extra_info("username") == NEW_TERMINAL_USER:
        # The user must know the name to return after a dropped connection.
        process.stdout.write(f"hubterm: terminal {terminal.name}{_eol(process)}")

    exec_token = secrets.token_hex(16)
    exec_begin = f"__JT_BEGIN_{exec_token}__"
    exec_end = f"__JT_END_{exec_token}__:"
    exec_chunks = []
    exec_status = 255  # set only from a parsed status
    interactive_status = 0

    async def exec_input_stream():
        for line in _exec_input_lines(
            process.command,
            exec_begin,
            exec_end,
            process.term_type is not None,
        ):
            yield line

        last_data = ""

        async def read_stdin():
            nonlocal last_data
            # Control bytes are still interpreted by the pty.
            while True:
                try:
                    chunk = await process.stdin.read(1024)
                    if chunk:
                        last_data = chunk
                    return chunk
                except asyncssh.TerminalSizeChanged as exc:
                    await terminal.resize(exc.height, exc.width)
                except asyncssh.BreakReceived:
                    await terminal.interrupt()

        async for chunk in _exec_stdin_after_ready(exec_ready, read_stdin):
            yield chunk
        # In canonical mode a `^D` after a partial line only flushes it;
        # a second one gives the command end of input.
        if last_data and not last_data.endswith(("\n", "\r")):
            yield "\x04"

    exec_done = asyncio.Event()
    # The echoed wrapper contains the begin marker followed by a quote.
    # The real marker, printed once the command is about to run, is followed
    # by a newline. Stdin waits for that, so it is not typed at the prompt.
    exec_ready = asyncio.Event()
    exec_tail = ""

    def collect_exec_output(chunk):
        nonlocal exec_tail
        exec_chunks.append(chunk)
        if not exec_ready.is_set() and _exec_command_started("".join(exec_chunks), exec_begin):
            exec_ready.set()
        # Parse the whole output only when the end marker may have just arrived.
        window = exec_tail + chunk
        exec_tail = window[-(len(exec_end) + 24) :]
        if exec_end in window and not exec_done.is_set():
            if _parse_exec_output("".join(exec_chunks), exec_begin, exec_end):
                exec_done.set()

    async def ssh_input_stream():
        try:
            while not process.stdin.at_eof():
                try:
                    chunk = await process.stdin.read(1)
                except asyncssh.TerminalSizeChanged as exc:
                    await terminal.resize(exc.height, exc.width)
                    continue
                except asyncssh.BreakReceived:
                    await terminal.interrupt()
                    continue
                if not chunk:
                    break
                yield chunk
        finally:
            if not terminal.closed:
                await terminal.close()

    try:
        try:
            await apply_current_size(terminal)
        except Exception:
            logger.warning("the first resize failed", exc_info=True)
            if not process.command:
                interactive_status = 1
                if not process.channel.is_closing():
                    try:
                        process.stderr.write(
                            f"hubterm: could not set the terminal size{_eol(process)}"
                        )
                    except (BrokenPipeError, asyncssh.Error, OSError):
                        logger.debug("client closed before the error", exc_info=True)
            return
        while True:
            if process.command:
                attach_task = asyncio.ensure_future(
                    terminal.attach(exec_input_stream(), collect_exec_output),
                )
                done_task = asyncio.ensure_future(exec_done.wait())
                closed_task = asyncio.ensure_future(process.channel.wait_closed())
                waiting = {attach_task, done_task, closed_task}
                try:
                    await asyncio.wait(waiting, return_when=asyncio.FIRST_COMPLETED)
                    client_gone = closed_task.done() and not exec_done.is_set()
                finally:
                    try:
                        await terminal.close()
                    except Exception:
                        logger.warning("closing the exec terminal failed", exc_info=True)
                    for task in waiting:
                        task.cancel()
                    await asyncio.gather(*waiting, return_exceptions=True)
                if attach_task.done() and not attach_task.cancelled():
                    attach_error = attach_task.exception()
                    if attach_error is not None:
                        logger.warning(
                            "exec attach failed: %r", attach_error, exc_info=attach_error
                        )
                if client_gone:
                    break

                parsed = _parse_exec_output("".join(exec_chunks), exec_begin, exec_end)
                if parsed is None:
                    if not process.channel.is_closing():
                        try:
                            process.stderr.write(
                                f"hubterm: could not parse exec output{_eol(process)}"
                            )
                        except (BrokenPipeError, asyncssh.Error, OSError):
                            logger.debug("client closed before the error", exc_info=True)
                    exec_status = 255
                else:
                    body, exec_status = parsed
                    if body and not process.channel.is_closing():
                        try:
                            process.stdout.write(body)
                        except (BrokenPipeError, asyncssh.Error, OSError):
                            logger.debug("client closed before the output", exc_info=True)
                break

            await terminal.attach(ssh_input_stream(), process.stdout.write)
            # Same rule as `terminal`'s cmd_terminal: reattach to this
            # same remote terminal only after a transport-level drop.
            # `disconnect_reason` is unset both when the remote
            # terminal itself ended (its process exited -- a real
            # termination, not a dropped connection) and when the SSH
            # client went away first, and neither of those should spin
            # up a reconnect loop nobody is listening to anymore.
            if not terminal.disconnect_reason or not args.reconnect:
                break
            reconnected = await reconnect(
                jupyter_server,
                terminal.name,
                args,
                process.stdout.write,
            )
            if reconnected is None:
                break
            terminal = reconnected
            try:
                await apply_current_size(terminal)
            except Exception:
                logger.warning("the resize after reconnect failed", exc_info=True)
                interactive_status = 1
                break
    finally:
        if state is not None:
            # From here a stop must not cancel this session: the DELETE has to go out.
            state.cleaning = True
        try:
            await terminal.close()
        except Exception:
            logger.warning("closing the terminal failed", exc_info=True)
        try:
            process.exit(exec_status if process.command else interactive_status)
        except (BrokenPipeError, asyncssh.Error, OSError):
            logger.debug("client closed before the exit status", exc_info=True)
        if process.command:
            # The status is already sent; a failed or slow delete must not change it.
            try:
                await asyncio.wait_for(
                    jupyter_server.close_terminal(terminal.name),
                    args.timeout,
                )
            except TimeoutError:
                logger.warning("deleting the exec terminal timed out")
            except TerminalNotFound:
                pass
            except ConnectionError_:
                logger.warning("deleting the exec terminal failed", exc_info=True)
        if state is not None:
            state.done.set()
        await process.wait_closed()
