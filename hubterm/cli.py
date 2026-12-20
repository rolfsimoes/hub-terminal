"""Command-line interface for hubterm: an interactive terminal
session, an SSH bridge, an experimental SCP bridge, and basic terminal
administration (list/close) against a Jupyter Server.

Not part of the library's public API: `JupyterServer`/`HubTerminal`
know nothing about this module. It's a consumer of them, like the scripts
under examples/, just installed as the `hubterm` command. It
only wires things together: argument parsing and the commands live here,
while the environment (`config`), reconnection (`session`), the local TTY
(`local_console`), the SSH listener (`ssh_listen`) and TLS (`transport`) are
owned by their modules and called from here.
"""

import argparse
import asyncio
import logging
import sys

from hubclient.transport import build_ssl_context

from . import JupyterServer, session, ssh_listen
from .config import env_flag, env_float, env_int, env_str, resolve_token
from .connection import (
    AuthenticationRejected,
    ConnectionError_,
    ServerStarting,
    ServerStopped,
)
from .local_console import LocalConsole, on_stop_signal


class _SuppressBenignSslEofWarning(logging.Filter):
    """asyncio logs "returning true from eof_received() has no effect when
    using ssl" every time a TLS connection's peer closes first, because the
    default StreamReaderProtocol always returns True from eof_received()
    regardless of transport -- harmless, but noisy: HttpClient closes each
    short-lived request with `Connection: close`, so this fires once per
    HTTP call during login alone."""

    def filter(self, record: logging.LogRecord) -> bool:
        return "eof_received() has no effect when using ssl" not in record.getMessage()


def add_connection_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--base-url",
        default=env_str("JUPYTER_BASE_URL"),
        help="Jupyter Server base URL (or set JUPYTER_BASE_URL)",
    )
    parser.add_argument("--socks-host", default=env_str("JUPYTER_SOCKS_HOST"))
    parser.add_argument("--socks-port", type=int, default=env_int("JUPYTER_SOCKS_PORT"))
    parser.add_argument(
        "--insecure-tls",
        action="store_true",
        default=env_flag("JUPYTER_INSECURE_TLS"),
        help="skip TLS certificate verification (self-signed local servers only)",
    )
    parser.add_argument("--timeout", type=float, default=15.0)
    parser.add_argument(
        "--session-timeout",
        type=float,
        default=env_float("JUPYTER_SESSION_TIMEOUT"),
        help="give up on the terminal session after this many idle seconds "
        "(or set JUPYTER_SESSION_TIMEOUT); default: wait forever",
    )


def add_reconnect_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--reconnect",
        dest="reconnect",
        action="store_true",
        default=True,
        help="automatically reattach if the connection drops unexpectedly (default: on)",
    )
    parser.add_argument(
        "--no-reconnect",
        dest="reconnect",
        action="store_false",
        help="do not automatically reattach after a dropped connection",
    )
    parser.add_argument(
        "--reconnect-attempts",
        type=int,
        default=10,
        help="give up after this many consecutive failed reconnect attempts (default: 10)",
    )
    parser.add_argument(
        "--reconnect-delay",
        type=float,
        default=1.0,
        help="initial delay in seconds between reconnect attempts, doubling up to 30s each "
        "retry (default: 1.0)",
    )


async def connect_server(args: argparse.Namespace, token: str) -> JupyterServer:
    if not args.base_url:
        raise SystemExit("provide --base-url or set JUPYTER_BASE_URL")
    return await JupyterServer.connect(
        args.base_url,
        token,
        socks_host=args.socks_host,
        socks_port=args.socks_port,
        ssl_context=build_ssl_context(args.insecure_tls),
        timeout=args.timeout,
        session_timeout=args.session_timeout,
    )


async def cmd_terminal(args: argparse.Namespace) -> None:
    server = await connect_server(args, resolve_token())
    terminal = await server.open_terminal(args.name)

    detached_locally = False
    gave_up_reconnecting = False

    async def on_local_input_end():
        # attach() only stops once both directions finish, and the read
        # side would otherwise keep waiting for remote output forever
        # after local input ends, so end the session ourselves. Also
        # records that *we* ended it, as opposed to the remote terminal
        # ending the session first: only in the former case is it still
        # running server-side afterwards.
        nonlocal detached_locally
        detached_locally = True
        await terminal.close()

    async with LocalConsole() as console:
        print(f"[hubterm] attached to terminal {terminal.name!r} (Ctrl-] detaches)\r")
        resize_watcher = asyncio.ensure_future(console.watch_resize(terminal))
        try:
            while True:
                await terminal.attach(
                    console.input_stream(on_end=on_local_input_end),
                    console.output_stream,
                )
                # Reconnect only after a transport-level drop (a proxy or
                # NAT killing an idle connection, e.g.): `disconnect_reason`
                # is unset both when the user detached locally and when the
                # remote terminal ended cleanly (its process exited), and
                # neither of those is something reattaching would fix.
                if detached_locally or not terminal.disconnect_reason or not args.reconnect:
                    break
                resize_watcher.cancel()
                reconnected = await session.reconnect(
                    server,
                    terminal.name,
                    args,
                    console.output_stream,
                )
                if reconnected is None:
                    gave_up_reconnecting = True
                    break
                terminal = reconnected
                resize_watcher = asyncio.ensure_future(console.watch_resize(terminal))
        finally:
            resize_watcher.cancel()
            if not terminal.closed:
                await terminal.close()
    # Leading "\n\r": whatever was last on screen (typically the remote
    # shell's own prompt, still sitting there since it never got a chance
    # to print its own trailing newline) is real content, not garbage —
    # overwriting it with a bare "\r" clobbers it. Move to a fresh line
    # first, and force the carriage return explicitly rather than relying
    # on cooked-mode translation, which may not have kicked in yet for
    # whatever wrote to this terminal just before us (e.g. asyncio's own
    # logging on a disconnect).
    if detached_locally:
        print(f"\n\rdetached from terminal {terminal.name!r} (still running on the server)")
    elif gave_up_reconnecting:
        print(
            f"\n\rgave up reconnecting to terminal {terminal.name!r} (still running on the server)"
        )
    else:
        reason = f": {terminal.disconnect_reason}" if terminal.disconnect_reason else ""
        print(f"\n\rsession ended (terminal {terminal.name!r} may no longer be running){reason}")


async def cmd_list(args: argparse.Namespace) -> None:
    server = await connect_server(args, resolve_token())
    terminals = await server.list_terminals()
    if not terminals:
        print("no terminals running")
        return
    for info in terminals:
        print(f"{info.name}\t{info.last_activity or ''}")


async def cmd_close(args: argparse.Namespace) -> None:
    server = await connect_server(args, resolve_token())
    await server.close_terminal(args.name)
    print(f"closed terminal {args.name!r}")


def resolve_ssh_authorized_keys(args: argparse.Namespace):
    """Returns the authorized_keys path. Raises SystemExit if it was not given."""
    if not args.authorized_keys:
        raise SystemExit("provide --authorized-keys PATH")
    return args.authorized_keys


class _TokenCheckUnreachable(Exception):
    """The `--check-token` check itself failed; the cause is chained."""


async def _check_token(args: argparse.Namespace, token: str) -> None:
    try:
        server = await connect_server(args, token)
        await server.list_terminals()
    except (AuthenticationRejected, ServerStopped, ServerStarting):
        raise
    except (ConnectionError_, OSError, TimeoutError) as error:
        raise _TokenCheckUnreachable(str(error)) from error


async def _start_listener(args: argparse.Namespace, check_token: bool = False):
    authorized_keys = resolve_ssh_authorized_keys(args)
    token_source = resolve_token
    if check_token:
        token = resolve_token()
        await _check_token(args, token)

        def token_source():
            return token

    return await ssh_listen.listen(
        args,
        authorized_keys=authorized_keys,
        connect=connect_server,
        resolve_token=token_source,
        reconnect=session.reconnect,
        terminal=args.terminal,
        scp=args.enable_scp,
    )


async def _start_ssh_server(args: argparse.Namespace):
    return await _start_listener(args, check_token=args.check_token)


async def _serve_until_stopped(args, start, name) -> None:
    """Start the listener, wait for SIGTERM or SIGINT, then stop it and return.

    A second signal during the stop is ignored.
    """
    stop = asyncio.Event()
    async with on_stop_signal(stop.set):
        listener = await start(args)
        print(f"hubterm {name} listening on {args.listen_host}:{listener.get_port()}")
        await stop.wait()
        await listener.shutdown()


async def cmd_ssh_server(args: argparse.Namespace) -> None:
    await _serve_until_stopped(args, _start_ssh_server, "ssh-server")


async def _start_scp_server(args: argparse.Namespace):
    return await _start_listener(args)


async def cmd_scp_server(args: argparse.Namespace) -> None:
    await _serve_until_stopped(args, _start_scp_server, "scp-server")


async def cmd_server_start(args: argparse.Namespace) -> None:
    if not args.base_url:
        raise SystemExit("provide --base-url or set JUPYTER_BASE_URL")
    state = await JupyterServer.start_user_server(
        args.base_url,
        resolve_token(),
        socks_host=args.socks_host,
        socks_port=args.socks_port,
        ssl_context=build_ssl_context(args.insecure_tls),
        timeout=args.timeout,
    )
    print(f"server: {state}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="hubterm")
    subparsers = parser.add_subparsers(dest="command", required=True)

    terminal_parser = subparsers.add_parser("terminal", help="open an interactive terminal session")
    add_connection_arguments(terminal_parser)
    terminal_parser.add_argument(
        "--name",
        help="reattach to this existing terminal instead of creating a new one",
    )
    add_reconnect_arguments(terminal_parser)
    terminal_parser.set_defaults(handler=cmd_terminal)

    list_parser = subparsers.add_parser("list", help="list terminals on the server")
    add_connection_arguments(list_parser)
    list_parser.set_defaults(handler=cmd_list)

    close_parser = subparsers.add_parser("close", help="close a terminal by name")
    add_connection_arguments(close_parser)
    close_parser.add_argument("name", help="terminal name to close")
    close_parser.set_defaults(handler=cmd_close)

    ssh_parser = subparsers.add_parser(
        "ssh-server",
        help="run an SSH server bridging to a Jupyter terminal",
    )
    add_connection_arguments(ssh_parser)
    add_reconnect_arguments(ssh_parser)
    ssh_parser.add_argument("--listen-host", default="127.0.0.1")
    ssh_parser.add_argument("--listen-port", type=int, default=8022)
    ssh_parser.add_argument(
        "--host-key",
        required=True,
        help="SSH host private key path (ssh-keygen -t ed25519 -f PATH -N '')",
    )
    ssh_parser.add_argument(
        "--authorized-keys",
        help="OpenSSH authorized_keys file",
    )
    ssh_parser.add_argument(
        "--enable-scp",
        action="store_true",
        help="also accept scp/SFTP on this same server (experimental)",
    )
    ssh_parser.add_argument(
        "--check-token",
        action="store_true",
        help="check the token against the server before listening; "
        "exit 3 if rejected, 4 if the server does not answer, "
        "6 if the user's server on the hub is stopped, 7 if it is starting",
    )
    ssh_parser.set_defaults(handler=cmd_ssh_server, terminal=True)

    scp_parser = subparsers.add_parser(
        "scp-server",
        help="run an experimental SSH server that stores scp/SFTP files on Jupyter",
    )
    add_connection_arguments(scp_parser)
    scp_parser.add_argument("--listen-host", default="127.0.0.1")
    scp_parser.add_argument("--listen-port", type=int, default=8022)
    scp_parser.add_argument(
        "--host-key",
        required=True,
        help="SSH host private key path (ssh-keygen -t ed25519 -f PATH -N '')",
    )
    scp_parser.add_argument(
        "--authorized-keys",
        help="OpenSSH authorized_keys file",
    )
    scp_parser.set_defaults(handler=cmd_scp_server, terminal=False, enable_scp=True)

    start_parser = subparsers.add_parser(
        "server-start", help="ask the hub to start the user's server"
    )
    add_connection_arguments(start_parser)
    start_parser.set_defaults(handler=cmd_server_start)

    return parser


# Callers tell a rejected token from a network or server failure by this status.
EXIT_TOKEN_REJECTED = 3
# `ssh-server --check-token` could not reach the server to check the token.
EXIT_HUB_UNREACHABLE = 4
# `ssh-server --check-token`: the user's server on the hub is stopped or starting.
EXIT_SERVER_STOPPED = 6
EXIT_SERVER_STARTING = 7


def main() -> None:
    logging.getLogger("asyncio").addFilter(_SuppressBenignSslEofWarning())
    parser = build_parser()
    args = parser.parse_args()
    try:
        asyncio.run(args.handler(args))
    except KeyboardInterrupt:
        pass
    except AuthenticationRejected as error:
        print(f"hubterm: token rejected: {error}", file=sys.stderr)
        raise SystemExit(EXIT_TOKEN_REJECTED) from None
    except ServerStopped:
        print(
            "hubterm: the user's server on the hub is stopped; start it in the hub",
            file=sys.stderr,
        )
        raise SystemExit(EXIT_SERVER_STOPPED) from None
    except ServerStarting:
        print(
            "hubterm: the user's server on the hub is starting; try again in a moment",
            file=sys.stderr,
        )
        raise SystemExit(EXIT_SERVER_STARTING) from None
    except _TokenCheckUnreachable as error:
        print(f"hubterm: server did not answer: {error}", file=sys.stderr)
        raise SystemExit(EXIT_HUB_UNREACHABLE) from None
    except (ConnectionError_, OSError, TimeoutError) as error:
        if getattr(args, "command", None) == "server-start":
            print(f"hubterm: could not start the server: {error}", file=sys.stderr)
            raise SystemExit(EXIT_HUB_UNREACHABLE) from None
        if not getattr(args, "check_token", False):
            raise
        print(f"hubterm: cannot start the listener: {error}", file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
