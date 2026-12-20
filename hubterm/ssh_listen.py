"""One SSH acceptor. Loads a terminal bridge, SCP, or both.

Owns asyncssh, imported lazily by `listen()` so the package works without
it. Terminal sessions and the SFTP filesystem live in their own modules;
each is a service with acceptor `options` and an `async stop()`.
"""

import asyncio
import logging

logger = logging.getLogger(__name__)


class _Listener:
    """One running acceptor and the services it loaded."""

    def __init__(self, acceptor, services, timeout):
        self._acceptor = acceptor
        self._services = services
        self._timeout = timeout

    def get_port(self):
        return self._acceptor.get_port()

    def close(self):
        self._acceptor.close()

    async def wait_closed(self):
        await self._acceptor.wait_closed()

    async def shutdown(self):
        """Stop accepting, then stop every service at the same time.

        All the stops share one bound, `args.timeout`; one that hangs is
        logged and left behind, never raised.
        """
        # Not `wait_closed()`: since Python 3.12 it waits for every connection.
        self._acceptor.close()
        stops = asyncio.gather(
            *(service.stop() for service in self._services),
            return_exceptions=True,
        )
        try:
            results = await asyncio.wait_for(stops, self._timeout)
        except TimeoutError:
            logger.warning("stop: the sessions did not end within %s s", self._timeout)
            return
        for result in results:
            if isinstance(result, Exception):
                logger.warning("stop: a service failed: %r", result)


async def listen(
    args,
    *,
    authorized_keys,
    resolve_token,
    terminal,
    scp,
    connect=None,
    reconnect=None,
):
    """Start one SSH acceptor and return its listener.

    `terminal` and `scp` select which services to load. At least one must be
    set. Each service supplies its own acceptor options. The listener has
    `get_port()`, `close()`, `wait_closed()` and `async shutdown()`. `connect` and
    `reconnect` are passed to the terminal service. `resolve_token` is
    `() -> str` and runs after the asyncssh import.
    """
    if not terminal and not scp:
        raise SystemExit("enable the terminal, SCP, or both")
    try:
        import asyncssh
    except ImportError:
        raise SystemExit(
            "the SSH listener requires asyncssh: pip install 'hub-terminal[ssh]'"
        ) from None

    token = resolve_token()

    class Server(asyncssh.SSHServer):
        def begin_auth(self, username):
            return True

    listen_kwargs = {
        "server_factory": Server,
        "server_host_keys": [args.host_key],
    }
    if authorized_keys:
        listen_kwargs["authorized_client_keys"] = authorized_keys
    services = []
    if terminal:
        from . import ssh_terminal

        services.append(
            await ssh_terminal.service(
                asyncssh,
                args=args,
                token=token,
                connect=connect,
                reconnect=reconnect,
            )
        )
    if scp:
        from . import sftp_bridge

        services.append(await sftp_bridge.service(asyncssh, args=args, token=token))
    for service in services:
        listen_kwargs.update(service.options)
    acceptor = await asyncssh.listen(args.listen_host, args.listen_port, **listen_kwargs)
    return _Listener(acceptor, services, args.timeout)
