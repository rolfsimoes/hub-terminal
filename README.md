# hub-terminal

Connect to a terminal on a running Jupyter server, from your own terminal
or from Python code.

If you have access to Jupyter Server 2.0 or newer, directly or through
JupyterHub (a base URL and a token), you can open a real interactive shell
on it, list the terminals already running there, or close one. No SSH server
on the Jupyter side is needed for this: `hubterm` talks to the
Jupyter Server directly.

## Install

Python 3.11 or newer. Installing hub-terminal also installs its dependency hub-client.

```bash
pip install hub-terminal
pip install "hub-terminal[ssh]"   # SSH listener: terminal, and experimental SCP
```

The distribution is `hub-terminal`, the import name is `hubterm` and the
command is `hubterm`.

## Quick start

Set your connection details once per shell session:

```bash
export JUPYTER_BASE_URL="https://HOST/PATH/TO/JUPYTER/"
export JUPYTER_TOKEN="a-short-lived-jupyterhub-token"   # or leave unset to be prompted
```

Open a shell:

```bash
hubterm terminal
```

Type as you would in any terminal. `Ctrl-]` disconnects; the remote shell
keeps running, so you can come back to it later. Other things you can do:

```bash
hubterm list              # terminals currently running on the server
hubterm terminal --name 3 # reattach to one of them
hubterm close 3           # end one for good
hubterm server-start      # ask the hub to start your stopped server
```

Every command verifies the token through Jupyter Server's authentication-only
`GET /api/me` endpoint. Exit status 3 is the only signal that the token was
confirmed invalid and may be discarded by a calling pipeline. An operational
401/403, missing `/api/me`, malformed response, permission denial, network,
proxy, TLS or server failure uses another non-zero status, so the caller must
keep the token. `hubterm` never deletes token storage itself.

The token comes from `JUPYTER_TOKEN`. If it is unset and stdin is a terminal,
`hubterm` asks for it. If stdin is not a terminal, `hubterm` reads the first
line of stdin as the token, then replaces stdin with `/dev/null`. The token is
never printed.

### Bridging to SSH

One SSH process listens on your machine. `ssh-server` starts it with the
terminal on. `--enable-scp` also accepts `scp` on that same port.
`scp-server` is the same process with the terminal off and SCP on.
Install the extra dependency first, generate a host key, and point it at
an `authorized_keys` file (a normal OpenSSH one, e.g. `~/.ssh/authorized_keys`):

```bash
pip install "hub-terminal[ssh]"

export JUPYTER_BASE_URL="https://HOST/PATH/TO/JUPYTER/"
export JUPYTER_TOKEN="a-short-lived-jupyterhub-token"

ssh-keygen -t ed25519 -f ssh_host_key -N ""
hubterm ssh-server --host-key ssh_host_key --authorized-keys ~/.ssh/authorized_keys
hubterm ssh-server --host-key ssh_host_key --authorized-keys ~/.ssh/authorized_keys --enable-scp
hubterm scp-server --host-key ssh_host_key --authorized-keys ~/.ssh/authorized_keys
```

`--enable-scp` is experimental. At least one of the terminal and SCP must be
on. Turning both off is an error.

Then, from anywhere that can reach it:

```bash
ssh -p 8022 localhost
```

This hands out a shell on the Jupyter account to whoever holds an
authorized key, so `--authorized-keys` is required. The listener binds
`127.0.0.1` unless you pass `--listen-host`. A public address gives that
key the Jupyter account from anywhere that can reach the port.

The SSH user name selects the Jupyter terminal:
`ssh -p 8022 proc1@localhost` reattaches to terminal `proc1`, or creates it
under that name if it does not exist. After a dropped connection, the same
command returns to the running shell. Without a user in the command, the
SSH client sends its default, usually the local user name.

User `new` is reserved: `ssh -p 8022 new@localhost` opens a new terminal
with a name assigned by the server, and prints that name on connect, for
example `hubterm: terminal 7`. `ssh -p 8022 7@localhost` returns to
it later.

Names may contain only ASCII letters, digits and `_`. Creating a terminal
by name needs `terminado` 0.10.0 or later.

#### Checking the token first

`hubterm ssh-server --check-token` asks the server for its terminals before it
listens. If the token is rejected, it exits with status 3. If the server does
not answer (network, proxy, TLS or timeout), it exits with status 4. If the
user's server on the hub is stopped, it exits with status 6; if it is still
starting, with status 7. In every case it does not listen. If the check passes but the listener cannot start
(for example the port is in use or a key file is missing), it exits with
status 1 and names the local cause. The option is only for `ssh-server`.

#### Starting the user's server

`hubterm server-start` asks the hub to start the user's server. It reads the
token from stdin when stdin is not a terminal, prints `server: starting` or
`server: running`, and exits 0. It exits 3 if the token is rejected and 4 if
the hub does not answer.

#### Stopping the listener

On SIGTERM (systemd's stop) or SIGINT (`^C`), `ssh-server` and `scp-server`
stop accepting connections at once, end every session, and exit 0. The
cleanups of all sessions run at the same time, within one `--timeout`
bound; whatever has not finished by then is left behind and logged. A
second signal during the stop changes nothing. Interactive sessions end,
and their terminals (named, or opened by user `new`) stay on the server so
you can return to them. What happens to execs and file copies is in "Exec
semantics" and "SCP semantics" below.

### Exec semantics

For callers running `ssh -p 8022 USER@127.0.0.1 'CMD'`:

- Without a pty, output lines end in `\n` (no `\r`). With a pty (`ssh -t`) the output
  is the remote PTY's own bytes: `\n` becomes `\r\n`, as with OpenSSH.
- The exit status of `CMD` is the ssh exit status; 255 if the bridge could
  not parse the result.
- The exec returns as soon as `CMD` has finished, even if a background child
  still holds the terminal.
- Each exec runs in its own fresh terminal, deleted when the exec ends. A
  plain `cmd &` child ends with it; use `nohup cmd >/dev/null 2>&1 &` or
  `setsid nohup ...` to keep a process running.
- The stdin of the ssh client is typed into the terminal after the exec
  wrapper, with or without a pty. Echo is off, so those bytes do not appear
  in the output. At stdin EOF the bridge sends `^D`, and the command sees
  end of input, also when the last line has no final newline (the bridge
  then sends a second `^D`).
  Control bytes (`^C`, `^Z`, `^\`) are still interpreted by the remote
  pty, so this is for text lines. Stdout and stderr are merged.
- A `^C` on stdin makes the remote pty send SIGINT to `CMD`. The exec then
  returns like any other finished command: the output before `^C` is kept,
  the status is that of `CMD` (130 if SIGINT killed it; a `CMD` that traps
  INT keeps its own status), and the terminal is deleted.
- Interactive sessions (`ssh -t TERMINAL@...` without a command) attach to
  the terminal named after the SSH user; user `new` gets a fresh one.
- When the listener is stopped (SIGTERM or SIGINT), a running exec is
  ended: the client sees status 255, or the connection closes without a
  status. Its terminal is still deleted, and a delete already under way is
  awaited, both within `--timeout`. A terminal created for an exec whose
  WebSocket then fails to open, or is cancelled, is deleted too.

### Copying files with scp (experimental)

SCP uses the listener above. `scp-server` leaves the terminal off.
`ssh-server --enable-scp` leaves the terminal on and adds SCP.
The SSH user name is not a Jupyter user; the token selects the server.
`examples/scp_server.py` is that same call in a few lines, with
authentication skipped for a local demo.

```bash
scp -P 8022 -i identity_file local.bin scp@127.0.0.1:remote.bin
scp -O -P 8022 -i identity_file local.bin scp@127.0.0.1:remote.bin
```

#### SCP semantics

This command is experimental. It is not part of the exec contract above.

- OpenSSH `scp` since 9.0 uses SFTP by default. `-O` uses the legacy SCP
  protocol. Both are accepted.
- Uploads use `PUT /api/contents` (`type: file`, base64). Files larger than
  1 MiB are split the way JupyterLab does (`chunk` 1, 2, …, then -1). A
  write-only upload flushes each full 1 MiB as it arrives, so the bridge
  keeps about one chunk in memory. Writes must be sequential, which `scp` is.
- An upload replaces the whole file. A write to an existing file that is not
  empty, opened without truncate (`sshfs` with `dd conv=notrunc`,
  `rsync --inplace`), is refused: the write fails and the file stays as it
  was. OpenSSH, WinSCP and rclone open with truncate and are not affected.
  A write open without create on a missing file gets "no such file".
- Downloads use one `GET /files/<path>?download=1`. The bridge reads that
  body in the pieces `scp` asks for and drops each piece after sending it.
  The read is sequential: a client that seeks backward is refused. Jupyter
  does not offer a reliable byte range on this URL. A handle opened for
  both reading and writing is refused, so there is not a second download
  that holds the file.
- `-r` copies a directory (create, list, and file transfer).
- `-p` on upload is accepted and the mode is ignored: Contents has no POSIX
  mode store. The bridge still reports success, because OpenSSH aborts the
  copy if the server rejects the attribute update. On download,
  `last_modified` and `created` are exposed as mtime and atime so legacy
  `scp -O -p` can finish. They are not the client's original times after an
  upload.
- Symlinks, hard links, and rename are not supported.
- A failed upload is deleted. If that delete also fails, a partial file can
  remain. The contents manager does not roll a chunk back by itself.
- An upload the client abandons before it ends (client killed, connection
  dropped) is deleted and never committed, even if every byte arrived; the
  listener keeps serving.
- When the listener is stopped (SIGTERM or SIGINT), an upload still sending
  data is aborted: the client exits non-zero and the file is deleted, and
  its final chunk is never sent, so a truncated file is never committed as
  complete. An upload whose final write is already running is awaited and
  completes. A download in progress ends with a non-zero status and the
  file on the server is left as it was. An idle session is closed at once,
  and the session's exit status is not 0.
- `--authorized-keys` is required. Whoever holds an authorized key can read,
  write, and delete files as the Jupyter account. There is no separate path
  list.

All commands also accept `--socks-host`/`--socks-port` (or
`JUPYTER_SOCKS_HOST`/`JUPYTER_SOCKS_PORT`) if the Jupyter Server sits
behind a SOCKS5 proxy, and `--insecure-tls` (or `JUPYTER_INSECURE_TLS=1`)
for a self-signed local server whose certificate you already trust. That
flag turns certificate and hostname checks off. On a network you do not
control, an intermediary can read the token. Do not use it against a real
JupyterHub.

## Using it from Python

The command line is one small consumer of a Python library you can build
on directly:

```python
import asyncio
from hubterm import AuthenticationRejected, JupyterServer


async def main():
    server = await JupyterServer.connect(
        "https://HOST/PATH/TO/JUPYTER/",
        token="a-short-lived-jupyterhub-token",
    )

    async with await server.open_terminal() as terminal:
        await terminal.write("echo hello\r")
        async for message in terminal:
            if message.kind in ("stdout", "stderr"):
                print(message.data, end="")
            if message.kind in ("closed", "disconnect"):
                break


asyncio.run(main())
```

Library callers must discard a stored token only after catching
`AuthenticationRejected`. Every other exception leaves token lifecycle
unchanged.

`JupyterServer` is the entry point: a reachable, authenticated Jupyter
Server, not a session by itself.

- `list_terminals()`: the terminals currently running on the server.
- `open_terminal(name=None)`: the only way to get a `HubTerminal`.
  `name` omitted creates a new terminal (read its generated name back via
  `terminal.name`); `name` given reattaches to that existing terminal, or
  fails if it doesn't exist.
- `close_terminal(name)`: ends a terminal at the server by name, whether
  or not any `HubTerminal` is currently attached to it. Closing a
  `HubTerminal` only ends *that* session, the same as closing a
  JupyterLab terminal tab: it never kills the remote shell by itself. An
  unknown name is an error.

`HubTerminal`, obtained from `open_terminal()`, exposes:

- `name`: the remote terminal's name, usable with `open_terminal`/`close_terminal` above.
- `write(data)`: send opaque text as terminal input.
- `resize(rows, cols)`: inform the remote terminal of a new size.
- `interrupt()`: send the conventional interrupt signal.
- async iteration (`async for message in terminal`): receive output as
  `TerminalMessage(kind, data)` events until the session closes.
- `attach(input_stream, output_stream)`: bind an external asynchronous
  input source and/or output sink so data flows automatically, without
  driving each write/read by hand. Purely additive, never required. See
  `examples/interactive.py` for a real interactive terminal built this
  way (that's what the `terminal` command runs), `examples/ssh_bridge.py`
  for the same idea over SSH, and `examples/pyte_view.py` for parsing that
  output into a screen buffer with `pyte`, a Python terminal emulator,
  instead of rendering it live. `examples/scp_server.py` starts the SSH
  listener with SCP on and the terminal off.
- `close()` / `async with`: end the session (the session only, not the
  remote terminal; use `server.close_terminal(name)` for that).

`hubterm.local_console.LocalConsole` is a small, optional helper
for the common case of attaching a real local terminal: raw mode, reading
keystrokes, watching window resizes. It carries no Jupyter-specific
knowledge and works with any `attach()`-like consumer; `HubTerminal`
and `JupyterServer` never import it.

## How it fits together

The library is asynchronous by design, since terminal communication is
bidirectional by nature. It hides the Jupyter WebSocket protocol and the
network transport (direct, or through a SOCKS5 proxy) behind that small
abstraction:

```mermaid
flowchart TD
    App(["External application"])
    Server(["Jupyter Server\n(remote PTY)"])

    subgraph Lib["hubterm"]
        direction TD
        JupyterServer["JupyterServer\nlist · open · close terminals"]
        Terminal["HubTerminal\none connected session"]
        Connection["Connection\nprotocol translation · WebSocket transport · optional SOCKS5"]
        JupyterServer -- "open_terminal()" --> Terminal
        JupyterServer <--> Connection
        Terminal <--> Connection
    end

    App <-- "Public API" --> JupyterServer
    App <-- "Public API" --> Terminal
    Connection <-- "WebSocket / REST" --> Server
```

It is explicitly **not** responsible for:

- terminal emulation or ANSI interpretation,
- local line editing,
- credential acquisition (the token always comes from the caller; the
  library uses it but never acquires or persists it), or
- external network infrastructure (SOCKS5, when used, stays invisible to
  the terminal abstraction).

The `hubterm` command itself, and everything under `examples/`,
are just consumers of this library, built the same way your own code
would be; none of it is part of the package's public API.

## Development

Install from a checkout with the test dependencies (they include `asyncssh`
and `ruff`):

```bash
python3 -m pip install -e ".[test]"
```

The commit check is the unit suite, which also runs `ruff check` and
`ruff format --check`:

```bash
python3 -m pytest -m unit -q -p no:cacheprovider
```

Run the loopback integration suite:

```bash
timeout --signal=TERM 130s python3 -m pytest -q -m integration
```

Lint and format by hand:

```bash
ruff check .
ruff format .
```

Integration tests create their own temporary certificate, Jupyter service,
and SOCKS5 relay. They use loopback only: no real Jupyter connection,
external DNS, or external network destination is used.

## Security boundary

The remote terminal executes with the permissions of the Jupyter account.
An authorized SSH key is that account: with SCP enabled it can read, write,
and delete the whole file tree. Keep `--listen-host` at `127.0.0.1` unless
you accept that exposure. `--insecure-tls` is only for a local server you
already trust.
Do not expose this library or its SSH listener (`ssh-server`, with or without
`--enable-scp`, or `scp-server`) as unrestricted shell or filesystem access
to an AI agent. If you integrate it with MCP, treat the terminal and the
file bridge as internal implementation details and expose only narrow,
validated tools.
