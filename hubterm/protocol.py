"""Pure encode/decode helpers for the Jupyter terminal (Terminado) protocol.

No I/O happens here. These functions map between opaque terminal-level
values (text, rows/columns) and the JSON message shapes the Jupyter Server's
terminal WebSocket expects, and back.
"""

import json


def encode_stdin(text: str) -> bytes:
    return json.dumps(["stdin", text]).encode()


def encode_set_size(rows: int, cols: int) -> bytes:
    return json.dumps(["set_size", rows, cols]).encode()


def decode_message(payload: bytes) -> tuple[str, object]:
    """Terminado payloads are arbitrary JSON: text for stdout/stderr, but
    e.g. a JSON object for the server's initial "setup" message. Callers
    that only want text output must check the type themselves."""
    try:
        message = json.loads(payload.decode())
    except (UnicodeDecodeError, ValueError, TypeError):
        return "invalid", None
    if not isinstance(message, list) or len(message) != 2 or not isinstance(message[0], str):
        return "invalid", None
    return message[0], message[1]
