import json

import pytest

from hubterm import protocol

pytestmark = pytest.mark.unit


def test_encode_stdin_produces_terminado_shape():
    assert json.loads(protocol.encode_stdin("echo test\r")) == ["stdin", "echo test\r"]


def test_encode_stdin_preserves_unicode():
    assert json.loads(protocol.encode_stdin("olá 😀\r")) == ["stdin", "olá 😀\r"]


def test_encode_set_size_produces_terminado_shape():
    assert json.loads(protocol.encode_set_size(24, 80)) == ["set_size", 24, 80]


def test_decode_message_returns_kind_and_data():
    assert protocol.decode_message(b'["stdout", "hello"]') == ("stdout", "hello")


def test_decode_message_returns_disconnect_with_null_data():
    assert protocol.decode_message(b'["disconnect", null]') == ("disconnect", None)


def test_decode_message_rejects_malformed_json():
    assert protocol.decode_message(b"not json") == ("invalid", None)


def test_decode_message_rejects_invalid_utf8():
    assert protocol.decode_message(b"\xff") == ("invalid", None)


def test_decode_message_rejects_wrong_length_array():
    assert protocol.decode_message(b'["stdout", "a", "b"]') == ("invalid", None)


def test_decode_message_rejects_non_string_kind():
    assert protocol.decode_message(b"[1, 2]") == ("invalid", None)


def test_decode_message_rejects_non_array_payload():
    assert protocol.decode_message(b'{"stdout": "ok"}') == ("invalid", None)
