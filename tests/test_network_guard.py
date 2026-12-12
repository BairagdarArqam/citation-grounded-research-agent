"""Tests for the autouse ``block_network`` fixture in conftest.py.

These connect to 127.0.0.1 on a port with nothing listening, so even when the
guard is missing they fail fast (connection refused) rather than reaching the internet.
"""

import socket

import pytest

BLOCKED_MSG = "Network access is disabled in tests"
CLOSED_PORT = ("127.0.0.1", 9)


def test_socket_connect_is_blocked():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        with pytest.raises(RuntimeError, match=BLOCKED_MSG):
            s.connect(CLOSED_PORT)


def test_socket_connect_ex_is_blocked():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        with pytest.raises(RuntimeError, match=BLOCKED_MSG):
            s.connect_ex(CLOSED_PORT)


def test_create_connection_is_blocked():
    with pytest.raises(RuntimeError, match=BLOCKED_MSG):
        socket.create_connection(CLOSED_PORT, timeout=1)
