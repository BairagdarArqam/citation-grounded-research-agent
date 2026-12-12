"""Shared pytest fixtures.

Project rule: tests must never call real LLMs or APIs. The fixture below enforces that
in code, so a forgotten fake fails loudly instead of silently hitting the network.
"""

import socket

import pytest


@pytest.fixture(autouse=True)
def block_network(monkeypatch):
    """Make every test fail if it tries to open a network connection.

    Requirements:
    - Applies to every test automatically (``autouse=True`` already does this).
    - Any attempt to connect a socket must raise ``RuntimeError`` whose message
      contains "Network access is disabled in tests".
    - Must be undone after each test (use ``monkeypatch``, which restores the
      original automatically, rather than assigning to ``socket`` attributes directly).

    Hints:
    - ``socket.socket`` is a Python class, so you can replace its ``connect``
      method with ``monkeypatch.setattr(socket.socket, "connect", ...)``.
    - ``socket.create_connection`` and libraries such as httpx all end up calling
      ``socket.socket.connect``, so patching that one method covers them.
    - Think about ``connect_ex`` too: it is a second way to connect.

    Tests for this fixture are in ``tests/test_network_guard.py``.
    """

    def _refuse(*args, **kwargs):
        raise RuntimeError("Network access is disabled in tests")

    monkeypatch.setattr(socket.socket, "connect", _refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", _refuse)
