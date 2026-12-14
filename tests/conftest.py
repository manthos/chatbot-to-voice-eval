import socket

import pytest


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """No test may open a connection or resolve a name: models are always faked.

    The guard raises RuntimeError, not OSError, so the client's retry logic cannot swallow it.
    """

    def refuse(*args, **kwargs):
        raise RuntimeError("network access is disabled in tests")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
