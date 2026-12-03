"""Test configuration.

* Network access is blocked for every test unless it is marked ``live``.
* Live tests run only with ``pytest -m live``.
"""
from __future__ import annotations

import socket

import pytest


def pytest_configure(config):
    config.addinivalue_line("markers", "live: needs the internet (run with: pytest -m live)")


def pytest_collection_modifyitems(config, items):
    markexpr = config.getoption("-m") or ""
    if "live" in markexpr:
        return
    skip = pytest.mark.skip(reason="live test: run with `pytest -m live`")
    for item in items:
        if "live" in item.keywords:
            item.add_marker(skip)


class NetworkBlocked(RuntimeError):
    pass


@pytest.fixture(autouse=True)
def _block_network(request, monkeypatch):
    if "live" in request.keywords:
        yield
        return

    def guard(*args, **kwargs):
        raise NetworkBlocked("network access attempted in an offline test")

    monkeypatch.setattr(socket.socket, "connect", guard)
    monkeypatch.setattr(socket.socket, "connect_ex", guard)
    monkeypatch.setattr(socket, "create_connection", guard)
    monkeypatch.setattr(socket, "getaddrinfo", guard)
    yield
