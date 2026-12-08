"""Offline guard for Python subprocesses spawned by tests (CLI, daemon,
dbt): ``tests/conftest.py`` prepends this directory to ``PYTHONPATH`` for
tests not marked ``network``. Non-loopback inet connects and DNS lookups
raise; each attempt is appended to ``$ALPHA_ENGINE_NETGUARD_LOG`` so the
test fails even when the subprocess swallows the error."""
import ipaddress
import os
import socket

_LOCAL = {"localhost", "localhost.localdomain", "ip6-localhost", ""}


def _is_local(host) -> bool:
    if host is None:
        return True
    if isinstance(host, bytes):
        host = host.decode()
    host = str(host).strip("[]").lower()
    if host in _LOCAL:
        return True
    try:
        ip = ipaddress.ip_address(host.split("%")[0])
    except ValueError:
        return False
    return ip.is_loopback or ip.is_unspecified


def _block(what: str) -> OSError:
    log = os.environ.get("ALPHA_ENGINE_NETGUARD_LOG")
    if log:
        try:
            with open(log, "a") as f:
                f.write(f"pid {os.getpid()}: {what}\n")
        except OSError:
            pass
    return ConnectionRefusedError(f"offline test guard: {what} blocked")


if os.environ.get("ALPHA_ENGINE_NETGUARD") == "1":
    _connect, _connect_ex = socket.socket.connect, socket.socket.connect_ex
    _gai = socket.getaddrinfo

    def _check(sock, address):
        if sock.family in (socket.AF_INET, socket.AF_INET6) and isinstance(
                address, tuple) and not _is_local(address[0]):
            raise _block(f"connect {address[0]!r}")

    def connect(self, address):
        _check(self, address)
        return _connect(self, address)

    def connect_ex(self, address):
        _check(self, address)
        return _connect_ex(self, address)

    def getaddrinfo(host, *a, **k):
        if not _is_local(host):
            raise _block(f"DNS {host!r}")
        return _gai(host, *a, **k)

    socket.socket.connect = connect
    socket.socket.connect_ex = connect_ex
    socket.getaddrinfo = getaddrinfo
