"""Shared PNG renderer: one kaleido browser for the daemon and its workers.

kaleido>=1 drives a headless Chrome that costs ~430-450 MB per process.
Light chart ops run inside alpha-engined and reuse its persistent renderer,
but every forked heavy call that exports PNGs (``render_report`` with
``png_dir``) used to start a browser of its own. Under the daemon,
``serve`` listens on a private Unix socket (``<endpoint>.render.sock``,
mode 0600) and exports
``ALPHA_ENGINE_RENDER_SOCKET`` before the forkserver starts, so forked
workers send the figure JSON there and get the PNG bytes back
(``viz.render._write_image``); the daemon renders them on its single
persistent browser, serialised by the same export lock as its own charts.
Outside the daemon (CLI, library, golden in-process) the variable is unset
and rendering stays in-process; any IPC failure (daemon gone, timeout,
render error) also falls back to an in-process render.

Wire format (one request per connection): ``!II`` header/body lengths,
the JSON header ``{"width", "height", "scale"}`` and the figure JSON
(``Figure.to_json()``); the reply is ``!BI`` status (0 = ok) + length,
then the PNG bytes or a UTF-8 error message.

Importing this module is light (stdlib only); plotly is imported by the
first render. ``ALPHA_ENGINE_SHARED_RENDERER=0`` keeps the daemon from
starting it (every worker renders in-process, the pre-P3c behaviour).
"""
from __future__ import annotations

import contextlib
import json
import os
import socket
import sys
import struct
import tempfile
import threading
from pathlib import Path

SOCKET_ENV = "ALPHA_ENGINE_RENDER_SOCKET"
ENABLE_ENV = "ALPHA_ENGINE_SHARED_RENDERER"
#: client side: connect + full round trip (queued behind other exports)
TIMEOUT_S = 120.0
MAX_BODY = 256 * 2**20

_REQ = struct.Struct("!II")
_REP = struct.Struct("!BI")
#: socket path this process serves (it renders locally, never to itself)
_SERVING: dict = {"path": None}


def enabled() -> bool:
    return os.environ.get(ENABLE_ENV, "1").strip().lower() not in (
        "0", "false", "no", "off")


def _recv_exact(conn: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(min(n - len(buf), 1 << 20))
        if not chunk:
            raise ConnectionError("renderer connection closed early")
        buf += chunk
    return bytes(buf)


# ------------------------------------------------------------- client
def render_png(fig_json: str, width: int, height: int,
               scale: float) -> bytes | None:
    """PNG bytes from the shared renderer, or None when there is none (not
    under the daemon, this process is the renderer, or any failure: the
    caller then renders in-process)."""
    path = os.environ.get(SOCKET_ENV, "").strip()
    if not path or path == _SERVING["path"]:
        return None
    try:
        hdr = json.dumps({"width": width, "height": height,
                          "scale": scale}).encode()
        body = fig_json.encode("utf-8")
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(TIMEOUT_S)
            s.connect(path)
            s.sendall(_REQ.pack(len(hdr), len(body)) + hdr + body)
            status, n = _REP.unpack(_recv_exact(s, _REP.size))
            payload = _recv_exact(s, n)
    except (OSError, ValueError, struct.error):
        return None
    return payload if status == 0 and payload else None


# ------------------------------------------------------------- server
def _render(header: dict, body: bytes) -> bytes:
    from .viz.render import render_png_bytes
    fig = json.loads(body)
    return render_png_bytes(fig, width=int(header["width"]),
                            height=int(header["height"]),
                            scale=float(header["scale"]))


def _handle(conn: socket.socket) -> None:
    with conn:
        try:
            conn.settimeout(TIMEOUT_S)
            nh, nb = _REQ.unpack(_recv_exact(conn, _REQ.size))
            if nh > 4096 or nb > MAX_BODY:
                raise ValueError("render request too large")
            header = json.loads(_recv_exact(conn, nh))
            png = _render(header, _recv_exact(conn, nb))
            reply = _REP.pack(0, len(png)) + png
        except Exception as e:  # noqa: BLE001 - reported to the client
            msg = f"{type(e).__name__}: {e}".encode()[:2000]
            reply = _REP.pack(1, len(msg)) + msg
        with contextlib.suppress(OSError):
            conn.sendall(reply)


class RenderServer:
    """Accept loop on a private socket (0600; the daemon passes a path next
    to its own endpoint, so a restart reuses it even after ``kill -9``;
    default: a fresh 0700 temp dir); one thread per connection, renders
    serialised by ``viz.render``'s export lock."""

    def __init__(self, path: str | None = None):
        if path is not None and len(str(path)) > 100:   # sun_path limit
            path = None
        if path is None:
            base = os.environ.get("XDG_RUNTIME_DIR") or "/tmp"
            if not os.path.isdir(base) or len(base) > 60:
                base = "/tmp"
            self._dir = tempfile.mkdtemp(prefix="ae-render-", dir=base)
            path = os.path.join(self._dir, "render.sock")
        else:
            self._dir = None
        self.path = str(path)
        self.requests = 0
        self._sock: socket.socket | None = None

    def start(self) -> "RenderServer":
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        with contextlib.suppress(FileNotFoundError):
            os.unlink(self.path)
        old = os.umask(0o177)
        try:
            s.bind(self.path)
        finally:
            os.umask(old)
        s.listen(64)
        self._sock = s
        _SERVING["path"] = self.path
        threading.Thread(target=self._loop, name="ae-render-accept",
                         daemon=True).start()
        return self

    def _loop(self) -> None:
        while self._sock is not None:
            try:
                conn, _ = self._sock.accept()
            except OSError:
                return
            self.requests += 1
            threading.Thread(target=_handle, args=(conn,),
                             name="ae-render", daemon=True).start()

    def stop(self) -> None:
        s, self._sock = self._sock, None
        if s is not None:
            with contextlib.suppress(OSError):
                s.close()
        with contextlib.suppress(OSError):
            os.unlink(self.path)
        if self._dir:
            with contextlib.suppress(OSError):
                Path(self._dir).rmdir()
        if _SERVING["path"] == self.path:
            _SERVING["path"] = None
        if "alpha_engine.viz.render" in sys.modules:   # started a browser
            sys.modules["alpha_engine.viz.render"].stop_kaleido_server()
