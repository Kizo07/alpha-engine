"""stdio <-> alpha-engined proxy behind ``python -m alpha_engine.mcp_server``.

Every MCP client launches
``python -m alpha_engine.mcp_server`` over stdio. Since v2 P1b that command
is a light proxy to one shared daemon (``alpha-engine daemon serve``)
instead of a full engine per agent:

* **Light**: stdlib + PyYAML only (no numpy/pandas/duckdb/fastmcp), so a
  shim costs ~15-25 MB RSS. Works with any interpreter that can import this
  package (the uv ``.venv`` or the conda env with ``PYTHONPATH=src``).
* **Transport**: MCP streamable HTTP in *stateless* JSON mode, over a Unix
  socket (default ``$XDG_RUNTIME_DIR/alpha-engine/<key>.sock``, ``key`` =
  hash of repo root + data dir) or loopback TCP with a bearer token read
  from a 0600 file. Stateless means a daemon restart loses no session.
* **Autostart**: if the daemon does not answer ``/health``, the shim starts
  it -- ``systemctl --user start alpha-engined`` when ``daemon.autostart:
  systemd`` and the unit is installed (default endpoint only), else a
  detached ``python -m alpha_engine.daemon serve``. A spawn lock plus the
  daemon's own singleton lock make 30 simultaneous shims start exactly one
  daemon. If it is still not healthy after ``daemon.start_timeout_s`` the
  shim falls back to in-process serving (legacy) with a warning on stderr.
* **Reconnect**: a request that could not be delivered is re-sent after the
  daemon is back (that is a first delivery, not a retry). A request lost
  mid-flight (daemon killed) is retried once if it is idempotent -- every
  method except ``tools/call`` of a write tool (``refresh_data``), which is
  never retried and gets a JSON-RPC error instead.

Environment (all optional; ``config.yaml`` ``daemon:`` supplies defaults):

  ALPHA_ENGINE_MCP_MODE           proxy (default) | inprocess
  ALPHA_ENGINE_DAEMON_SOCKET      Unix socket path
  ALPHA_ENGINE_DAEMON_URL         http://127.0.0.1:PORT (loopback TCP)
  ALPHA_ENGINE_DAEMON_TOKEN_FILE  token file for TCP (mode 0600)
  ALPHA_ENGINE_DAEMON_AUTOSTART   spawn | systemd | off
  ALPHA_ENGINE_DAEMON_PYTHON      interpreter for a spawned daemon
  ALPHA_ENGINE_SNAPSHOT_ID        pin every call of this agent to a snapshot
  ALPHA_ENGINE_PROFILE            tool profile: all (default) | research |
                                  spark | admin (comma-combinable), sent
                                  as X-AE-Profile on every request

The never-retried (write) tools come from the daemon's ``/health``
(``write_tools``, derived from the ``@op`` registry); ``WRITE_TOOLS`` is
only the fallback for a daemon that does not report them.
"""
from __future__ import annotations

import contextlib
import fcntl
import hashlib
import http.client
import json
import os
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

ENV_MODE = "ALPHA_ENGINE_MCP_MODE"
ENV_SOCKET = "ALPHA_ENGINE_DAEMON_SOCKET"
ENV_URL = "ALPHA_ENGINE_DAEMON_URL"
ENV_TOKEN_FILE = "ALPHA_ENGINE_DAEMON_TOKEN_FILE"
ENV_AUTOSTART = "ALPHA_ENGINE_DAEMON_AUTOSTART"
ENV_PYTHON = "ALPHA_ENGINE_DAEMON_PYTHON"
ENV_SNAPSHOT = "ALPHA_ENGINE_SNAPSHOT_ID"
ENV_PROFILE = "ALPHA_ENGINE_PROFILE"

UNIT = "alpha-engined.service"
MCP_PATH = "/mcp"
HEALTH_PATH = "/health"
#: fallback never-retry set (the daemon reports the registry's write ops)
WRITE_TOOLS = frozenset({"refresh_data"})
#: headers the daemon reads (caller identity / snapshot pin)
H_CLIENT = "X-AE-Client"
H_SHIM_PID = "X-AE-Shim-Pid"
H_SNAPSHOT = "X-AE-Snapshot"
H_PROFILE = "X-AE-Profile"

_REPO = Path(__file__).resolve().parents[2]


# ------------------------------------------------------------- settings
@dataclass(frozen=True)
class Endpoint:
    kind: str                      # "uds" | "tcp"
    path: str | None = None
    host: str | None = None
    port: int | None = None
    token_file: str | None = None
    default: bool = False          # the config/default endpoint (no env override)

    def label(self) -> str:
        return self.path if self.kind == "uds" else f"http://{self.host}:{self.port}"

    @property
    def lock_base(self) -> str:
        if self.kind == "uds":
            return str(self.path)
        return str(runtime_dir() / f"tcp-{self.host}-{self.port}")


def _runtime_base() -> str:
    """Per-user runtime base that does not depend on the caller's env.

    MCP hosts (agent CLIs, fastmcp's StdioTransport, ...) spawn the shim with a
    scrubbed environment, so ``XDG_RUNTIME_DIR`` may be missing even though
    the systemd daemon resolved its socket under ``/run/user/<uid>``.
    """
    uid = os.getuid()
    xdg = os.environ.get("XDG_RUNTIME_DIR")
    if xdg:
        return xdg
    run_user = f"/run/user/{uid}"
    if os.path.isdir(run_user) and os.access(run_user, os.W_OK):
        return run_user
    return f"/tmp/alpha-engine-{uid}"


def runtime_dir() -> Path:
    base = _runtime_base()
    d = Path(base) / "alpha-engine"
    d.mkdir(mode=0o700, parents=True, exist_ok=True)
    return d


def _cfg() -> dict:
    try:
        from .config import load_config
        return load_config() or {}
    except Exception:  # noqa: BLE001 - shim must start without config
        return {}


def daemon_settings(cfg: dict | None = None) -> dict:
    """``config.yaml`` ``daemon:`` merged with defaults and env overrides."""
    cfg = _cfg() if cfg is None else cfg
    d = dict(cfg.get("daemon") or {})
    venv_py = _REPO / ".venv" / "bin" / "python"
    out = {
        "mode": (os.environ.get(ENV_MODE) or d.get("mode") or "proxy").strip().lower(),
        "autostart": (os.environ.get(ENV_AUTOSTART) or d.get("autostart")
                      or "spawn").strip().lower(),
        "python": (os.environ.get(ENV_PYTHON) or d.get("python")
                   or (str(venv_py) if venv_py.exists() else sys.executable)),
        "start_timeout_s": float(d.get("start_timeout_s", 90)),
        "idle_exit_s": float(d.get("idle_exit_s", 3600)),
        "socket": d.get("socket"),
        "host": d.get("host"),
        "port": d.get("port"),
        "token_file": d.get("token_file"),
        "request_timeout_s": float(d.get("request_timeout_s", 4000)),
    }
    return out


def _data_root(cfg: dict) -> str:
    try:
        from .config import data_dir
        return str(data_dir(cfg or None).resolve())
    except Exception:  # noqa: BLE001
        return str((_REPO / "data").resolve())


def default_socket(cfg: dict | None = None) -> str:
    cfg = _cfg() if cfg is None else cfg
    key = hashlib.sha256(f"{_REPO}\0{_data_root(cfg)}".encode()).hexdigest()[:12]
    return str(runtime_dir() / f"{key}.sock")


def endpoint(cfg: dict | None = None, socket_path: str | None = None,
             host: str | None = None, port: int | None = None) -> Endpoint:
    """Where the daemon listens: explicit args > env > config > default."""
    cfg = _cfg() if cfg is None else cfg
    st = daemon_settings(cfg)
    if socket_path:
        return Endpoint("uds", path=str(Path(socket_path).expanduser()))
    if host or port:
        return Endpoint("tcp", host=host or "127.0.0.1", port=int(port or 0),
                        token_file=_token_file(st))
    env_sock = os.environ.get(ENV_SOCKET, "").strip()
    if env_sock:
        return Endpoint("uds", path=str(Path(env_sock).expanduser()))
    env_url = os.environ.get(ENV_URL, "").strip()
    if env_url:
        hp = env_url.split("://", 1)[-1].rstrip("/")
        h, _, p = hp.rpartition(":")
        return Endpoint("tcp", host=h or "127.0.0.1", port=int(p),
                        token_file=_token_file(st))
    default = not os.environ.get("ALPHA_ENGINE_DATA_DIR", "").strip()
    if st["host"] or st["port"]:
        return Endpoint("tcp", host=str(st["host"] or "127.0.0.1"),
                        port=int(st["port"]), token_file=_token_file(st),
                        default=default)
    if st["socket"]:
        return Endpoint("uds", path=str(Path(str(st["socket"])).expanduser()),
                        default=default)
    return Endpoint("uds", path=default_socket(cfg), default=default)


def _token_file(st: dict) -> str:
    return str(Path(os.environ.get(ENV_TOKEN_FILE) or st.get("token_file")
                    or runtime_dir() / "daemon.token").expanduser())


def read_token(ep: Endpoint) -> str | None:
    if ep.kind != "tcp" or not ep.token_file:
        return None
    try:
        st = os.stat(ep.token_file)
        if st.st_mode & 0o077:
            raise PermissionError(f"{ep.token_file} must be mode 0600")
        return Path(ep.token_file).read_text().strip()
    except FileNotFoundError:
        return None


# ------------------------------------------------------------ transport
class _UDSConnection(http.client.HTTPConnection):
    def __init__(self, path: str, timeout: float | None):
        super().__init__("localhost", timeout=timeout)
        self._path = path

    def connect(self) -> None:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        if self.timeout is not None:
            s.settimeout(self.timeout)
        s.connect(self._path)
        self.sock = s


class NotDelivered(ConnectionError):
    """Could not connect: the request never reached the daemon."""


class LostInFlight(ConnectionError):
    """Connected and sent, but the connection died before a response."""


def _conn(ep: Endpoint, timeout: float | None):
    if ep.kind == "uds":
        return _UDSConnection(str(ep.path), timeout)
    return http.client.HTTPConnection(str(ep.host), int(ep.port or 0),
                                      timeout=timeout)


def http_request(ep: Endpoint, method: str, path: str, body: bytes | None = None,
                 headers: dict | None = None, timeout: float | None = 10.0,
                 connect_timeout: float = 5.0) -> tuple[int, str, bytes]:
    """One HTTP exchange; raises NotDelivered / LostInFlight."""
    hdrs = dict(headers or {})
    tok = read_token(ep)
    if tok:
        hdrs["Authorization"] = f"Bearer {tok}"
    c = _conn(ep, connect_timeout)
    try:
        try:
            c.connect()
        except OSError as e:
            raise NotDelivered(str(e)) from e
        c.sock.settimeout(timeout)
        try:
            c.request(method, path, body=body, headers=hdrs)
            r = c.getresponse()
            data = r.read()
            return r.status, (r.getheader("content-type") or ""), data
        except (OSError, http.client.HTTPException) as e:
            raise LostInFlight(f"{type(e).__name__}: {e}") from e
    finally:
        with contextlib.suppress(Exception):
            c.close()


def health(ep: Endpoint, timeout: float = 3.0) -> dict | None:
    try:
        status, _ct, data = http_request(ep, "GET", HEALTH_PATH,
                                         timeout=timeout, connect_timeout=timeout)
    except ConnectionError:
        return None
    if status != 200:
        return None
    try:
        doc = json.loads(data)
    except ValueError:
        return None
    return doc if doc.get("status") == "ok" else None


# ------------------------------------------------------------ autostart
@contextlib.contextmanager
def _flock(path: str, timeout: float):
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    deadline = time.monotonic() + timeout
    try:
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"lock {path} busy") from None
                time.sleep(0.05)
        yield
    finally:
        os.close(fd)


def daemon_lock_held(ep: Endpoint) -> bool:
    """True when a daemon process holds the endpoint's singleton lock
    (running, or still starting up)."""
    path = ep.lock_base + ".lock"
    try:
        fd = os.open(path, os.O_RDWR)
    except FileNotFoundError:
        return False
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(fd, fcntl.LOCK_UN)
        return False
    except BlockingIOError:
        return True
    finally:
        os.close(fd)


def _unit_installed() -> bool:
    base = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return (base / "systemd" / "user" / UNIT).is_file()


def _log(msg: str) -> None:
    try:
        sys.stderr.write(f"alpha_engine shim[{os.getpid()}]: {msg}\n")
        sys.stderr.flush()
    except Exception:  # noqa: BLE001
        pass


def _daemon_log_path() -> Path:
    try:
        from .config import data_dir
        d = data_dir() / "logs"
    except Exception:  # noqa: BLE001
        d = runtime_dir()
    d.mkdir(parents=True, exist_ok=True)
    p = d / "daemon.log"
    with contextlib.suppress(OSError):
        if p.stat().st_size > 50 * 2**20:
            os.replace(p, p.with_suffix(".log.1"))
    return p


def start_daemon(ep: Endpoint, st: dict) -> str:
    """Start a daemon for `ep` (systemd unit or detached spawn)."""
    if st["autostart"] == "systemd" and ep.default and _unit_installed():
        r = subprocess.run(["systemctl", "--user", "start", "--no-block", UNIT],
                           capture_output=True, text=True, timeout=30)
        if r.returncode == 0:
            return "systemd"
        _log(f"systemctl start {UNIT} failed ({r.stderr.strip()}); spawning")
    argv = [st["python"], "-m", "alpha_engine.daemon", "serve",
            "--idle-exit", str(int(st["idle_exit_s"]))]
    if ep.kind == "uds":
        argv += ["--socket", str(ep.path)]
    else:
        argv += ["--host", str(ep.host), "--port", str(ep.port)]
    env = dict(os.environ)
    src = str(_REPO / "src")
    env["PYTHONPATH"] = os.pathsep.join(
        [src] + [p for p in env.get("PYTHONPATH", "").split(os.pathsep)
                 if p and p != src])
    env.pop(ENV_MODE, None)
    env.pop(ENV_PROFILE, None)    # per request (header), never daemon-wide
    log = open(_daemon_log_path(), "ab")  # noqa: SIM115 - handed to the child
    try:
        subprocess.Popen(argv, cwd=str(_REPO), env=env, stdin=subprocess.DEVNULL,
                         stdout=log, stderr=subprocess.STDOUT,
                         start_new_session=True, close_fds=True)
    finally:
        log.close()
    return "spawn"


def wait_healthy(ep: Endpoint, timeout: float) -> dict | None:
    deadline = time.monotonic() + timeout
    delay = 0.05
    while True:
        h = health(ep, timeout=min(3.0, max(0.5, deadline - time.monotonic())))
        if h is not None:
            return h
        if time.monotonic() >= deadline:
            return None
        time.sleep(delay)
        delay = min(0.5, delay * 1.5)


def ensure_daemon(ep: Endpoint, st: dict) -> dict | None:
    """Health of a running daemon, starting one if needed (None = gave up)."""
    h = health(ep)
    if h is not None or st["autostart"] == "off":
        return h
    timeout = st["start_timeout_s"]
    try:
        with _flock(ep.lock_base + ".spawn.lock", timeout):
            h = health(ep)
            if h is not None:
                return h
            if not daemon_lock_held(ep):
                how = start_daemon(ep, st)
                _log(f"started daemon ({how}) for {ep.label()}")
            return wait_healthy(ep, timeout)
    except TimeoutError:
        return health(ep)


# ---------------------------------------------------------------- proxy
_TRACE = os.environ.get("ALPHA_ENGINE_SHIM_TRACE", "").strip()


def _trace(msg: str) -> None:
    """Debug aid: ALPHA_ENGINE_SHIM_TRACE=<dir> logs every message."""
    try:
        with open(Path(_TRACE) / f"shim-{os.getpid()}.trace", "a") as fh:
            fh.write(f"{time.time():.3f} {msg}\n")
    except OSError:
        pass


def _err(rid, code: int, message: str, data: dict | None = None) -> dict:
    e: dict = {"code": code, "message": message}
    if data:
        e["data"] = data
    return {"jsonrpc": "2.0", "id": rid, "error": e}


def _sse_messages(body: bytes) -> list[bytes]:
    out, cur = [], []
    for line in body.splitlines():
        if line.startswith(b"data:"):
            cur.append(line[5:].strip())
        elif not line.strip() and cur:
            out.append(b"".join(cur))
            cur = []
    if cur:
        out.append(b"".join(cur))
    return out


class Proxy:
    def __init__(self, ep: Endpoint, st: dict, stdin=None, stdout=None):
        self.ep, self.st = ep, st
        self.stdin = stdin or sys.stdin.buffer
        self.stdout = stdout or sys.stdout.buffer
        self.out_lock = threading.Lock()
        self.reconnect_lock = threading.Lock()
        self.pool = ThreadPoolExecutor(max_workers=32,
                                       thread_name_prefix="ae-shim")
        self.protocol: str | None = None
        self.client = f"shim/{os.getpid()}"
        self.snapshot = os.environ.get(ENV_SNAPSHOT, "").strip() or None
        self.profile = os.environ.get(ENV_PROFILE, "").strip() or None
        self.write_tools: frozenset = WRITE_TOOLS
        self.cancelled: set = set()

    # -- output
    def write(self, data: bytes | dict) -> None:
        if isinstance(data, dict):
            data = json.dumps(data, separators=(",", ":")).encode()
        # raw newlines can only be inter-token whitespace in JSON
        data = data.replace(b"\r", b"").replace(b"\n", b"")
        if _TRACE:
            _trace(f"OUT {data[:300]!r}")
        with self.out_lock:
            self.stdout.write(data + b"\n")
            self.stdout.flush()

    def headers(self) -> dict:
        h = {"Content-Type": "application/json",
             "Accept": "application/json, text/event-stream",
             H_CLIENT: self.client, H_SHIM_PID: str(os.getpid())}
        if self.protocol:
            h["mcp-protocol-version"] = self.protocol
        if self.snapshot:
            h[H_SNAPSHOT] = self.snapshot
        if self.profile:
            h[H_PROFILE] = self.profile
        return h

    def learn(self, h: dict | None) -> None:
        """Take the daemon's never-retry set from its /health doc."""
        tools = (h or {}).get("write_tools")
        if isinstance(tools, list):
            self.write_tools = frozenset(str(t) for t in tools)

    def _reconnect(self) -> bool:
        with self.reconnect_lock:
            h = ensure_daemon(self.ep, self.st)
            self.learn(h)
            return h is not None

    def idempotent(self, msg: dict) -> bool:
        if msg.get("method") != "tools/call":
            return True
        name = ((msg.get("params") or {}).get("name") or "")
        return name not in self.write_tools

    # -- one message
    def forward(self, msg: dict, raw: bytes) -> list:
        """Send one message; returns what to write back to the client."""
        rid = msg.get("id")
        is_request = "id" in msg and "method" in msg
        retried = False
        undelivered = 0
        while True:
            try:
                status, ctype, body = http_request(
                    self.ep, "POST", MCP_PATH, body=raw, headers=self.headers(),
                    timeout=self.st["request_timeout_s"])
                break
            except NotDelivered as e:
                undelivered += 1
                if undelivered <= 2 and self._reconnect():
                    continue
                if not is_request:
                    return []
                return [_err(rid, -32000, "alpha_engine daemon unavailable",
                             {"endpoint": self.ep.label(), "detail": str(e)})]
            except LostInFlight as e:
                if not is_request:
                    return []
                if self.idempotent(msg) and not retried:
                    retried = True
                    _log(f"daemon connection lost ({e}); "
                         f"retrying {msg.get('method')} once")
                    if self._reconnect():
                        continue
                tool = (msg.get("params") or {}).get("name")
                return [_err(
                    rid, -32001,
                    "alpha_engine daemon connection lost during the call"
                    + ("" if self.idempotent(msg) else
                       f"; {tool} changes state and was not retried "
                       "(it may or may not have completed)"),
                    {"endpoint": self.ep.label(), "detail": str(e),
                     "retried": retried})]
        if not is_request or (status == 202 and not body):
            return []
        if rid in self.cancelled:
            self.cancelled.discard(rid)
            return []
        if ctype.startswith("text/event-stream"):
            return _sse_messages(body)
        if body:
            try:
                doc = json.loads(body)
            except ValueError:
                doc = None
            if isinstance(doc, list) or (isinstance(doc, dict)
                                         and "jsonrpc" in doc):
                return [body]
        return [_err(rid, -32603, f"daemon HTTP {status}",
                     {"body": body[:500].decode("utf-8", "replace")})]

    def handle_line(self, line: bytes) -> None:
        line = line.strip()
        if not line:
            return
        if _TRACE:
            _trace(f"IN  {line[:300]!r}")
        try:
            msg = json.loads(line)
        except ValueError:
            self.write(_err(None, -32700, "Parse error"))
            return
        if isinstance(msg, list):
            self.pool.submit(self._safe_forward, {"method": "batch"}, line)
            return
        method = msg.get("method")
        if method is None:
            return  # client response to a server request: unsupported (stateless)
        if method == "initialize":
            info = (msg.get("params") or {}).get("clientInfo") or {}
            if info.get("name"):
                self.client = (f"{info.get('name')}/{info.get('version', '')}"
                               .rstrip("/"))
            # answered before anything else is read, so the negotiated
            # protocol version goes on every later request
            for data in self._safe_forward(msg, line, write=False):
                with contextlib.suppress(ValueError, AttributeError, TypeError):
                    doc = data if isinstance(data, dict) else json.loads(data)
                    pv = (doc.get("result") or {}).get("protocolVersion")
                    if pv:
                        self.protocol = pv
                self.write(data)
            return
        if method == "notifications/cancelled":
            rid = (msg.get("params") or {}).get("requestId")
            if rid is not None:
                self.cancelled.add(rid)
            return
        self.pool.submit(self._safe_forward, msg, line)

    def _safe_forward(self, msg: dict, raw: bytes, write: bool = True) -> list:
        try:
            out = self.forward(msg, raw)
        except Exception as e:  # noqa: BLE001 - never kill the reader
            out = ([_err(msg.get("id"), -32603, f"shim error: {e}")]
                   if "id" in msg and msg.get("method") else [])
        if write:
            for data in out:
                self.write(data)
        return out

    def run(self) -> None:
        try:
            for line in iter(self.stdin.readline, b""):
                self.handle_line(line)
        except (KeyboardInterrupt, BrokenPipeError):
            pass
        finally:
            self.pool.shutdown(wait=True, cancel_futures=False)


# ----------------------------------------------------------------- main
def main() -> bool:
    """Serve stdio via the daemon. Returns False when the caller must
    serve in-process instead (mode=inprocess, or the daemon is unreachable).
    Never imports the engine."""
    cfg = _cfg()
    st = daemon_settings(cfg)
    if st["mode"] == "inprocess":
        return False
    try:
        ep = endpoint(cfg)
    except Exception as e:  # noqa: BLE001
        _log(f"bad daemon endpoint config ({e}); serving in-process (legacy)")
        return False
    h = ensure_daemon(ep, st)
    if h is None:
        _log(f"WARNING: daemon at {ep.label()} unreachable "
             f"(autostart={st['autostart']}); serving in-process (legacy)")
        return False
    proxy = Proxy(ep, st)
    proxy.learn(h)
    proxy.run()
    return True


if __name__ == "__main__":  # pragma: no cover - use `-m alpha_engine.mcp_server`
    if not main():
        sys.exit(3)
