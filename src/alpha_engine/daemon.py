"""alpha-engined: one shared MCP daemon for every agent (v2 P1b).

    alpha-engine daemon serve [--socket PATH | --host 127.0.0.1 --port N]
    alpha-engine daemon status | stop | endpoint

Processes::

    stdio shims (python -m alpha_engine.mcp_server, ~20 MB each)
          |  MCP streamable HTTP, stateless JSON, Unix socket (or loopback+token)
    daemon (uvicorn + the existing FastMCP object)
      |-- light tools: in-process, bounded concurrency (light_slots)
      |-- heavy tools: fresh fork per call from a forkserver preloaded with
      |   the engine + panel mappings; global heavy semaphore sized from a
      |   memory budget; hard timeout kills the child's process group
      |-- write tools (refresh_data): forked, one at a time, never cached
      `-- result cache (data/cache/results) + single-flight of identical calls

State is only snapshots + cache files: the daemon can be killed at any time
and the shims reconnect. Each call is pinned to one snapshot at admission
(the telemetry middleware's ``store.pinned``); heavy calls also hold a GC
lease while queued/running and pass the id to their child.

Configuration: ``config.yaml`` ``daemon:`` (see ``daemon_config``).
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import fcntl
import hmac
import json
import os
import secrets
import signal
import socket
import sys
import threading
import time
from pathlib import Path

from . import mcp_shim

# -------------------------------------------------------- classification
# Admission class, timeout and cache policy come from the `@op` registry
# (alpha_engine.core.registry; declared next to each op body):
#   light -- in-process (thread pool): small reads, status, chart rendering
#            (charts stay in-process so the persistent kaleido renderer is
#            reused: 0.05 s per export instead of 0.6-2 s per fork, P0 F11;
#            forked calls' PNG exports go to the same renderer over a
#            private socket, render_service, P3c);
#   heavy -- forked per call (P0/P1 measured 300-850 MB peak, 0.1-3 s):
#            analytics, backtests, sweeps, ML, optimizers, attribution/risk,
#            reports, spark contract tools, the whole-universe
#            cross-section, ad-hoc SQL;
#   write -- state-changing: forked, serialised, never cached/retried.
# Unknown tools default to heavy (isolation).


def tool_class(name: str) -> str:
    from .core.registry import cost_class
    return cost_class(name)


def tool_timeout(name: str, conf: dict) -> float:
    """The op's own `timeout_s`, else its class timeout from config."""
    from .core.registry import get
    spec = get(name)
    if spec is None:
        return float(conf["timeouts_s"][tool_class(name)])
    return spec.timeout(conf["timeouts_s"])


_ENV_KEYS = ("memory_budget_gb", "heavy_peak_gb", "heavy_slots",
             "light_slots", "min_available_gb", "queue_timeout_s",
             "cache_max_mb", "cache_content_keys", "drain_s")


def daemon_config(cfg: dict | None = None) -> dict:
    """``daemon:`` settings with defaults (sizes from P0/P1 measurements)."""
    if cfg is None:
        from .config import load_config
        cfg = load_config() or {}
    d = dict(cfg.get("daemon") or {})
    for key in _ENV_KEYS:  # ALPHA_ENGINE_DAEMON_<KEY> overrides (ops/tuning)
        v = os.environ.get(f"ALPHA_ENGINE_DAEMON_{key.upper()}", "").strip()
        if v:
            d[key] = v
    cores = os.cpu_count() or 4
    budget = float(d.get("memory_budget_gb", 5.0))
    peak = float(d.get("heavy_peak_gb", 0.85))
    slots = d.get("heavy_slots")
    heavy = int(slots) if slots else int(budget // max(peak, 0.05))
    heavy = max(1, min(heavy, cores))
    t = dict(d.get("timeouts_s") or {})
    for cls in ("light", "heavy", "write"):   # ALPHA_ENGINE_DAEMON_TIMEOUT_<CLS>_S
        v = os.environ.get(f"ALPHA_ENGINE_DAEMON_TIMEOUT_{cls.upper()}_S", "").strip()
        if v:
            t[cls] = v
    return {
        "memory_budget_gb": budget,
        "heavy_peak_gb": peak,
        "heavy_slots": heavy,
        "light_slots": max(1, int(d.get("light_slots", 8))),
        "child_threads": max(1, cores // heavy),
        "timeouts_s": {"light": float(t.get("light", 120)),
                       "heavy": float(t.get("heavy", 300)),
                       "write": float(t.get("write", 3600))},
        "queue_timeout_s": float(d.get("queue_timeout_s", 600)),
        "min_available_gb": float(d.get("min_available_gb", 2.5)),
        "cache": bool(d.get("cache", True)),
        "cache_max_mb": float(d.get("cache_max_mb", 1024)),
        # P3c: key results by snapshot content identity, so a rebuild over
        # unchanged inputs keeps the cache warm (docs/P3_LOADTEST.md)
        "cache_content_keys": str(d.get("cache_content_keys", True)
                                  ).strip().lower() in ("1", "true", "yes",
                                                        "on"),
        "flip_check_s": float(d.get("flip_check_s", 5)),
        # P2 warm-up (P1 load test: PSI peaks at cold start and after a
        # flip came from 30 agents faulting a cold working set at once)
        "warmup_s": float(d.get("warmup_s", 30)),
        # warm-up ramp: concurrent workers during the window; default =
        # heavy_slots (off): P2 load test, 2 slots cut no PSI, 3.5x heavy p95
        "warm_slots": max(1, int(d.get("warm_slots", heavy))),
        "prewarm_rate_mb_s": float(d.get("prewarm_rate_mb_s", 200)),
        "psi_pause": float(d.get("psi_pause", 10.0)),
        "restart_max_delay_s": float(d.get("restart_max_delay_s", 20)),
        "drop_old_after_s": float(d.get("drop_old_after_s", 60)),
        # SIGTERM: in-flight requests get this long before workers are
        # killed; keep well under the unit's TimeoutStopSec (30 s)
        "drain_s": float(d.get("drain_s", 15)),
    }


def _mem_available_gb() -> float | None:
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 2**20
    except OSError:
        pass
    return None


def _psi_some_avg10() -> float | None:
    try:
        with open("/proc/pressure/memory") as f:
            for line in f:
                if line.startswith("some"):
                    return float(line.split("avg10=")[1].split()[0])
    except (OSError, IndexError, ValueError):
        pass
    return None


class Warmer:
    """Background, paced page-cache warm-up of a snapshot (one at a time).

    Cold start and every `current` flip: read the snapshot's hot files
    (``store.prewarm``: panels, catalog, hot parquet) at
    ``prewarm_rate_mb_s``, pausing while memory PSI ``some avg10`` exceeds
    ``psi_pause``, then map the panels in this process. Incremental by
    construction: one sequential reader instead of every agent's first
    calls faulting the same inodes concurrently."""

    def __init__(self, conf: dict):
        self.conf = conf
        self.thread: threading.Thread | None = None
        self.snapshot: str | None = None
        self.last: dict | None = None

    def busy(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def start(self, snap) -> None:
        if snap is None or self.busy():
            return
        self.snapshot = snap.id

        def run():
            from . import store
            limit = self.conf["psi_pause"]

            def pause() -> bool:
                v = _psi_some_avg10()
                return v is not None and v > limit
            try:
                res = store.prewarm(snap, rate_mb_s=self.conf[
                    "prewarm_rate_mb_s"], pause=pause)
                ps = store.panel_set(snap)
                if ps is not None:
                    for f in store.PANEL_FIELDS:
                        ps.ff_frame(f)
                self.last = {"snapshot": snap.id, **res}
            except Exception as e:  # noqa: BLE001 - warming is best-effort
                self.last = {"snapshot": snap.id, "error": str(e)}
        self.thread = threading.Thread(target=run, name="ae-prewarm",
                                       daemon=True)
        self.thread.start()


def _trim_heap() -> None:
    """Hand freed heap back to the OS (glibc arenas, Arrow's pool) so
    light-call peaks do not stick to the long-lived daemon."""
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:  # noqa: BLE001
        pass
    if "pyarrow" in sys.modules:
        try:
            sys.modules["pyarrow"].default_memory_pool().release_unused()
        except Exception:  # noqa: BLE001
            pass


def _tool_error(payload: dict):
    from fastmcp.exceptions import ToolError
    return ToolError(json.dumps(payload, default=str))


# ------------------------------------------------------------ heavy pool
class HeavyPool:
    """Fresh fork per call from a preloaded forkserver."""

    def __init__(self, extra_preload: list[str] | None = None):
        import multiprocessing as mp
        self.ctx = mp.get_context("forkserver")
        self.preload = ["alpha_engine.daemon_preload",
                        "alpha_engine.daemon_worker", *(extra_preload or [])]
        self.ctx.set_forkserver_preload(self.preload)
        self._fs_lock = threading.RLock()
        self.preloaded_snapshot: str | None = None
        self.restarts = 0
        self.children: set[int] = set()
        self.ready = threading.Event()
        self.start_error: str | None = None
        self.closing = False

    def start_background(self) -> None:
        """Preload in a thread: the daemon answers light calls (and health)
        while the forkserver imports the analytics stack; heavy calls wait
        for `ready`."""
        def run():
            try:
                self.start()
            except Exception as e:  # noqa: BLE001
                self.start_error = f"{type(e).__name__}: {e}"
            finally:
                self.ready.set()
        threading.Thread(target=run, name="ae-forkserver-start",
                         daemon=True).start()

    def start(self) -> None:
        from . import store
        from .daemon_worker import noop
        with self._fs_lock:
            snap = store.current_snapshot()
            from multiprocessing import forkserver
            forkserver.ensure_running()
            p = self.ctx.Process(target=noop, daemon=False)  # waits for preload
            p.start()
            p.join(600)
            self.preloaded_snapshot = snap.id if snap is not None else None

    def restart(self) -> bool:
        """Re-preload after `current` flipped (running children survive)."""
        from multiprocessing import forkserver
        fs = getattr(forkserver, "_forkserver", None)
        if fs is None or not hasattr(fs, "_stop"):
            return False
        with self._fs_lock:
            fs._stop()
            self.start()
            self.restarts += 1
        return True

    def run_blocking(self, name: str, args: dict, snapshot_id: str | None,
                     timeout: float) -> tuple[str, object, dict]:
        from .daemon_worker import child_main
        if not self.ready.wait(600):
            return ("died", "forkserver not ready after 600 s", {})
        if self.closing:
            return ("died", "daemon shutting down", {})
        r, w = self.ctx.Pipe(duplex=False)
        p = None
        for attempt in (0, 1):
            try:
                with self._fs_lock:
                    p = self.ctx.Process(
                        target=child_main,
                        args=(w, name, args, snapshot_id, os.getpid()),
                        daemon=False)
                    p.start()   # (re)starts a dead forkserver itself
                break
            except Exception as e:  # noqa: BLE001
                if attempt:
                    w.close()
                    r.close()
                    return ("died", f"forkserver unavailable: {e}", {})
        w.close()
        self.children.add(p.pid)
        try:
            if not r.poll(timeout):
                self._kill(p)
                return ("timeout", None, {"child_pid": p.pid})
            try:
                return r.recv()
            except (EOFError, OSError):
                p.join(5)
                code = p.exitcode
                return ("died", code, {"child_pid": p.pid})
        finally:
            r.close()
            p.join(10)
            if p.is_alive():
                self._kill(p)
            self.children.discard(p.pid)
            with contextlib.suppress(Exception):
                p.close()

    @staticmethod
    def _kill(p) -> None:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(p.pid, signal.SIGKILL)
        with contextlib.suppress(Exception):
            p.kill()
        p.join(10)

    def kill_all(self) -> None:
        for pid in list(self.children):
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(pid, signal.SIGKILL)

    def shutdown(self) -> None:
        """No new heavy calls, kill running ones, stop the forkserver."""
        self.closing = True
        self.ready.set()             # release callers still waiting on it
        self.kill_all()
        from multiprocessing import forkserver
        fs = getattr(forkserver, "_forkserver", None)
        if fs is not None and hasattr(fs, "_stop"):
            with contextlib.suppress(Exception):
                fs._stop()


# -------------------------------------------------------------- admission
def _make_admission(pool: HeavyPool, cache, conf: dict):
    from fastmcp.server.middleware import Middleware

    from . import store, telemetry

    class Admission(Middleware):
        """Classify, cache/single-flight, admit and execute tools/call."""

        def __init__(self):
            self.light_sem = asyncio.Semaphore(conf["light_slots"])
            self.heavy_sem = asyncio.Semaphore(conf["heavy_slots"])
            self.write_sem = asyncio.Semaphore(1)
            #: FIFO warm-up limit (asyncio.Semaphore wakes in order)
            self.warm_sem = asyncio.Semaphore(conf["warm_slots"])
            self.waiting = {"light": 0, "heavy": 0, "write": 0}
            self.running = {"light": 0, "heavy": 0, "write": 0}
            self.inflight: dict[str, asyncio.Future] = {}
            self.last_activity = time.monotonic()
            self.calls = 0
            self.shared = 0
            self.errors = {"timeout": 0, "died": 0, "busy": 0}
            self.mem_waits = 0
            self.warm_waits = 0
            #: until then (monotonic) at most `warm_slots` heavy/write
            #: workers run: cold start and the first seconds after a flip
            self.warm_until = time.monotonic() + conf["warmup_s"]

        def busy(self) -> bool:
            return any(self.running.values()) or any(self.waiting.values())

        async def on_call_tool(self, context, call_next):
            name = str(context.message.name)
            args = dict(context.message.arguments or {})
            cls = tool_class(name)
            info = telemetry.call_info()
            info.update({"via": "daemon", "class": cls, "cache": None})
            self.calls += 1
            self.last_activity = time.monotonic()
            snap_id = store.active_snapshot_id()
            if cache is None or not cache.enabled or not snap_id \
                    or not cache.cacheable(name) or cls == "write":
                return await self._execute(cls, name, args, snap_id, context,
                                           call_next, info)
            key = cache.key(name, args, snap_id)
            hit = await asyncio.to_thread(cache.get, key, name)
            if hit is not None:
                info["cache"] = "hit"
                return hit
            task = self.inflight.get(key)
            if task is not None:
                info["cache"] = "shared"
                self.shared += 1
            else:
                # The computation is its own task: a leader whose client
                # goes away (shim killed) does not cancel it for followers.
                info["cache"] = "miss"
                task = asyncio.ensure_future(self._compute_and_store(
                    key, cls, name, args, snap_id, context, call_next, info))
                self.inflight[key] = task
                task.add_done_callback(lambda t, k=key: self._done(k, t))
            res = await asyncio.shield(task)
            return res.model_copy(deep=True)   # telemetry edits meta per call

        def _done(self, key, task) -> None:
            self.inflight.pop(key, None)
            self.last_activity = time.monotonic()
            if not task.cancelled():
                task.exception()  # retrieved: no "never retrieved" warning

        async def _compute_and_store(self, key, cls, name, args, snap_id,
                                     context, call_next, info):
            res = await self._execute(cls, name, args, snap_id, context,
                                      call_next, info)
            await asyncio.to_thread(cache.put, key, name, res)
            return res

        async def _execute(self, cls, name, args, snap_id, context, call_next,
                           info):
            t_q = time.perf_counter()
            if cls == "light":
                return await self._light(context, call_next, info, t_q)
            # shielded: a cancelled request (client gone) still lets its
            # worker finish and release the slot / lease in order
            return await asyncio.shield(asyncio.ensure_future(
                self._forked(cls, name, args, snap_id, info, t_q)))

        async def _forked(self, cls, name, args, snap_id, info, t_q):
            sem = self.heavy_sem if cls == "heavy" else self.write_sem
            info["queue_pos"] = self.waiting[cls]
            self.waiting[cls] += 1
            lease_path = None
            if snap_id:
                with contextlib.suppress(Exception):
                    lease_path = store.lease(
                        snap_id, ttl_s=conf["queue_timeout_s"]
                        + tool_timeout(name, conf) + 120,
                        note=f"daemon:{name}")
            warm = False
            try:
                if time.monotonic() < self.warm_until:
                    # warm-up window: at most warm_slots workers, FIFO;
                    # taken before the heavy slot so none sits idle
                    t_w = time.monotonic()
                    try:
                        await asyncio.wait_for(self.warm_sem.acquire(),
                                               conf["queue_timeout_s"])
                        warm = True
                    except TimeoutError:
                        pass
                    if time.monotonic() - t_w > 0.05:
                        self.warm_waits += 1
                        info["warm_wait_ms"] = round(
                            (time.monotonic() - t_w) * 1000.0, 1)
                try:
                    await asyncio.wait_for(sem.acquire(),
                                           conf["queue_timeout_s"])
                except TimeoutError:
                    self.errors["busy"] += 1
                    raise _tool_error({
                        "error": "alpha_engine daemon busy: heavy queue wait "
                                 f"exceeded {conf['queue_timeout_s']:g} s",
                        "kind": "busy", "tool": name, "class": cls}) from None
                finally:
                    self.waiting[cls] -= 1
                await self._mem_gate(cls, info)
                info["queue_ms"] = round((time.perf_counter() - t_q) * 1000.0, 1)
                self.running[cls] += 1
                try:
                    timeout = tool_timeout(name, conf)
                    status, payload, stats = await asyncio.to_thread(
                        pool.run_blocking, name, args, snap_id, timeout)
                finally:
                    self.running[cls] -= 1
                    sem.release()
            finally:
                if warm:
                    self.warm_sem.release()
                if lease_path is not None:
                    store.release(lease_path)
            info.update({k: v for k, v in (stats or {}).items()})
            if status == "ok":
                return payload
            if status == "err":
                raise payload  # the tool's own FastMCP error, unchanged
            self.errors[status] += 1
            if status == "timeout":
                tmo = tool_timeout(name, conf)
                raise _tool_error({
                    "error": f"{name} exceeded the {cls} timeout of "
                             f"{tmo:g} s; the worker was killed",
                    "kind": "timeout", "tool": name,
                    "class": cls, "timeout_s": tmo})
            raise _tool_error({
                "error": f"{name} worker exited without a result "
                         f"(exit code {payload})", "kind": "worker_died",
                "tool": name, "class": cls, "exit_code": payload})

        async def _mem_gate(self, cls, info):
            """Memory-pressure gate on top of the slot count: start another
            concurrent worker only while MemAvailable stays above
            min_available_gb + heavy_peak_gb (the box is shared; with
            swappiness>100 + zram, going lower swaps other users out).
            Never blocks the only worker, so progress is guaranteed."""
            need = conf["min_available_gb"] + conf["heavy_peak_gb"]
            t0 = time.monotonic()
            waited = False
            while self.running["heavy"] + self.running["write"] > 0:
                avail = _mem_available_gb()
                if avail is None or avail >= need or \
                        time.monotonic() - t0 > conf["queue_timeout_s"]:
                    break
                waited = True
                await asyncio.sleep(0.1)
            if waited:
                self.mem_waits += 1
                info["mem_wait_ms"] = round((time.monotonic() - t0) * 1000.0, 1)

        async def _light(self, context, call_next, info, t_q):
            async def run():
                async with self.light_sem:
                    info["queue_ms"] = round(
                        (time.perf_counter() - t_q) * 1000.0, 1)
                    self.running["light"] += 1
                    try:
                        return await call_next(context)
                    finally:
                        self.running["light"] -= 1
            self.waiting["light"] += 1
            task = asyncio.ensure_future(run())
            task.add_done_callback(
                lambda _t: self.waiting.__setitem__(
                    "light", self.waiting["light"] - 1))
            timeout = tool_timeout(str(context.message.name), conf)
            try:
                return await asyncio.wait_for(asyncio.shield(task), timeout)
            except TimeoutError:
                self.errors["timeout"] += 1
                raise _tool_error({
                    "error": f"{context.message.name} exceeded the light "
                             f"timeout of {timeout:g} s (still finishing in "
                             "the background; result discarded)",
                    "kind": "timeout", "tool": context.message.name,
                    "class": "light", "timeout_s": timeout}) from None

        def snapshot(self) -> dict:
            return {"calls": self.calls, "shared": self.shared,
                    "mem_waits": self.mem_waits,
                    "warm_waits": self.warm_waits,
                    "warming": time.monotonic() < self.warm_until,
                    "waiting": dict(self.waiting),
                    "running": dict(self.running),
                    "errors": dict(self.errors)}

    return Admission()


# ------------------------------------------------------------------ serve
class _TokenGuard:
    """Loopback TCP only: every HTTP request needs `Bearer <token>`."""

    def __init__(self, app, token: str):
        self.app, self.token = app, token
        for attr in ("state", "router"):
            if hasattr(app, attr):
                setattr(self, attr, getattr(app, attr))

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            auth = dict(scope.get("headers") or []).get(b"authorization", b"")
            if not hmac.compare_digest(auth.decode("latin-1"),
                                       f"Bearer {self.token}"):
                await send({"type": "http.response.start", "status": 401,
                            "headers": [(b"content-type", b"application/json")]})
                await send({"type": "http.response.body",
                            "body": b'{"error":"unauthorized"}'})
                return
        await self.app(scope, receive, send)


def _graceful_server_cls():
    import uvicorn

    class GracefulServer(uvicorn.Server):
        """uvicorn re-raises a captured SIGTERM/SIGINT once ``serve()``
        returns (>= 0.29), which kills the process with 143 before the
        daemon's own cleanup runs (stale socket, live workers). Here the
        first signal starts the graceful shutdown (stop accepting, drain
        in-flight requests for ``timeout_graceful_shutdown``), a second
        one skips the drain, and nothing is re-raised: ``serve`` cleans up
        and the process exits 0."""

        received_signal: int | None = None

        @contextlib.contextmanager
        def capture_signals(self):
            if threading.current_thread() is not threading.main_thread():
                yield
                return

            def handle(sig, frame):
                if self.should_exit:
                    self.force_exit = True
                self.received_signal = self.received_signal or sig
                self.should_exit = True
            old = {s: signal.signal(s, handle)
                   for s in (signal.SIGTERM, signal.SIGINT)}
            try:
                yield
            finally:
                for s, h in old.items():
                    signal.signal(s, h)
    return GracefulServer


def _peek_current() -> str | None:
    """Id `current` points at, without creating the data dir (config.
    data_dir() mkdirs; a watcher must never resurrect a removed root)."""
    from .config import DATA_DIR_ENV, ROOT, load_config
    override = os.environ.get(DATA_DIR_ENV, "").strip()
    try:
        root = (ROOT / Path(override).expanduser()) if override else \
            ROOT / (load_config() or {})["data_dir"]
        return Path(os.readlink(root / "current")).name
    except (OSError, KeyError, TypeError):
        return None


def _singleton_lock(ep: mcp_shim.Endpoint, wait: bool) -> int | None:
    path = ep.lock_base + ".lock"
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    deadline = time.monotonic() + 2.0   # shims probe the lock briefly
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
            break
        except BlockingIOError:
            if time.monotonic() >= deadline:
                os.close(fd)
                return None
            time.sleep(0.05)
    os.ftruncate(fd, 0)
    os.write(fd, str(os.getpid()).encode())
    return fd


def _bind(ep: mcp_shim.Endpoint) -> socket.socket:
    if ep.kind == "uds":
        path = str(ep.path)
        Path(path).parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with contextlib.suppress(FileNotFoundError):
            os.unlink(path)          # stale: we hold the singleton lock
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        old = os.umask(0o177)
        try:
            s.bind(path)
        finally:
            os.umask(old)
        os.chmod(path, 0o600)
    else:
        if ep.host not in ("127.0.0.1", "::1", "localhost"):
            raise SystemExit(f"refusing non-loopback host {ep.host!r}")
        fam = socket.AF_INET6 if ":" in str(ep.host) else socket.AF_INET
        s = socket.socket(fam, socket.SOCK_STREAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((str(ep.host), int(ep.port or 0)))
    s.listen(512)
    s.setblocking(False)
    return s


def _ensure_token(ep: mcp_shim.Endpoint) -> str:
    p = Path(str(ep.token_file))
    p.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not p.exists():
        fd = os.open(str(p), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as fh:
            fh.write(secrets.token_urlsafe(32))
    tok = mcp_shim.read_token(ep)
    if not tok:
        raise SystemExit(f"empty token file {p}")
    return tok


def serve(socket_path: str | None = None, host: str | None = None,
          port: int | None = None, idle_exit_s: float = 0.0,
          wait_lock: bool = False, log_level: str = "warning") -> int:
    cfg = mcp_shim._cfg()
    ep = mcp_shim.endpoint(cfg, socket_path=socket_path, host=host, port=port)
    lock_fd = _singleton_lock(ep, wait=wait_lock)
    if lock_fd is None:
        print(f"alpha-engined: another daemon holds {ep.lock_base}.lock; "
              "exiting", flush=True)
        return 0
    conf = daemon_config(cfg)
    # thread caps for this process and (via env) every forked heavy call
    from . import perf
    os.environ[perf.ENV_THREADS] = str(conf["child_threads"])
    os.environ[perf.ENV_DUCKDB_THREADS] = str(conf["child_threads"])
    perf.apply_thread_env(force=True, threads=conf["child_threads"])

    import logging
    import warnings

    import uvicorn
    from starlette.requests import Request
    from starlette.responses import JSONResponse

    from . import __version__, store
    from .config import data_dir
    from .core import registry
    from .core.ontology import PROFILES
    from .mcp_server import mcp
    from .result_cache import ResultCache

    # tool exceptions are already returned to the caller and recorded in
    # ops.jsonl; keep the daemon log for the daemon itself unless debugging
    level = getattr(logging, log_level.upper(), logging.WARNING)
    for name in ("fastmcp", "mcp", "FastMCP"):
        logging.getLogger(name).setLevel(
            logging.CRITICAL if level > logging.INFO else level)

    warnings.simplefilter("ignore")    # results/errors go to the caller
    t_start = time.time()
    extra = [m for m in os.environ.get("ALPHA_ENGINE_DAEMON_PRELOAD",
                                       "").split(",") if m.strip()]
    # one kaleido browser for the daemon and every forked worker: the
    # socket goes into the environment BEFORE the forkserver starts, so
    # forked calls send their PNG exports here (render_service)
    from . import render_service
    renderer = None
    if render_service.enabled():
        try:
            renderer = render_service.RenderServer(
                f"{ep.lock_base}.render.sock").start()
            os.environ[render_service.SOCKET_ENV] = renderer.path
        except OSError as e:
            print(f"alpha-engined: shared renderer unavailable ({e}); "
                  "workers render in-process", flush=True)
    else:
        os.environ.pop(render_service.SOCKET_ENV, None)
    pool = HeavyPool(extra_preload=extra)
    pool.start_background()
    # page-cache warm-up of the current snapshot + panel mappings for
    # light reads: in the background, paced (serving starts at once)
    warmer = Warmer(conf)
    with contextlib.suppress(Exception):
        warmer.start(store.current_snapshot())
    cache = ResultCache(data_dir() / "cache" / "results",
                        max_mb=conf["cache_max_mb"], enabled=conf["cache"],
                        content_keys=conf["cache_content_keys"])
    adm = _make_admission(pool, cache, conf)
    mcp.add_middleware(adm)

    @mcp.custom_route(mcp_shim.HEALTH_PATH, methods=["GET"])
    async def _health(request: Request):
        return JSONResponse({
            "status": "ok", "pid": os.getpid(), "version": __version__,
            "endpoint": ep.label(), "started_at": t_start,
            "uptime_s": round(time.time() - t_start, 1),
            "snapshot": _peek_current(),
            "forkserver_ready": pool.ready.is_set(),
            "forkserver_error": pool.start_error,
            "forkserver_snapshot": pool.preloaded_snapshot,
            "forkserver_restarts": pool.restarts,
            "data_dir": str(data_dir()),
            "write_tools": sorted(registry.write_ops()),
            "profiles": {p: registry.names(p) for p in PROFILES},
            "slots": {"light": conf["light_slots"],
                      "heavy": conf["heavy_slots"], "write": 1},
            "child_threads": conf["child_threads"],
            "admission": adm.snapshot(), "cache": cache.stats(),
            "renderer": ({"socket": renderer.path,
                          "requests": renderer.requests}
                         if renderer is not None else None),
            "prewarm": {"busy": warmer.busy(), "last": warmer.last},
            "idle_exit_s": idle_exit_s,
        })

    app = mcp.http_app(path=mcp_shim.MCP_PATH, stateless_http=True,
                       json_response=True)
    if ep.kind == "tcp":
        app = _TokenGuard(app, _ensure_token(ep))
    sock = _bind(ep)
    # the socket FILE's inode (fstat on the fd is the sockfs inode): at exit
    # only our own file is removed, never a successor daemon's
    bound_ino = os.stat(str(ep.path)).st_ino if ep.kind == "uds" else None
    server = _graceful_server_cls()(uvicorn.Config(
        app, log_level=log_level, access_log=False, lifespan="on",
        timeout_keep_alive=5,
        timeout_graceful_shutdown=conf["drain_s"]))

    flip: dict = {"pending": None, "since": 0.0, "old": None,
                  "drop_at": None}

    async def on_flip() -> None:
        """Staged hand-over to a new `current`: (1) warm its page cache
        (paced, PSI-aware) and open a warm-up window in admission;
        (2) restart the forkserver once warm and at most one heavy worker
        runs (bounded by restart_max_delay_s) instead of immediately;
        (3) after drop_old_after_s, release the superseded snapshot's
        page cache once no lease pins it."""
        now = time.monotonic()
        cur_id = _peek_current()
        if cur_id and pool.ready.is_set() and \
                cur_id != pool.preloaded_snapshot and \
                flip["pending"] != cur_id:
            cur = store.current_snapshot()
            if cur is not None and cur.id == cur_id:
                flip.update(pending=cur_id, since=now,
                            old=pool.preloaded_snapshot)
                warmer.start(cur)
                adm.warm_until = now + conf["warmup_s"]
        if flip["pending"]:
            if not warmer.busy() and warmer.snapshot != flip["pending"]:
                # an earlier warm-up (cold start) was still running
                warmer.start(store.current_snapshot())
            settled = not warmer.busy() and adm.running["heavy"] <= 1
            if settled or now - flip["since"] > conf["restart_max_delay_s"]:
                await asyncio.to_thread(pool.restart)
                with contextlib.suppress(Exception):
                    store.panel_set(store.current_snapshot())
                flip.update(pending=None,
                            drop_at=now + conf["drop_old_after_s"])
        if flip["drop_at"] and now >= flip["drop_at"] and flip["old"]:
            try:
                old = store.get_snapshot(flip["old"])
                if store.leases(old):
                    flip["drop_at"] = now + conf["drop_old_after_s"]
                else:
                    await asyncio.to_thread(store.drop_page_cache, old)
                    flip.update(old=None, drop_at=None)
            except Exception:  # noqa: BLE001 - GC'd or unreadable: done
                flip.update(old=None, drop_at=None)

    async def watch():
        while not server.should_exit:
            await asyncio.sleep(conf["flip_check_s"])
            try:
                await on_flip()
            except Exception as e:  # noqa: BLE001
                print(f"alpha-engined: forkserver refresh failed: {e}",
                      flush=True)
            if not adm.running["light"]:
                await asyncio.to_thread(_trim_heap)
            if idle_exit_s and not adm.busy() and \
                    time.monotonic() - adm.last_activity > idle_exit_s:
                print(f"alpha-engined: idle for {idle_exit_s:g} s; exiting",
                      flush=True)
                server.should_exit = True

    async def main():
        task = asyncio.create_task(watch())
        try:
            await server.serve(sockets=[sock])
        finally:
            task.cancel()

    print(f"alpha-engined {__version__} pid {os.getpid()} on {ep.label()} "
          f"(heavy slots {conf['heavy_slots']}, light {conf['light_slots']}, "
          f"threads/child {conf['child_threads']}, data {data_dir()})",
          flush=True)
    try:
        asyncio.run(main())
    finally:
        # graceful stop (SIGTERM/SIGINT, idle exit): uvicorn has closed the
        # listener and drained in-flight requests for <= drain_s; now kill
        # what is still running, then remove everything this daemon owns
        pool.shutdown()
        if renderer is not None:
            renderer.stop()
        if ep.kind == "uds":
            with contextlib.suppress(OSError):
                if os.stat(str(ep.path)).st_ino == bound_ino:
                    os.unlink(str(ep.path))
        with contextlib.suppress(OSError):
            sock.close()
        # the lock FILE stays: flock locks are released by the kernel with
        # the fd, and unlinking a lock file another instance already has
        # open lets two daemons lock two different inodes; its pid goes
        with contextlib.suppress(OSError):
            os.ftruncate(lock_fd, 0)
        os.close(lock_fd)
    sig = server.received_signal
    print(f"alpha-engined: stopped ({signal.Signals(sig).name if sig else 'idle exit'}); "
          f"sockets removed, workers stopped", flush=True)
    return 0


# -------------------------------------------------------------------- cli
def status(ep: mcp_shim.Endpoint) -> int:
    h = mcp_shim.health(ep)
    if h is None:
        print(json.dumps({"status": "down", "endpoint": ep.label(),
                          "starting": mcp_shim.daemon_lock_held(ep)}, indent=2))
        return 3
    print(json.dumps(h, indent=2, default=str))
    return 0


def stop(ep: mcp_shim.Endpoint, timeout: float = 30.0) -> int:
    h = mcp_shim.health(ep)
    if h is None:
        print(f"no daemon at {ep.label()}")
        return 0
    os.kill(int(h["pid"]), signal.SIGTERM)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if mcp_shim.health(ep, timeout=1.0) is None:
            print(f"stopped daemon pid {h['pid']}")
            return 0
        time.sleep(0.2)
    print(f"daemon pid {h['pid']} still answering after {timeout:g} s")
    return 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="alpha-engine daemon",
                                 description="shared MCP daemon (alpha-engined)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("serve", "status", "stop", "endpoint"):
        p = sub.add_parser(name)
        p.add_argument("--socket", default=None, help="Unix socket path")
        p.add_argument("--host", default=None, help="loopback TCP host")
        p.add_argument("--port", type=int, default=None)
        if name == "serve":
            p.add_argument("--idle-exit", type=float, default=0.0,
                           help="exit after S idle seconds (0 = never)")
            p.add_argument("--wait-lock", action="store_true",
                           help="wait for another instance to exit instead "
                                "of exiting (systemd)")
            p.add_argument("--log-level", default="warning")
    args = ap.parse_args(argv)
    if args.cmd == "serve":
        return serve(args.socket, args.host, args.port,
                     idle_exit_s=args.idle_exit, wait_lock=args.wait_lock,
                     log_level=args.log_level)
    ep = mcp_shim.endpoint(socket_path=args.socket, host=args.host,
                           port=args.port)
    if args.cmd == "status":
        return status(ep)
    if args.cmd == "stop":
        return stop(ep)
    print(ep.label())
    return 0


if __name__ == "__main__":
    sys.exit(main())
