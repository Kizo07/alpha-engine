"""Forkserver side of alpha-engined: preload + one heavy call per fork.

``alpha_engine.daemon`` starts a ``multiprocessing`` *forkserver* that
imports ``alpha_engine.daemon_preload`` (which calls ``preload()`` here):
the engine (``mcp_server`` and the analytics stacks the
heavy tools import lazily) and the current snapshot's panel mappings are
loaded ONCE, then every heavy tool call runs in a fresh ``fork()`` of that
process. A child shares all of it copy-on-write, computes one call and
exits, so whatever it allocated goes back to the OS, and a runaway call
can be killed (its own session / process group) without touching anyone
else.

``preload()`` must never raise (the forkserver swallows only
``ImportError`` from preloads): every optional preload is best-effort.
Importing this module itself is light (the daemon imports it to name
``child_main`` as the process target).
No threads are started here before forking (no DuckDB connection, no numba
compile, no kaleido server).
"""
from __future__ import annotations

import asyncio
import contextlib
import os
import resource
import sys
import threading
import time

PRELOADED_SNAPSHOT: str | None = None


def preload() -> None:
    """Load the engine and map the current snapshot's panels (forkserver)."""
    global PRELOADED_SNAPSHOT
    import warnings
    # library warnings (NaN returns, log(0), ...) would otherwise
    # go to the shared daemon log once per forked call
    warnings.simplefilter("ignore")
    from .perf import apply_thread_env
    apply_thread_env()
    from . import mcp_server  # noqa: F401 - tools + numpy/pandas/duckdb
    for mod in ("alpha_engine.factor_lab", "alpha_engine.universe",
                "alpha_engine.factors.prep", "alpha_engine.backtest.kernels",
                "alpha_engine.backtest.engine",
                "alpha_engine.attribution", "alpha_engine.risk_model",
                "alpha_engine.spark_bridge", "alpha_engine.sql_sandbox",
                "alpha_engine.optimize", "scipy.stats", "scipy.optimize",
                "sklearn.linear_model", "sklearn.ensemble", "cvxpy",
                "plotly.graph_objects",
                "alpha_engine.viz"):
        try:
            __import__(mod)
        except Exception:  # noqa: BLE001 - optional
            pass
    try:
        from . import store
        snap = store.current_snapshot()
        ps = store.panel_set(snap)
        if ps is not None:
            for f in store.PANEL_FIELDS:
                ps.ff_frame(f)
                ps.valid(f)
            PRELOADED_SNAPSHOT = snap.id
    except Exception:  # noqa: BLE001
        pass
    # Move everything preloaded to the permanent GC generation: a child's
    # collections then never walk (and copy-on-write) the shared heap.
    import gc
    gc.collect()
    gc.freeze()


def _watch_daemon(daemon_pid: int) -> None:
    """Exit when the daemon is gone (the forkserver may outlive it briefly,
    or be restarted on a snapshot flip, so PDEATHSIG alone is not enough)."""
    def loop():
        while True:
            time.sleep(0.5)
            try:
                os.kill(daemon_pid, 0)
            except ProcessLookupError:
                os._exit(70)
            except PermissionError:
                pass
    threading.Thread(target=loop, name="ae-daemon-watch", daemon=True).start()


def _private_mb() -> float | None:
    try:
        with open("/proc/self/smaps_rollup") as f:
            kb = sum(int(line.split()[1]) for line in f
                     if line.startswith(("Private_Clean:", "Private_Dirty:")))
        return round(kb / 1024.0, 1)
    except Exception:  # noqa: BLE001
        return None


def child_main(conn, name: str, args: dict, snapshot_id: str | None,
               daemon_pid: int) -> None:
    """Run one tool call; send ("ok", ToolResult, stats) or ("err", exc,
    stats) back on `conn`."""
    with contextlib.suppress(OSError):
        os.setsid()          # own process group: the daemon kills it as one
    _watch_daemon(daemon_pid)
    t0 = time.perf_counter()
    try:
        from . import mcp_server, store
        pin = store.pinned(snapshot_id) if snapshot_id else contextlib.nullcontext()
        with pin:
            res = asyncio.run(mcp_server.mcp.call_tool(name, args,
                                                       run_middleware=False))
        out = ("ok", res)
    except BaseException as e:  # noqa: BLE001 - relayed to the daemon
        # the cause (the op's typed error) does not survive pickling:
        # carry its ErrorKind on the exception itself
        with contextlib.suppress(Exception):
            from .core.ontology import classify_exception
            e.ae_error_kind = classify_exception(e).value
        out = ("err", e)
    stats = {"child_pid": os.getpid(),
             "run_ms": round((time.perf_counter() - t0) * 1000.0, 1),
             "child_maxrss_mb": round(resource.getrusage(
                 resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1),
             "child_private_mb": _private_mb()}
    try:
        conn.send((out[0], out[1], stats))
    except Exception:  # noqa: BLE001 - unpicklable result/exception
        from fastmcp.exceptions import ToolError
        conn.send(("err", ToolError(f"Error calling tool {name!r}: "
                                    f"{out[1]}"), stats))
    finally:
        with contextlib.suppress(Exception):
            conn.close()
        sys.stdout.flush()
        sys.stderr.flush()


def noop() -> None:
    """Warm-up target: returns once the forkserver finished preloading."""
