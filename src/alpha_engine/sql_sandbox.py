"""Read-only SQL over one pinned snapshot's catalog (the MCP ``sql`` tool).

Sandbox, enforced by DuckDB itself (not just by statement filtering):

* the snapshot's ``catalog.duckdb`` opened ``read_only``;
* ``allowed_directories`` = that snapshot's ``parquet/`` tree (the raw
  views read it), then ``enable_external_access = false`` -- no other file,
  no network, no ``COPY``/``EXPORT``/``ATTACH`` targets, no ``read_text``
  / ``read_csv`` / ``glob`` outside the snapshot, no extension
  ``INSTALL``/``LOAD``;
* ``lock_configuration = true`` afterwards, so a query cannot ``SET`` its
  way out (memory, threads, access);
* extension autoload/autoinstall off, small ``threads`` / ``memory_limit``,
  spill files in ``<data>/cache/sql_tmp`` (never inside the snapshot).

On top of that a statement allowlist: exactly one statement, starting with
SELECT / WITH / DESCRIBE / SHOW / EXPLAIN / SUMMARIZE / FROM and parsed by
DuckDB as a SELECT or EXPLAIN. A timer ``interrupt()``s queries that run
past the timeout; at most ``max_rows`` rows (default 1000, cap 5000) are
returned as JSON with column names and DuckDB types.
"""
from __future__ import annotations

import base64
import datetime as _dt
import decimal
import json
import math
import os
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any

DEFAULT_ROWS = 1000
MAX_ROWS = 5000
DEFAULT_TIMEOUT_S = 30.0
MAX_TIMEOUT_S = 120.0
MEMORY_LIMIT = "1GB"
THREADS = 2

_FIRST_WORDS = ("select", "with", "describe", "show", "explain", "summarize",
                "from")


class SqlRejected(ValueError):
    pass


def _first_word(query: str) -> str:
    """First keyword after leading comments / parentheses (lower case)."""
    s = query
    while True:
        s = s.lstrip()
        if s.startswith("--"):
            nl = s.find("\n")
            s = "" if nl < 0 else s[nl + 1:]
        elif s.startswith("/*"):
            end = s.find("*/")
            s = "" if end < 0 else s[end + 2:]
        elif s.startswith("("):
            s = s[1:]
        else:
            break
    m = re.match(r"[A-Za-z]+", s)
    return m.group(0).lower() if m else ""


def check_statement(con, query: str) -> None:
    """Raise SqlRejected unless `query` is one read-only statement."""
    if not query or not query.strip():
        raise SqlRejected("empty query")
    word = _first_word(query)
    if word not in _FIRST_WORDS:
        raise SqlRejected(
            f"only SELECT/WITH/DESCRIBE/SHOW/EXPLAIN/SUMMARIZE queries are "
            f"allowed (got {word.upper() or '?'})")
    import duckdb
    try:
        stmts = con.extract_statements(query)
    except duckdb.Error as e:
        raise SqlRejected(f"parse error: {e}") from None
    if len(stmts) != 1:
        raise SqlRejected(f"exactly one statement allowed (got {len(stmts)})")
    kind = str(stmts[0].type).rsplit(".", 1)[-1].upper()
    if kind not in ("SELECT", "EXPLAIN"):
        raise SqlRejected(f"statement type {kind} is not allowed")


def _view_roots(con, snap_id: str) -> set[str]:
    """`.../snapshots/<snap_id>/parquet/` prefixes the catalog's views read
    (absolute paths fixed at build time; a reflink clone of a data root
    still points at the snapshot it was built as)."""
    pat = re.compile(r"'(/[^']*/snapshots/" + re.escape(snap_id) + r"/parquet/)")
    roots: set[str] = set()
    for (sql,) in con.execute(
            "SELECT sql FROM duckdb_views() WHERE NOT internal").fetchall():
        roots.update(pat.findall(sql or ""))
    return roots


def connect(snap, tmp_dir: Path | None = None):
    """Sandboxed read-only connection to `snap` (store.Snapshot)."""
    from .store import connect_catalog
    con = connect_catalog(snap.catalog, config={
        "threads": THREADS, "memory_limit": MEMORY_LIMIT,
        "autoinstall_known_extensions": False,
        "autoload_known_extensions": False,
    })
    try:
        # raw views read `parquet/...` relative to the snapshot dir
        # (file_search_path); DuckDB checks the path as written, and
        # rejects `..` escapes from it
        allowed = {"parquet/", str(snap.parquet) + "/",
                   os.path.realpath(snap.parquet) + "/"}
        allowed |= _view_roots(con, snap.id)
        if tmp_dir is not None:
            tmp_dir.mkdir(parents=True, exist_ok=True)
            con.execute("SET temp_directory = ?", [str(tmp_dir)])
        con.execute("SET allowed_directories = ?", [sorted(allowed)])
        con.execute("SET enable_external_access = false")
        con.execute("SET lock_configuration = true")
    except Exception:
        con.close()
        raise
    return con


def _jsonable(v: Any) -> Any:
    if v is None or isinstance(v, (bool, int, str)):
        return v
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    if isinstance(v, decimal.Decimal):
        f = float(v)
        return f if math.isfinite(f) else None
    if isinstance(v, (_dt.datetime, _dt.date, _dt.time)):
        return v.isoformat()
    if isinstance(v, _dt.timedelta):
        return v.total_seconds()
    if isinstance(v, (bytes, bytearray, memoryview)):
        return base64.b64encode(bytes(v)).decode("ascii")
    if isinstance(v, uuid.UUID):
        return str(v)
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    return str(v)


def run_query(snap, query: str, max_rows: int = DEFAULT_ROWS,
              timeout_s: float = DEFAULT_TIMEOUT_S,
              tmp_dir: Path | None = None) -> dict:
    """Execute one read-only query; returns the JSON payload (an
    ``error`` key + ``kind`` rejected|timeout|query_error on failure)."""
    import duckdb
    max_rows = max(1, min(int(max_rows), MAX_ROWS))
    timeout_s = max(0.1, min(float(timeout_s), MAX_TIMEOUT_S))
    base = {"snapshot_id": snap.id, "query": query}
    con = connect(snap, tmp_dir)
    timer = threading.Timer(timeout_s, con.interrupt)
    t0 = time.perf_counter()
    try:
        try:
            check_statement(con, query)
        except SqlRejected as e:
            return {**base, "error": str(e), "kind": "rejected"}
        timer.start()
        try:
            cur = con.execute(query)
            rows = cur.fetchmany(max_rows + 1)
            desc = cur.description or []
        except duckdb.InterruptException:
            return {**base, "error": f"query exceeded the {timeout_s:g} s timeout "
                    "and was interrupted", "kind": "timeout"}
        except duckdb.Error as e:
            if time.perf_counter() - t0 >= timeout_s:
                return {**base, "error": f"query exceeded the {timeout_s:g} s "
                        "timeout and was interrupted", "kind": "timeout"}
            return {**base, "error": f"{type(e).__name__}: {e}",
                    "kind": "query_error"}
    finally:
        timer.cancel()
        con.close()
    truncated = len(rows) > max_rows
    rows = rows[:max_rows]
    return {
        **base,
        "columns": [{"name": d[0], "type": str(d[1])} for d in desc],
        "rows": [[_jsonable(v) for v in r] for r in rows],
        "row_count": len(rows),
        "truncated": truncated,
        "max_rows": max_rows,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }


def sql_json(query: str, max_rows: int = DEFAULT_ROWS,
             timeout_s: float = DEFAULT_TIMEOUT_S) -> str:
    """MCP ``sql`` body: run against the pinned snapshot, JSON text out."""
    from .config import data_dir
    from .store import active_snapshot
    snap = active_snapshot()
    if snap is None:
        return json.dumps({"error": "no snapshot built yet (run `alpha-engine "
                           "build --skip-ingest`)", "kind": "unavailable"})
    tmp = data_dir() / "cache" / "sql_tmp" / str(os.getpid())
    try:
        out = run_query(snap, query, max_rows=max_rows, timeout_s=timeout_s,
                        tmp_dir=tmp)
    finally:
        try:
            tmp.rmdir()
        except OSError:
            pass
    return json.dumps(out, default=str, allow_nan=False)
