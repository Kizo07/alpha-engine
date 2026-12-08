"""Per-call operations telemetry: one JSON line per MCP tool call.

Appended to ``<data_dir>/logs/ops.jsonl`` (override the file with
``ALPHA_ENGINE_OPS_LOG``; set it to ``off`` to disable). Each line:

    {"ts", "tool", "params_hash", "duration_ms", "ok", "error_kind",
     "pid", "caller", "maxrss_mb", "maxrss_delta_mb", "rss_mb", "snapshot",
     "via", ...daemon fields}

* ``snapshot`` is the data snapshot the call was pinned to: the middleware
  pins ``current`` for the whole call (``store.pinned``), so every read in
  one tool call sees one immutable version even if a build flips
  ``current`` meanwhile (None in the legacy pre-snapshot layout). A caller
  may pin an older snapshot instead: request ``_meta``
  ``{"alpha_engine/snapshot_id": ID}``, the ``X-AE-Snapshot`` HTTP header
  (the stdio shim sends it from ``ALPHA_ENGINE_SNAPSHOT_ID``), or that env
  var in an in-process server. An unknown id fails the call.
* Every tool result carries ``_meta["alpha_engine"] = {"snapshot_id", ...}``
  (MCP result metadata; the text content is unchanged).
* ``via`` is ``inprocess`` or ``daemon``; daemon calls add the admission
  fields set by ``daemon.Admission`` through ``call_info()``: ``class``
  (light|heavy|write), ``queue_pos``, ``queue_ms``, ``run_ms``, ``cache``
  (hit|miss|shared|null), ``child_pid``, ``child_maxrss_mb``,
  ``child_private_mb``, and ``shim_pid`` (the agent's stdio shim).

* ``params_hash`` = sha256 of ``kb_hashing.canonical_json(arguments)``
  (falls back to sorted-key JSON for values canonical JSON rejects).
* ``maxrss_mb`` is the process peak RSS after the call; ``maxrss_delta_mb``
  how much this call raised it (0 when an earlier call already peaked
  higher -- attribution is approximate when calls overlap in one process).
* ``ok`` is false only when the call raised (tool error / argument
  validation); ``error_kind`` is then the exception class name. Tools that
  answer with an error *message* count as ok. ``op_error`` is the typed
  ``ErrorKind`` of any error answer (message or raised), also returned to
  the caller as ``_meta.alpha_engine.error_kind``.
* Raised tool errors are turned into the same ``isError`` result FastMCP
  sends (identical text) here, so they can carry that ``_meta`` too.

Writes are one ``os.write`` of a complete line on an ``O_APPEND``
descriptor, so concurrent processes never interleave partial lines, and
every failure inside telemetry is swallowed: logging can never break a
tool call.
"""
from __future__ import annotations

import contextvars
import hashlib
import json
import os
import resource
import time
from datetime import datetime, timezone
from typing import Any

ENV_OPS_LOG = "ALPHA_ENGINE_OPS_LOG"
ENV_SNAPSHOT = "ALPHA_ENGINE_SNAPSHOT_ID"
META_KEY = "alpha_engine"
META_SNAPSHOT = "alpha_engine/snapshot_id"
HEADER_SNAPSHOT = "x-ae-snapshot"
HEADER_CLIENT = "x-ae-client"
HEADER_SHIM_PID = "x-ae-shim-pid"

#: per-call scratch dict inner middleware (daemon admission) fills in
_CALL_INFO: contextvars.ContextVar[dict | None] = \
    contextvars.ContextVar("alpha_engine_call_info", default=None)


def call_info() -> dict:
    """The current call's telemetry extras (a throwaway dict outside a
    call)."""
    info = _CALL_INFO.get()
    return info if info is not None else {}


def _http_headers() -> dict:
    try:
        from fastmcp.server.dependencies import get_http_headers
        return {k.lower(): v for k, v in (get_http_headers()
                                          or {}).items()}
    except Exception:  # noqa: BLE001 - not an HTTP request
        return {}


def requested_snapshot(message, fastmcp_context=None) -> str | None:
    """Snapshot id the caller asked for (request meta > header > env)."""
    meta = getattr(message, "meta", None)
    try:  # the raw request `_meta` (the middleware message drops it)
        rc = fastmcp_context.request_context if fastmcp_context else None
        raw = getattr(rc, "meta", None)
        if isinstance(raw, dict) and (META_SNAPSHOT in raw or META_KEY in raw):
            meta = raw
    except Exception:  # noqa: BLE001
        pass
    d: dict = {}
    if isinstance(meta, dict):
        d = meta
    elif meta is not None:
        try:
            d = meta.model_dump(by_alias=True)
        except Exception:  # noqa: BLE001
            d = {}
    val = d.get(META_SNAPSHOT)
    if not val and isinstance(d.get(META_KEY), dict):
        val = d[META_KEY].get("snapshot_id")
    if val:
        return str(val)
    headers = _http_headers()
    if headers:
        hdr = headers.get(HEADER_SNAPSHOT, "").strip()
        return hdr or None
    env = os.environ.get(ENV_SNAPSHOT, "").strip()
    return env or None


def _maxrss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _rss_mb() -> float | None:
    try:
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**20
    except Exception:  # noqa: BLE001
        return None


def params_hash(arguments: Any) -> str:
    try:
        from .kb_hashing import canonical_json
        text = canonical_json(arguments or {})
    except Exception:  # noqa: BLE001 - non-canonical values still hash
        text = json.dumps(arguments or {}, sort_keys=True, default=str,
                          separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def ops_log_path():
    override = os.environ.get(ENV_OPS_LOG, "").strip()
    if override.lower() in ("off", "0", "false", "none"):
        return None
    if override:
        from pathlib import Path
        return Path(override).expanduser()
    from .config import data_dir
    return data_dir() / "logs" / "ops.jsonl"


def write_record(record: dict) -> None:
    """Append one JSON line; never raises."""
    try:
        path = ops_log_path()
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        line = (json.dumps(record, default=str, separators=(",", ":"))
                + "\n").encode("utf-8")
        fd = os.open(str(path), os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            os.write(fd, line)
        finally:
            os.close(fd)
    except Exception:  # noqa: BLE001 - telemetry must never break a call
        pass


def _caller(fastmcp_context) -> str | None:
    hdr = _http_headers().get(HEADER_CLIENT)
    if hdr:
        return hdr
    if fastmcp_context is None:
        return None
    try:
        cid = fastmcp_context.client_id
        if cid:
            return str(cid)
    except Exception:  # noqa: BLE001
        pass
    try:
        params = fastmcp_context.session.client_params
        info = getattr(params, "client_info", None) or \
            getattr(params, "clientInfo", None)
        name = getattr(info, "name", None)
        ver = getattr(info, "version", None)
        if name:
            return f"{name}/{ver}" if ver else str(name)
    except Exception:  # noqa: BLE001
        pass
    return None


def error_result_for(exc: BaseException):
    """The ``isError`` result FastMCP would send for a raised tool error,
    plus ``_meta.alpha_engine.error_kind`` (None: not a tool error --
    unknown tool, protocol errors -- left to FastMCP).

    Same text as FastMCP's own rendering (``str(exc)``, no structured
    content); the kind comes from the op's ``OpError`` (carried on the
    exception or its cause; forked workers stamp ``ae_error_kind`` before
    pickling) or is classified from the exception."""
    try:
        from fastmcp.exceptions import FastMCPError
        if not isinstance(exc, FastMCPError):
            return None
        from fastmcp.tools import ToolResult
        from mcp.types import TextContent

        from .core.ontology import classify_exception
        kind = getattr(exc, "ae_error_kind", None) or \
            classify_exception(exc).value
        payload = _daemon_error_kind(str(exc))
        if payload:
            kind = payload
        return ToolResult(content=[TextContent(type="text", text=str(exc))],
                          is_error=True, meta={META_KEY: {"error_kind": kind}})
    except Exception:  # noqa: BLE001 - fall back to FastMCP's rendering
        return None


def _is_protocol_request(fastmcp_context) -> bool:
    """True for a tools/call that arrived over MCP (stdio, HTTP or the
    in-memory client), False for a direct ``FastMCP.call_tool()``."""
    try:
        return fastmcp_context is not None and \
            fastmcp_context.request_context is not None
    except Exception:  # noqa: BLE001
        return False


_DAEMON_KINDS = {"timeout": "timeout", "busy": "busy",
                 "worker_died": "internal"}


def _daemon_error_kind(text: str) -> str | None:
    """Kind of a daemon admission error (JSON text with a ``kind`` key)."""
    if not text.startswith("{") or '"kind"' not in text:
        return None
    try:
        doc = json.loads(text)
    except ValueError:
        return None
    return _DAEMON_KINDS.get(doc.get("kind")) if isinstance(doc, dict) \
        else None


#: largest canonical params recorded for replay (pre-flip cache warming)
REPLAY_MAX_CHARS = 4096


def _replay_params(tool: str, args: Any) -> dict | None:
    """The call's arguments when a later pre-flip warm-up may replay it:
    cacheable, side-effect-free (no artifact) ops with small params."""
    try:
        from .core.registry import get
        spec = get(tool)
        if spec is None or not spec.cacheable or spec.cost == "write" \
                or spec.artifacts or not isinstance(args, dict):
            return None
        if len(json.dumps(args, default=str)) > REPLAY_MAX_CHARS:
            return None
        return args
    except Exception:  # noqa: BLE001
        return None


_PROV_CACHE: dict = {}


def provenance(tool: str, args: Any, snapshot_id: str | None) -> dict:
    """The provenance record of one answer (``core.ontology.Provenance``):
    op, params (+ hash), snapshot and its data end (the AsOf "today"),
    code / config hashes and the environment. Knowledge-Plane bundles
    are projected from it (``knowledge_commit.bundle_from_op``). Never
    raises (fields degrade to None)."""
    rec: dict = {"op": tool, "params": args or {},
                 "params_hash": params_hash(args), "snapshot_id": snapshot_id,
                 "as_of": None, "code_hash": None, "config_hash": None,
                 "env": {}, "computed_at": datetime.now(timezone.utc)
                 .isoformat(timespec="seconds").replace("+00:00", "Z")}
    try:
        from . import store
        from .config import ROOT, load_config
        if "code" not in _PROV_CACHE:
            _PROV_CACHE["code"] = store.code_hash()
            lock = ROOT / "uv.lock"
            _PROV_CACHE["env"] = {
                "python": __import__("sys").version.split()[0],
                "lock_hash": (hashlib.sha256(lock.read_bytes()).hexdigest()
                              if lock.is_file() else None)}
        cfg = load_config()
        if _PROV_CACHE.get("cfg_id") != id(cfg):
            _PROV_CACHE["cfg_id"] = id(cfg)
            _PROV_CACHE["cfg_hash"] = store.config_hash(cfg)
        rec.update(code_hash=_PROV_CACHE["code"],
                   config_hash=_PROV_CACHE["cfg_hash"],
                   env=dict(_PROV_CACHE["env"]))
        if snapshot_id:
            end = store.snapshot_data_end(store.get_snapshot(snapshot_id))
            rec["as_of"] = end.isoformat() if end else None
    except Exception:  # noqa: BLE001 - provenance must never fail a call
        pass
    return rec


def make_middleware():
    """FastMCP middleware recording every tools/call (or None if the
    installed FastMCP has no middleware API)."""
    try:
        from fastmcp.server.middleware import Middleware
    except Exception:  # noqa: BLE001
        return None

    class OpsTelemetry(Middleware):
        async def on_call_tool(self, context, call_next):
            try:
                tool = str(getattr(context.message, "name", "unknown"))
                args = getattr(context.message, "arguments", None) or {}
                rss0 = _maxrss_mb()
            except Exception:  # noqa: BLE001
                tool, args, rss0 = "unknown", {}, 0.0
            t0 = time.perf_counter()
            ok, kind = True, None
            pin, snap_id = None, None
            info: dict = {"via": "inprocess"}
            info_tok = _CALL_INFO.set(info)
            try:
                want = requested_snapshot(
                    context.message, getattr(context, "fastmcp_context", None))
            except Exception:  # noqa: BLE001
                want = None
            try:
                try:
                    from .store import pinned
                    pin = pinned(want)
                    snap = pin.__enter__()
                    snap_id = snap.id if snap is not None else None
                except Exception as e:  # noqa: BLE001
                    pin = None
                    if want is not None:  # an explicit pin must not degrade
                        from fastmcp.exceptions import ToolError
                        raise ToolError(
                            f"snapshot {want!r} unavailable: {e}") from None
                try:
                    res = await call_next(context)
                except Exception as e:
                    # wire requests only: the Python API (`mcp.call_tool`)
                    # keeps raising as before
                    res = error_result_for(e) if _is_protocol_request(
                        getattr(context, "fastmcp_context", None)) else None
                    if res is None:
                        raise
                    ok, kind = False, type(e).__name__
                try:
                    meta = dict(getattr(res, "meta", None) or {})
                    pub = {k: info[k] for k in ("class", "cache", "queue_ms")
                           if k in info}
                    prev = meta.get(META_KEY)
                    meta[META_KEY] = {**(prev if isinstance(prev, dict)
                                         else {}),
                                      "snapshot_id": snap_id, **pub}
                    op_err = meta[META_KEY].get("error_kind")
                    if op_err:
                        info["op_error"] = op_err
                    elif not getattr(res, "is_error", False):
                        meta[META_KEY]["provenance"] = provenance(
                            tool, args, snap_id)
                    res.meta = meta
                except Exception:  # noqa: BLE001 - non-ToolResult results
                    pass
                return res
            except BaseException as e:
                ok, kind = False, type(e).__name__
                raise
            finally:
                if pin is not None:
                    try:
                        pin.__exit__(None, None, None)
                    except Exception:  # noqa: BLE001
                        pass
                _CALL_INFO.reset(info_tok)
                try:
                    rss1 = _maxrss_mb()
                    rec = {
                        "ts": datetime.now(timezone.utc).isoformat(
                            timespec="milliseconds"),
                        "tool": tool,
                        "params_hash": params_hash(args),
                        "duration_ms": round(
                            (time.perf_counter() - t0) * 1000.0, 1),
                        "ok": ok,
                        "error_kind": kind,
                        "pid": os.getpid(),
                        "caller": _caller(getattr(context, "fastmcp_context",
                                                  None)),
                        "maxrss_mb": round(rss1, 1),
                        "maxrss_delta_mb": round(max(0.0, rss1 - rss0), 1),
                        "rss_mb": (round(r, 1) if (r := _rss_mb()) is not None
                                   else None),
                        "snapshot": snap_id,
                    }
                    rec.update(info)
                    replay = _replay_params(tool, args)
                    if replay is not None:
                        rec["params"] = replay
                    shim = _http_headers().get(HEADER_SHIM_PID)
                    if shim:
                        rec["shim_pid"] = shim
                    write_record(rec)
                except Exception:  # noqa: BLE001
                    pass

    return OpsTelemetry()


def install(server) -> bool:
    """Attach the telemetry middleware to a FastMCP server (best-effort)."""
    try:
        mw = make_middleware()
        if mw is None:
            return False
        server.add_middleware(mw)
        return True
    except Exception:  # noqa: BLE001
        return False
