"""Pre-flip result-cache warming (v2 P3).

The P1/P2 load tests showed memory PSI at 16-18 % for about a minute
after every ``current`` flip: every cache key embeds the snapshot id, so
the flip turns the whole working set into misses at once and the daemon
answers them with a burst of concurrent heavy workers. The builder now
pays that cost *before* the flip, serially and within a time budget:

1. read the recent tail of ``ops.jsonl`` (telemetry records the
   arguments of cacheable, artifact-free calls: ``params``);
2. rank the distinct successful (op, params) calls by frequency (heavy
   calls weighted ``HEAVY_WEIGHT`` x: their misses are what hurts) and
   keep the top ``top_k``;
3. run each against the *staged* snapshot (complete, not yet current)
   exactly as a daemon worker would (``mcp.call_tool`` under a pin, no
   middleware) and store the answer under the key the daemon will
   compute after the flip (``ResultCache.key(op, params, snapshot_id)``).

Never raises: a failed warm-up only means a colder flip.

Config (``storage.snapshots.warm_cache``): ``enabled`` (true), ``top_k``
(30), ``budget_s`` (60), ``window_h`` (24), ``tail_mb`` (32),
``max_psi`` (10) / ``min_available_gb`` (3.0): calls wait while memory
PSI ``some avg10`` is above / ``MemAvailable`` below these.
"""
from __future__ import annotations

import asyncio
import json
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path


def warm_cfg(cfg: dict) -> dict:
    """``storage.snapshots.warm_cache``; ``ALPHA_ENGINE_WARM_<KEY>`` env
    vars override (load tests, one-off builds, tests)."""
    import os
    snap = ((cfg.get("storage") or {}).get("snapshots") or {})
    w = dict(snap.get("warm_cache") or {}) if not isinstance(
        snap.get("warm_cache"), bool) else {"enabled": snap["warm_cache"]}
    for key in ("enabled", "top_k", "budget_s", "max_psi",
                "min_available_gb"):
        env = f"ALPHA_ENGINE_WARM_{key.upper()}"
        if os.environ.get(env, "").strip():
            v = os.environ[env].strip()
            w[key] = v.lower() not in ("0", "false", "off", "no") \
                if key == "enabled" else v
    return {"enabled": bool(w.get("enabled", True)),
            "top_k": int(w.get("top_k", 30)),
            "budget_s": float(w.get("budget_s", 60)),
            "window_h": float(w.get("window_h", 24)),
            # hold (within the budget) while the box is under memory
            # pressure: the warm-up must not add to a burst it replaces
            "max_psi": float(w.get("max_psi", 10)),
            "min_available_gb": float(w.get("min_available_gb", 3.0)),
            "tail_mb": float(w.get("tail_mb", 32))}


#: ranking weight of heavy calls relative to light ones
HEAVY_WEIGHT = 4


def _tail_lines(path: Path, max_bytes: int) -> list[str]:
    try:
        size = path.stat().st_size
        with open(path, "rb") as f:
            if size > max_bytes:
                f.seek(size - max_bytes)
                f.readline()                     # drop the partial line
            return f.read().decode("utf-8", "replace").splitlines()
    except OSError:
        return []


def top_calls(log_path: Path, top_k: int, window_h: float = 24.0,
              tail_mb: float = 32.0, now: datetime | None = None
              ) -> list[tuple[str, dict, int]]:
    """Most frequent successful replayable calls in the recent log:
    [(op, params, count)], most frequent first."""
    from .core.registry import get
    from .telemetry import params_hash
    now = now or datetime.now(timezone.utc)
    cutoff = now - timedelta(hours=window_h)
    counts: Counter = Counter()
    params: dict[tuple[str, str], dict] = {}
    for line in _tail_lines(log_path, int(tail_mb * 2**20)):
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        p = rec.get("params")
        if not isinstance(p, dict) or not rec.get("ok") \
                or rec.get("op_error"):
            continue
        try:
            if datetime.fromisoformat(rec["ts"]) < cutoff:
                continue
        except (KeyError, TypeError, ValueError):
            continue
        spec = get(str(rec.get("tool")))
        if spec is None or not spec.cacheable or spec.artifacts \
                or spec.cost == "write":
            continue
        k = (spec.name, params_hash(p))
        counts[k] += 1
        params.setdefault(k, p)
    # a heavy miss after the flip costs a ~300 MB worker, a light one a
    # few ms: heavy calls weigh HEAVY_WEIGHT times their frequency
    def score(kv):
        (op, _h), n = kv
        spec = get(op)
        return -(n * (HEAVY_WEIGHT if spec.cost == "heavy" else 1)), kv[0]
    ranked = sorted(counts.items(), key=score)
    return [(op, params[(op, h)], n) for (op, h), n in ranked[:top_k]]


def _pressured(wc: dict) -> bool:
    from .daemon import _mem_available_gb, _psi_some_avg10
    psi, avail = _psi_some_avg10(), _mem_available_gb()
    return (psi is not None and psi > wc["max_psi"]) or \
        (avail is not None and avail < wc["min_available_gb"])


def warm(snap, cfg: dict, log=print) -> dict:
    """Populate the result cache for `snap` (staged, complete) with the
    top-K recent calls; see module doc. Returns a summary."""
    t0 = time.perf_counter()
    out = {"calls": 0, "stored": 0, "present": 0, "failed": 0,
           "skipped_budget": 0, "seconds": 0.0}
    try:
        wc = warm_cfg(cfg)
        if not wc["enabled"] or wc["top_k"] <= 0:
            out["disabled"] = True
            return out
        from .config import data_dir
        from .daemon import daemon_config
        from .telemetry import ops_log_path
        log_path = ops_log_path()
        if log_path is None or not Path(log_path).is_file():
            return out
        calls = top_calls(Path(log_path), wc["top_k"], wc["window_h"],
                          wc["tail_mb"])
        out["calls"] = len(calls)
        if not calls:
            return out
        conf = daemon_config(cfg)
        if not conf["cache"]:
            out["disabled"] = True
            return out
        from . import mcp_server, store
        from .result_cache import ResultCache
        cache = ResultCache(data_dir(cfg) / "cache" / "results",
                            max_mb=conf["cache_max_mb"], enabled=True,
                            content_keys=conf["cache_content_keys"])
        deadline = time.monotonic() + wc["budget_s"]
        with store.pinned(snap.id, cfg):
            for i, (op, params, _n) in enumerate(calls):
                if time.monotonic() >= deadline:
                    out["skipped_budget"] = len(calls) - i
                    break
                while time.monotonic() < deadline and _pressured(wc):
                    out["paused_s"] = round(out.get("paused_s", 0) + 0.5, 1)
                    time.sleep(0.5)
                if time.monotonic() >= deadline:
                    out["skipped_budget"] = len(calls) - i
                    break
                key = cache.key(op, params, snap.id)
                if cache._path(key).exists():
                    out["present"] += 1
                    continue
                try:
                    res = asyncio.run(mcp_server.mcp.call_tool(
                        op, params, run_middleware=False))
                except Exception:  # noqa: BLE001 - errors are never cached
                    out["failed"] += 1
                    continue
                if cache.put(key, op, res):
                    out["stored"] += 1
    except Exception as e:  # noqa: BLE001 - warming never fails a build
        out["error"] = f"{type(e).__name__}: {e}"
    out["seconds"] = round(time.perf_counter() - t0, 2)
    try:
        log(f"cache warm-up: {out['stored']} stored / {out['calls']} top "
            f"calls ({out['present']} present, {out['failed']} failed) in "
            f"{out['seconds']} s")
    except Exception:  # noqa: BLE001
        pass
    return out


__all__ = ["warm", "top_calls", "warm_cfg"]
