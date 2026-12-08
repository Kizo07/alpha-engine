"""Per-source severity in builds.

``block`` sources (their absence breaks core ops: prices, universe /
membership, Fama-French factors incl. the risk-free rate) stop a snapshot
publish when their latest run in the current window failed or kept stale
data; ``warn`` sources carry their previous file forward and are only
reported (``latest_*.json`` -> ``sources``). The window starts at the
refresh job's start (``AE_JOB_STARTED_AT``, exported by
``scripts/_refresh_lib.sh``), else at the current snapshot's build time,
so a weekly-source failure blocks that week's build but not every later
daily build. Override: ``ALPHA_ENGINE_SOURCE_GATE=off`` or
``fetch.gate: false``.
"""
from __future__ import annotations

import os
from datetime import datetime, timezone

from .engine import gate_enabled
from .landing import read_statuses
from .spec import load_source_specs

BLOCKING = ("stale", "failed")
JOB_ENV = "AE_JOB_STARTED_AT"


def _ts(v) -> datetime | None:
    if not v:
        return None
    try:
        d = datetime.fromisoformat(str(v).replace("Z", "+00:00"))
    except ValueError:
        return None
    return d if d.tzinfo else d.astimezone()


def window_start(cfg: dict | None = None) -> datetime | None:
    env = _ts(os.environ.get(JOB_ENV, "").strip())
    if env is not None:
        return env
    try:
        from ..store import current_snapshot
        snap = current_snapshot(cfg)
        if snap is not None:
            return _ts(snap.manifest().get("created_at"))
    except Exception:  # noqa: BLE001 - no snapshot: whole history counts
        return None
    return None


def blocking_failures(cfg: dict | None = None) -> list[str]:
    """``["ff: stale (GET failed ...)", ...]`` -- empty when publishable."""
    if not gate_enabled(cfg):
        return []
    specs = load_source_specs(cfg)
    since = window_start(cfg)
    out = []
    for sid, st in read_statuses(cfg).items():
        spec = specs.get(sid)
        if spec is None or spec.severity != "block":
            continue
        if st.get("outcome") not in BLOCKING:
            continue
        fin = _ts(st.get("finished_at"))
        if since is not None and fin is not None and fin < since:
            continue
        out.append(f"{sid}: {st.get('outcome')} ({(st.get('error') or '')[:160]})")
    return out


def sources_digest(cfg: dict | None = None) -> dict:
    """Per-source last result for the refresh contract (``sources``)."""
    specs = {}
    try:
        specs = load_source_specs(cfg)
    except Exception:  # noqa: BLE001 - contract must still land
        pass
    out = {}
    for sid, st in read_statuses(cfg).items():
        out[sid] = {k: st.get(k) for k in (
            "outcome", "ok", "severity", "finished_at", "error", "calls",
            "dead", "budget_hit")}
        if sid in specs:
            out[sid]["severity"] = specs[sid].severity
    return out


def utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
