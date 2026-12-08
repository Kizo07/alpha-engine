"""Refresh freshness contract writer (``latest_refresh.json``).

Every scheduled refresh job ends here, whatever happened -- success, a
failed step, a lock-skip, a timeout or a signal -- so consumers (deer-flow
agents, ``alpha-engine status`` readers) never see a silently stale file.

Schema (backward compatible; fields after ``freshness_error`` are new)::

    generated_at     ISO-8601 local time the contract was written
    steps            {step_name: exit_code | null}  (null = not run)
    overall_exit     exit code of the job
    freshness        catalog.freshness_report() digest | null
    freshness_error  str | null
    outcome          ok | failed | skipped | timeout
    job              daily | lse | ext_weekly | ...
    reason           free text for skipped/failed/timeout | null
    started_at       ISO-8601 job start | null
    log              path of the job log | null
    snapshot_id      data snapshot readers see after the job (``data/current``)
                     | null before the first snapshot; ``freshness`` is
                     computed against this snapshot
    snapshot_created_at  its build time (UTC) | null
    sources          {source: {outcome, ok, severity, finished_at, error,
                     calls, dead, budget_hit}} -- last fetch-engine result
                     per source (``data/landing/_status``; P4)

The ``daily`` job owns ``latest_refresh.json`` (the canonical contract);
other jobs write ``latest_<job>.json`` with the same schema. Every write
also appends one compact line to ``refresh_history.jsonl``. Writes are
atomic (tmp file in the same directory + ``os.replace``).

CLI (used by ``scripts/_refresh_lib.sh``)::

    python -m alpha_engine.refresh_contract --job daily --outcome ok \\
        --step lse_stocks_daily=0 --step factors_refresh=0 --step build=
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import tempfile
from datetime import datetime
from pathlib import Path

OUTCOMES = ("ok", "failed", "skipped", "timeout")
CANONICAL_JOB = "daily"


def contract_name(job: str) -> str:
    return ("latest_refresh.json" if job == CANONICAL_JOB
            else f"latest_{job}.json")


def default_status_dir() -> Path:
    from .config import data_dir

    return data_dir() / "reports" / "status"


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp",
                               dir=path.parent)
    try:
        with os.fdopen(fd, "w") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _overall(steps: dict[str, int | None], outcome: str) -> int:
    for rc in steps.values():
        if rc not in (None, 0):
            return int(rc)
    return 75 if outcome == "skipped" else (124 if outcome == "timeout"
                                            else 0)


def write_contract(job: str, outcome: str,
                   steps: dict[str, int | None],
                   overall_exit: int | None = None,
                   reason: str | None = None,
                   started_at: str | None = None,
                   log: str | None = None,
                   status_dir: Path | None = None,
                   freshness: bool = True) -> Path:
    """Write the contract for ``job`` atomically; returns its path.

    Never raises on a freshness failure (recorded in ``freshness_error``);
    raises only if the file itself cannot be written.
    """
    if outcome not in OUTCOMES:
        raise ValueError(f"outcome must be one of {OUTCOMES}: {outcome!r}")
    out: dict = {
        "generated_at": datetime.now().astimezone().isoformat(
            timespec="seconds"),
        "steps": dict(steps),
        "overall_exit": (int(overall_exit) if overall_exit is not None
                         else _overall(steps, outcome)),
        "freshness": None,
        "freshness_error": None,
        "outcome": outcome,
        "job": job,
        "reason": reason or None,
        "started_at": started_at or None,
        "log": log or None,
        "snapshot_id": None,
        "snapshot_created_at": None,
        "sources": None,
    }
    try:
        from .store import current_snapshot

        snap = current_snapshot()
        if snap is not None:
            out["snapshot_id"] = snap.id
            out["snapshot_created_at"] = snap.manifest().get("created_at")
    except Exception:  # noqa: BLE001 - contract must still land
        pass
    try:
        from .fetch.gate import sources_digest
        out["sources"] = sources_digest()
    except Exception:  # noqa: BLE001 - contract must still land
        pass
    if freshness:
        try:
            from .catalog import freshness_report
            from .store import pinned

            with pinned(out["snapshot_id"]) if out["snapshot_id"] \
                    else contextlib.nullcontext():
                out["freshness"] = freshness_report()
        except Exception as e:  # noqa: BLE001 - contract must still land
            out["freshness_error"] = f"{type(e).__name__}: {e}"[:500]
    else:
        out["freshness_error"] = "skipped (--no-freshness)"
    sdir = Path(status_dir) if status_dir else default_status_dir()
    path = sdir / contract_name(job)
    _atomic_write(path, json.dumps(out, indent=1, default=str))
    hist = {k: out[k] for k in ("generated_at", "job", "outcome",
                                "overall_exit", "steps", "reason",
                                "snapshot_id")}
    with open(sdir / "refresh_history.jsonl", "a") as fh:
        fh.write(json.dumps(hist, default=str) + "\n")
    return path


def _parse_step(spec: str) -> tuple[str, int | None]:
    name, sep, rc = spec.partition("=")
    if not sep or not name:
        raise argparse.ArgumentTypeError(
            f"--step expects NAME=EXIT (EXIT may be empty): {spec!r}")
    rc = rc.strip()
    if rc in ("", "null", "None"):
        return name, None
    try:
        return name, int(rc)
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"bad exit code in {spec!r}") from e


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m alpha_engine.refresh_contract",
        description="Write the refresh freshness contract (atomic).")
    ap.add_argument("--job", default=CANONICAL_JOB)
    ap.add_argument("--outcome", required=True, choices=OUTCOMES)
    ap.add_argument("--step", action="append", default=[], type=_parse_step,
                    metavar="NAME=EXIT", help="repeatable; empty EXIT = "
                    "step not run (null)")
    ap.add_argument("--overall-exit", type=int, default=None)
    ap.add_argument("--reason", default=None)
    ap.add_argument("--started-at", default=None)
    ap.add_argument("--log", default=None)
    ap.add_argument("--status-dir", type=Path, default=None)
    ap.add_argument("--no-freshness", action="store_true")
    a = ap.parse_args(argv)
    path = write_contract(
        a.job, a.outcome, dict(a.step), overall_exit=a.overall_exit,
        reason=a.reason, started_at=a.started_at, log=a.log,
        status_dir=a.status_dir, freshness=not a.no_freshness)
    print(f"wrote {path} (outcome={a.outcome})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
