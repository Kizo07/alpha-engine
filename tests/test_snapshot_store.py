"""Snapshot data plane (v2 P1a), integration level.

1. ``alpha-engine build --skip-ingest`` stages an immutable snapshot, flips
   ``data/current`` atomically, and the mmapped panel reads equal the old
   DuckDB pivots exactly; a forced failing assertion leaves ``current``
   (and the legacy ``catalog.db`` link) untouched and no staging dir behind.
2. Four reader processes loop over MCP reads (price history + a light
   factor analysis) while a build runs and flips ``current``: zero errors,
   and every call is stamped (ops.jsonl ``snapshot``) with a valid snapshot
   id -- the old one before the flip, the new one after; result-cache keys
   carry over the no-change rebuild (content identity). Then pin + GC.

Runs on the tiny synthetic store (dbt included, ~10 s per build).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import pytest

from conftest import make_synthetic_store

ROOT = Path(__file__).resolve().parents[1]

from alpha_engine.datasets import _find_dbt  # noqa: E402

pytestmark = pytest.mark.skipif(
    _find_dbt() is None, reason="dbt executable not installed")

READER = r'''
import asyncio, json, os, sys
from fastmcp import Client
from alpha_engine.mcp_server import mcp

stop, ready, out = sys.argv[1:4]
CALLS = (("get_price_history", {"symbol": "T002", "limit": 5}),
         ("run_factor_analysis", {"signal_name": "mom_21d", "q": 2,
                                  "universe_basis": "snapshot"}))

async def main():
    n, errors = 0, []
    async with Client(mcp) as c:
        while True:
            for name, args in CALLS:
                try:
                    r = await c.call_tool_mcp(name=name, arguments=args)
                    txt = r.content[0].text
                    doc = json.loads(txt)
                    ok = not r.is_error and (
                        len(doc) == 5 if name == "get_price_history"
                        else "error" not in doc and doc["ic"]["n"] > 0)
                except Exception as e:  # noqa: BLE001
                    ok, txt = False, repr(e)
                n += 1
                if not ok:
                    errors.append(txt[:300])
            if n >= 4:
                open(ready, "a").close()
            if os.path.exists(stop):
                break
    with open(out, "w") as fh:
        json.dump({"n": n, "errors": errors}, fh)

asyncio.run(main())
'''


def _env(data: Path, **extra) -> dict:
    env = dict(os.environ)
    env["ALPHA_ENGINE_DATA_DIR"] = str(data)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT / "src"), *filter(None, [env.get("PYTHONPATH")])])
    env.pop("ALPHA_ENGINE_SNAPSHOT_FAULT", None)
    env.update(extra)
    return env


def _cli(data: Path, *argv: str, **extra) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "alpha_engine.cli", *argv],
                          cwd=str(ROOT), env=_env(data, **extra),
                          capture_output=True, text=True, timeout=600)


def _current(data: Path) -> str:
    return os.readlink(data / "current")


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("snapstore")
    wide = make_synthetic_store(tmp)
    data = tmp / "data"
    r = _cli(data, "build", "--skip-ingest")
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return data, wide


def test_build_flips_current_and_failure_leaves_it(store, monkeypatch):
    data, wide = store
    from alpha_engine import store as st
    from alpha_engine.catalog import adj_close_matrix, close_matrix
    from alpha_engine.factor_lab import load_price_panels

    first = _current(data)
    snap = data / first
    man = json.loads((snap / "manifest.json").read_text())
    assert man["snapshot_id"] == Path(first).name
    assert man["panels"]["shape"] == [len(wide.index), wide.shape[1]]
    assert man["datasets"]["prices"]["coverage"]["rows"] > 0
    assert man["code"]["hash"] and man["config_hash"]
    assert os.readlink(data / "catalog.db") == "current/catalog.duckdb"
    assert not os.access(snap / "catalog.duckdb", os.W_OK)
    assert not os.access(snap / "panels" / "adj_close.npy", os.W_OK)

    # panels == the SQL pivots they replace (exact), incl. a window that
    # starts inside T000's 20-session gap (forward-fill must not reach
    # back before `start`)
    monkeypatch.setenv("ALPHA_ENGINE_DATA_DIR", str(data))
    gap_start = str(wide.index[155].date())
    orig = st.panel_set

    def both(fn):
        a = fn()
        monkeypatch.setattr(st, "panel_set", lambda s: None)
        try:
            return a, fn()
        finally:
            monkeypatch.setattr(st, "panel_set", orig)

    tick = list(wide.columns) + ["NOPE"]
    for start, end in ((None, None), (gap_start, None),
                       ("2022-06-01", "2022-09-30")):
        for f in (adj_close_matrix, close_matrix):
            a, b = both(lambda: f(tick, start=start, end=end))
            pd.testing.assert_frame_equal(a, b, check_exact=True)
        a, b = both(lambda: load_price_panels(start=start, end=end,
                                              universe_basis="snapshot"))
        assert list(a[0]) == list(b[0])
        for k in a[0]:
            pd.testing.assert_frame_equal(a[0][k], b[0][k], check_exact=True)
    panels, _, _ = load_price_panels(start=gap_start, universe_basis="snapshot")
    assert panels["CLOSE"]["T000"].iloc[:5].isna().all()  # in the gap

    # relocatable (P3): raw views hold snapshot-relative parquet paths, so
    # a reflinked copy elsewhere answers on its own files
    from alpha_engine.sql_sandbox import run_query
    moved = data.parent / "moved" / snap.name
    moved.parent.mkdir()
    subprocess.run(["cp", "-a", "--reflink=auto", str(snap), str(moved)],
                   check=True)
    con = st.connect_catalog(moved / "catalog.duckdb")
    try:
        files = con.execute("SELECT DISTINCT filename FROM read_parquet("
                            "'parquet/prices/*.parquet', filename=true)"
                            ).fetchall()
        assert files and all(f[0].startswith(str(moved)) for f in files)
        n = con.execute("SELECT count(*) FROM prices").fetchone()[0]
        assert n > 0
    finally:
        con.close()
    q = run_query(st.Snapshot(snap.name, moved),
                  "SELECT count(*) FROM marts.returns_daily")
    assert "error" not in q and q["rows"][0][0] > 0

    # forced failing assertion: non-zero exit, current + legacy link intact
    before = sorted(p.name for p in (data / "snapshots").iterdir())
    r = _cli(data, "build", "--skip-ingest",
             ALPHA_ENGINE_SNAPSHOT_FAULT="assert")
    assert r.returncode != 0
    assert "current unchanged" in r.stdout
    assert _current(data) == first
    assert os.readlink(data / "catalog.db") == "current/catalog.duckdb"
    assert sorted(p.name for p in (data / "snapshots").iterdir()) == before


def test_readers_survive_build_flip_then_pin_and_gc(store, tmp_path,
                                                    monkeypatch):
    data, _ = store
    old = Path(_current(data)).name
    ops = tmp_path / "ops.jsonl"
    stop = tmp_path / "stop"
    env = _env(data, ALPHA_ENGINE_OPS_LOG=str(ops))
    procs = []
    for i in range(4):
        procs.append(subprocess.Popen(
            [sys.executable, "-c", READER, str(stop),
             str(tmp_path / f"ready{i}"), str(tmp_path / f"out{i}.json")],
            cwd=str(ROOT), env=env))
    try:
        deadline = time.time() + 180
        while not all((tmp_path / f"ready{i}").exists() for i in range(4)):
            assert time.time() < deadline, "readers did not start"
            assert all(p.poll() is None for p in procs), "a reader died"
            time.sleep(0.2)
        # the build replays the readers' calls (ops.jsonl) on the staged
        # snapshot before the flip (P3 pre-flip cache warming)
        r = _cli(data, "build", "--skip-ingest", ALPHA_ENGINE_OPS_LOG=str(ops),
                 ALPHA_ENGINE_WARM_MAX_PSI="100",       # no pressure gate
                 ALPHA_ENGINE_WARM_MIN_AVAILABLE_GB="0")
        assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
        assert "cache warm-up: 2 stored / 2 top calls" in r.stdout, \
            r.stdout[-2000:]
        new = Path(_current(data)).name
        assert new != old
        # let every reader complete calls on the new snapshot
        deadline = time.time() + 120
        while True:
            recs = [json.loads(ln) for ln in ops.read_text().splitlines()]
            pids_new = {x["pid"] for x in recs if x["snapshot"] == new}
            if len(pids_new) == 4:
                break
            assert time.time() < deadline, "readers never saw the new snapshot"
            time.sleep(0.2)
    finally:
        stop.touch()
        for p in procs:
            p.wait(timeout=120)

    outs = [json.loads((tmp_path / f"out{i}.json").read_text())
            for i in range(4)]
    assert all(o["n"] > 0 for o in outs)
    assert [o["errors"] for o in outs] == [[], [], [], []]
    recs = [json.loads(ln) for ln in ops.read_text().splitlines()]
    assert recs and all(x["ok"] for x in recs)
    assert {x["snapshot"] for x in recs} == {old, new}
    for x in recs:   # every stamp names a complete, readable snapshot
        assert (data / "snapshots" / x["snapshot"] / "manifest.json").is_file()

    # P3c: the rebuild changed no input, so result-cache keys carry over to
    # the new snapshot (content identity); answers naming it (sql) do not
    from alpha_engine.result_cache import ResultCache
    monkeypatch.setenv("ALPHA_ENGINE_DATA_DIR", str(data))
    rc = ResultCache(tmp_path / "rc", enabled=False)
    args = {"symbol": "T001", "limit": 5}
    assert rc.key("get_price_history", args, old) == \
        rc.key("get_price_history", args, new)
    assert rc.key("sql", {"query": "SELECT 1"}, old) != \
        rc.key("sql", {"query": "SELECT 1"}, new)

    # pin + GC: a leased snapshot survives retention, current always does
    assert _cli(data, "snapshot", "pin", old, "--ttl", "1h").returncode == 0
    r = _cli(data, "snapshot", "gc", "--keep-last", "1",
             "--keep-month-ends", "0")
    assert r.returncode == 0, r.stdout
    assert (data / "snapshots" / old).is_dir()
    assert _cli(data, "snapshot", "unpin", old).returncode == 0
    r = _cli(data, "snapshot", "gc", "--keep-last", "1",
             "--keep-month-ends", "0")
    assert json.loads(r.stdout)["removed"] == [old]
    assert not (data / "snapshots" / old).exists()
    assert Path(_current(data)).name == new
