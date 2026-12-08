"""Shared daemon (v2 P1b), integration level, on the tiny synthetic store.

1. Shim -> daemon end to end: six stdio agents start at once and auto-spawn
   exactly ONE daemon; identical heavy calls compute once (single-flight /
   cache); results carry the snapshot id; forked PNG exports render on the
   daemon's shared browser; the shim stays light (no numpy);
   ``kill -9`` of the daemon mid-session is invisible to the agent (the shim
   respawns it and retries the idempotent call).
2. ``sql``: SELECT-family queries over the snapshot's views work; a canary
   file outside the snapshot cannot be read via read_text / read_csv / COPY
   / ATTACH / INSTALL / LOAD / SET -- through the tool AND directly on the
   sandboxed DuckDB connection (engine-level, no allowlist in front).
3. No daemon and autostart off -> the shim serves in-process (legacy).
"""
from __future__ import annotations

import asyncio
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from conftest import make_synthetic_store

ROOT = Path(__file__).resolve().parents[1]

from alpha_engine.datasets import _find_dbt  # noqa: E402

pytestmark = pytest.mark.skipif(
    _find_dbt() is None, reason="dbt executable not installed")


def _env(data: Path, **extra) -> dict:
    env = dict(os.environ)
    env["ALPHA_ENGINE_DATA_DIR"] = str(data)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT / "src"), *filter(None, [env.get("PYTHONPATH")])])
    for k in ("ALPHA_ENGINE_SNAPSHOT_FAULT", "ALPHA_ENGINE_MCP_MODE",
              "ALPHA_ENGINE_DAEMON_URL", "ALPHA_ENGINE_SNAPSHOT_ID"):
        env.pop(k, None)
    env.update(extra)
    return env


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("daemonstore")
    make_synthetic_store(tmp)
    data = tmp / "data"
    r = subprocess.run([sys.executable, "-m", "alpha_engine.cli", "build",
                        "--skip-ingest"], cwd=str(ROOT), env=_env(data),
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return data


def _ppid(proc: Path) -> int | None:
    try:
        stat = (proc / "stat").read_text()
        return int(stat.rsplit(")", 1)[1].split()[1])
    except (OSError, ValueError, IndexError):
        return None


def _alive(pid: int) -> bool:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return False
    return stat.rsplit(")", 1)[1].split()[0] != "Z"


def _client(env: dict):
    from fastmcp import Client
    from fastmcp.client.transports import StdioTransport
    return Client(StdioTransport(command=sys.executable,
                                 args=["-m", "alpha_engine.mcp_server"],
                                 env=env, cwd=str(ROOT)))


class _RawShim:
    """One stdio agent: `python -m alpha_engine.mcp_server`, line JSON-RPC."""

    def __init__(self, env: dict):
        self.p = subprocess.Popen([sys.executable, "-m", "alpha_engine.mcp_server"],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  env=env, cwd=str(ROOT))
        self.n = 0
        r = self.rpc("initialize", {"protocolVersion": "2025-06-18",
                                    "capabilities": {},
                                    "clientInfo": {"name": "t", "version": "1"}})
        assert "result" in r, r
        self.p.stdin.write(b'{"jsonrpc":"2.0","method":"notifications/initialized"}\n')
        self.p.stdin.flush()

    def rpc(self, method: str, params: dict) -> dict:
        self.n += 1
        self.p.stdin.write((json.dumps({"jsonrpc": "2.0", "id": self.n,
                                        "method": method, "params": params})
                            + "\n").encode())
        self.p.stdin.flush()
        return json.loads(self.p.stdout.readline())

    def call(self, name: str, args: dict) -> dict:
        r = self.rpc("tools/call", {"name": name, "arguments": args})
        assert "result" in r, r
        return r["result"]

    def close(self):
        self.p.stdin.close()
        self.p.wait(30)


def test_shim_daemon_spawn_cache_and_kill9(store, tmp_path):
    from alpha_engine import mcp_shim
    sock = Path(os.environ.get("XDG_RUNTIME_DIR") or "/tmp") / \
        f"ae-test-{os.getpid()}.sock"
    ops = tmp_path / "ops.jsonl"
    env = _env(store, ALPHA_ENGINE_DAEMON_SOCKET=str(sock),
               ALPHA_ENGINE_DAEMON_AUTOSTART="spawn",
               ALPHA_ENGINE_DAEMON_PYTHON=sys.executable,
               ALPHA_ENGINE_OPS_LOG=str(ops))
    ep = mcp_shim.Endpoint("uds", path=str(sock))
    heavy = ("run_factor_analysis", {"signal_name": "mom_21d", "q": 2,
                                     "universe_basis": "snapshot"})
    current = Path(os.readlink(store / "current")).name

    def agent(i: int, out: dict):
        # raw JSON-RPC over the shim's stdio: six real stdio agents in
        # parallel (fastmcp's client can stall closing many stdio sessions
        # in one event loop, which is not what is under test here)
        sh = _RawShim(env)
        try:
            r1 = sh.call(*heavy)
            r2 = sh.call("get_price_history", {"symbol": "T002", "limit": 3})
            out[i] = (r1, r2)
        finally:
            sh.close()

    try:
        out: dict = {}
        threads = [threading.Thread(target=agent, args=(i, out))
                   for i in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(300)
        assert len(out) == 6
        texts = {r1["content"][0]["text"] for r1, _ in out.values()}
        assert len(texts) == 1 and "ic" in json.loads(texts.pop())
        assert all(not r1["isError"] and not r2["isError"]
                   for r1, r2 in out.values())
        assert all(r1["_meta"]["alpha_engine"]["snapshot_id"] == current
                   for r1, _ in out.values())
        recs = [json.loads(x) for x in ops.read_text().splitlines()]
        assert len({r["pid"] for r in recs}) == 1     # ONE daemon served all
        fa = [r for r in recs if r["tool"] == heavy[0]]
        assert len(fa) == 6 and all(r["via"] == "daemon" for r in fa)
        assert sum(r["cache"] == "miss" for r in fa) == 1  # computed once
        assert {r["cache"] for r in fa} <= {"miss", "hit", "shared"}
        miss = next(r for r in fa if r["cache"] == "miss")
        assert miss["class"] == "heavy" and miss["child_pid"] != miss["pid"]

        # a forked heavy call's PNG exports render on the daemon's one
        # shared browser (render_service), not a browser of its own
        from alpha_engine.viz import chrome_path
        if chrome_path() is not None:
            sh = _RawShim(env)
            try:
                rep = sh.call("render_report", {
                    "report": "single_name", "symbol": "T002",
                    "png_dir": str(tmp_path / "pngs")})
            finally:
                sh.close()
            assert not rep["isError"], rep["content"][0]["text"]
            pngs = json.loads(rep["content"][0]["text"])["pngs"]
            assert pngs and all(Path(p).stat().st_size > 0
                                for p in pngs.values())
            assert mcp_shim.health(ep)["renderer"]["requests"] == len(pngs)

        async def survive_kill():
            async with _client(env) as c:
                r = await c.call_tool_mcp(name="list_instruments", arguments={})
                assert not r.is_error
                rec = [json.loads(x) for x in ops.read_text().splitlines()][-1]
                maps = Path(f"/proc/{rec['shim_pid']}/maps").read_text()
                assert "numpy" not in maps and "duckdb" not in maps
                old = mcp_shim.health(ep)["pid"]
                os.kill(old, signal.SIGKILL)
                r = await c.call_tool_mcp(
                    name="run_momentum_backtest",
                    arguments={"universe_basis": "snapshot", "lookback_days": 21,
                               "top_n": 2})
                assert not r.is_error, r.content[0].text
                assert r.meta["alpha_engine"]["snapshot_id"] == current
                new = mcp_shim.health(ep)["pid"]
                assert new != old
        asyncio.run(survive_kill())
    finally:
        h = mcp_shim.health(ep)
        if h:
            # graceful SIGTERM (systemd stop): the daemon exits by itself,
            # takes its forkserver/workers along and removes its sockets
            kids = [int(p.name) for p in Path("/proc").iterdir()
                    if p.name.isdigit() and _ppid(p) == h["pid"]]
            os.kill(h["pid"], signal.SIGTERM)
            deadline = time.time() + 30
            while _alive(h["pid"]) and time.time() < deadline:
                time.sleep(0.2)
            assert not _alive(h["pid"])
            assert not sock.exists()
            assert not Path(f"{sock}.render.sock").exists()
            assert kids and not [k for k in kids if _alive(k)]
            log = (store / "logs" / "daemon.log").read_text()
            assert "alpha-engined: stopped (SIGTERM)" in log
        for extra in (".lock", ".spawn.lock"):   # flock targets stay by design
            Path(f"{sock}{extra}").unlink(missing_ok=True)


def test_sql_sandbox_canary(store, tmp_path, monkeypatch):
    from fastmcp import Client

    from alpha_engine import sql_sandbox, store as st
    from alpha_engine.mcp_server import mcp

    canary = tmp_path / "ae_sandbox_canary.txt"
    secret = "CANARY-7f3e9a"
    canary.write_text(f"{secret}\n")
    monkeypatch.setenv("ALPHA_ENGINE_DATA_DIR", str(store))
    monkeypatch.setenv("ALPHA_ENGINE_OPS_LOG", "off")
    c = str(canary)
    attacks = [f"SELECT * FROM read_text('{c}')",
               f"SELECT * FROM read_csv('{c}')",
               f"SELECT * FROM read_blob('{c}')",
               f"SELECT * FROM '{c}'",
               f"COPY (SELECT 1) TO '{tmp_path}/out.csv'",
               f"COPY prices FROM '{c}'",
               f"ATTACH '{c}' AS x",
               "INSTALL httpfs", "LOAD httpfs",
               "SET enable_external_access = true",
               "SELECT 1; SELECT 2"]

    async def calls():
        async with Client(mcp) as cl:
            ok = await cl.call_tool_mcp(name="sql", arguments={
                "query": "SELECT ticker, count(*) AS n FROM prices "
                         "GROUP BY 1 ORDER BY 1", "max_rows": 3})
            desc = await cl.call_tool_mcp(name="sql", arguments={
                "query": "DESCRIBE prices"})
            bad = [await cl.call_tool_mcp(name="sql", arguments={"query": q})
                   for q in attacks]
            return ok, desc, bad
    ok, desc, bad = asyncio.run(calls())
    doc = json.loads(ok.content[0].text)
    assert doc["row_count"] == 3 and doc["truncated"] is True
    assert [x["name"] for x in doc["columns"]] == ["ticker", "n"]
    assert doc["snapshot_id"] == Path(os.readlink(store / "current")).name
    assert "adj_close" in desc.content[0].text
    for q, r in zip(attacks, bad):
        text = r.content[0].text
        assert secret not in text, q
        assert "error" in json.loads(text), q

    # engine level: the sandboxed connection itself refuses, no allowlist
    with st.pinned():
        snap = st.active_snapshot()
    con = sql_sandbox.connect(snap)
    try:
        assert con.execute("SELECT count(*) FROM prices").fetchone()[0] > 0
        for q in attacks[:-1]:
            try:
                rows = con.execute(q).fetchall()
            except Exception as e:  # noqa: BLE001 - expected refusals
                assert secret not in str(e)
                continue
            assert secret not in json.dumps(rows, default=str), q
            pytest.fail(f"engine executed {q!r}")
        assert not (tmp_path / "out.csv").exists()
    finally:
        con.close()


def test_shim_falls_back_in_process_when_no_daemon(store, tmp_path):
    env = _env(store, ALPHA_ENGINE_DAEMON_SOCKET=str(tmp_path / "none.sock"),
               ALPHA_ENGINE_DAEMON_AUTOSTART="off",
               ALPHA_ENGINE_OPS_LOG=str(tmp_path / "ops.jsonl"))

    async def go():
        async with _client(env) as c:
            tools = await c.list_tools()
            r = await c.call_tool_mcp(name="get_price_history",
                                      arguments={"symbol": "T001", "limit": 2})
            return tools, r
    tools, r = asyncio.run(go())
    from alpha_engine.core import registry
    assert len(tools) == len(registry.all_ops()) and not r.is_error
    rec = json.loads((tmp_path / "ops.jsonl").read_text().splitlines()[-1])
    assert rec["via"] == "inprocess"
