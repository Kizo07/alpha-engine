"""P1b load test: N simulated agents, each its own stdio shim, one daemon.

    .venv/bin/python scripts/load_test.py --agents 30 --duration 420 \
        --out .loadtest_scratch/run1

What it does

* Clones the frozen store (``data_golden``, btrfs reflink) into a scratch
  data root, so nothing outside the scratch dir is written.
* Starts N agents. Each agent is one ``python -m alpha_engine.mcp_server``
  process (the production stdio shim) driven by a tiny JSON-RPC client in
  this process (asyncio pipes; no fastmcp per agent, so the driver itself
  stays ~50 MB). All shims start at once with ``autostart=spawn`` and must
  start exactly one daemon between them.
* Workload per call (weights): 60 % light reads, 25 % factor analysis /
  momentum backtests (varied params from small grids, so repeats hit the
  cache), 10 % sweeps / optimizers / attribution / risk / ML / spark tools,
  5 % charts + ``sql``. Think time uniform [--think-min, --think-max] s
  (default 1-5 s: several times faster than an LLM agent's turn).
* Records --baseline-s of idle machine samples first (the box is shared:
  PSI / swap move with the owner's other work too).
* Mid-run: ``kill -9`` the daemon at --kill-at (fraction of the run), and
  ``alpha-engine build --skip-ingest`` (flips ``current``) at --build-at.
* Samples every 0.5 s: MemAvailable, memory PSI ``some avg10``, swap used,
  daemon process-tree RSS and PSS (daemon + forkserver + workers), shim RSS.
  Aborts (kills everything) if MemAvailable < --min-avail-gb.

Pass criteria recorded in ``<out>.json`` (and printed as markdown):
zero client-visible errors (JSON-RPC errors, transport failures, isError
results; ``sql`` sandbox refusals are intended domain errors and counted
separately), every result's snapshot id is a snapshot that existed (old or
new), PSI some avg10 max < 5 %, swap delta ~ 0.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import shutil
import signal
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alpha_engine import mcp_shim  # noqa: E402  (light)
from alpha_engine.daemon import tool_class  # noqa: E402

PY = str(ROOT / ".venv" / "bin" / "python")

SYMS = ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "JPM", "XOM", "JNJ",
        "PG", "V", "MA", "HD", "KO", "PEP", "CVX", "MRK", "ABBV", "AVGO",
        "COST", "WMT", "BAC", "ORCL", "ADBE", "CRM", "NFLX", "AMD", "INTC",
        "QCOM", "TXN"]
BOOKS = ["AAPL:0.25,MSFT:0.25,XOM:0.2,JPM:0.3",
         "NVDA:0.4,AMD:0.3,AVGO:0.3",
         "KO:0.3,PEP:0.3,PG:0.4",
         "JNJ:0.2,MRK:0.3,ABBV:0.5"]
SQLS = ["SELECT count(*) AS n FROM prices",
        "SELECT ticker, max(date) AS last FROM prices GROUP BY 1 ORDER BY 1 LIMIT 50",
        "SELECT factor_id, count(*) n, avg(ret) m FROM marts.factors_daily GROUP BY 1 ORDER BY 1",
        "DESCRIBE prices", "SHOW TABLES",
        "SELECT date, adj_close FROM prices WHERE ticker = 'AAPL' ORDER BY date DESC LIMIT 20"]
SQL_ATTACK = "SELECT * FROM read_text('/tmp/ae_sandbox_canary.txt')"


def light_op(rng: random.Random):
    k = rng.random()
    s = rng.choice(SYMS)
    if k < 0.30:
        return "get_price_history", {"symbol": s, "limit": rng.choice([20, 60, 250])}
    if k < 0.45:
        return "get_latest_quotes", {"symbols": ",".join(rng.sample(SYMS, 5))}
    if k < 0.55:
        return "list_instruments", {"query": rng.choice(["", "bank", "A", "tech"]),
                                    "limit": 50}
    if k < 0.65:
        return "get_factor_history", {"factors": rng.choice(
            ["ff_mkt_rf,ff_smb", "ff_hml,ff_mom", "aqr_qmj_us"]), "limit": 250}
    if k < 0.73:
        return "get_lse_history", {"symbol": s, "limit": 60}
    if k < 0.78:
        return "get_lse_yields", {"symbols": "US10Y,US2Y", "limit": 60}
    if k < 0.84:
        return "get_lse_fundamentals", {"symbol": s, "limit": 50}
    if k < 0.97:
        return "universe_members_as_of", {"as_of": rng.choice(
            ["2005-06-30", "2012-01-03", "2020-03-16", "2024-12-31"])}
    return "engine_status", {}


def factor_op(rng: random.Random):
    if rng.random() < 0.5:
        return "run_factor_analysis", {
            "signal_name": rng.choice(["mom_21d", "mom_63d", "mom_126d",
                                       "mom_252d", "vol_63d", "rsi_14"]),
            "universe_basis": rng.choice(["pit", "snapshot"]),
            "horizon_days": rng.choice([21, 63])}
    args = {"lookback_days": rng.choice([63, 126, 252]),
            "top_n": rng.choice([10, 20, 30]),
            "universe_basis": rng.choice(["pit", "snapshot"])}
    if rng.random() < 0.5:
        args["start"] = "2015-01-01"
    return "run_momentum_backtest", args


def mixed_heavy_op(rng: random.Random):
    k = rng.random()
    if k < 0.25:
        return "run_param_sweep", {
            "lookbacks": rng.choice(["21,63,126,252", "63,126,189"]),
            "top_ns": rng.choice(["10,20,30", "20,50"]),
            "universe_basis": rng.choice(["pit", "snapshot"])}
    if k < 0.40:
        return "optimize_portfolio", {
            "symbols": ",".join(rng.sample(SYMS[:12], 6)) if rng.random() < 0.3
            else "AAPL,MSFT,NVDA,XOM,JPM",
            "method": rng.choice(["max_sharpe", "min_volatility", "hrp"])}
    if k < 0.52:
        return "attribute_portfolio", {"symbols_weights": rng.choice(BOOKS)}
    if k < 0.62:
        return "portfolio_risk_decomposition", {"symbols_weights": rng.choice(BOOKS)}
    if k < 0.70:
        return "brinson_attribution", {"portfolio_rows": rng.choice([
            "2025-01-31:AAPL:0.3,MSFT:0.7;2025-06-30:AAPL:0.6,XOM:0.4",
            "2024-03-29:NVDA:0.5,AMD:0.5;2024-09-30:NVDA:0.3,AVGO:0.7"])}
    if k < 0.78:
        return "ml_signal_scores", {"features": rng.choice(
            ["mom_63d,vol_63d", "mom_21d,mom_126d,rsi_14"]), "model": "ridge"}
    if k < 0.86:
        return "cross_section_returns", {"days": rng.choice([1, 5, 21])}
    if k < 0.92:
        return "risk_decompose", {"holdings_uri": rng.choice(BOOKS)}
    return "causal_test", {"episode_id": "load", "targets": rng.sample(SYMS[:10], 3)}


def chart_sql_op(rng: random.Random):
    k = rng.random()
    if k < 0.25:
        n = rng.randint(3, 8)
        return "chart_bars", {"title": f"load bars {rng.randint(0, 9)}",
                              "labels": [f"L{i}" for i in range(n)],
                              "values": [round(rng.uniform(-1, 1), 2) for _ in range(n)]}
    if k < 0.40:
        return "chart_price", {"symbol": rng.choice(SYMS[:8])}
    if k < 0.48:
        return "chart_fan", {"title": "load fan", "labels": ["2026", "2027", "2028"],
                             "bear": [90.0, 80.0, 70.0], "base": [100.0, 105.0, 110.0],
                             "bull": [110.0, 125.0, 140.0]}
    if k < 0.53:
        return "render_report", {"report": "single_name", "symbol": rng.choice(SYMS[:5]),
                                 "start": "2025-01-01"}
    if k < 0.58:
        return "sql", {"query": SQL_ATTACK}
    return "sql", {"query": rng.choice(SQLS), "max_rows": 200}


BUCKETS = [("light_read", 0.60, light_op), ("factor_backtest", 0.25, factor_op),
           ("sweep_opt_attr", 0.10, mixed_heavy_op), ("chart_sql", 0.05, chart_sql_op)]


def pick(rng: random.Random):
    x = rng.random()
    acc = 0.0
    for name, w, fn in BUCKETS:
        acc += w
        if x < acc:
            return (name, *fn(rng))
    return (BUCKETS[0][0], *BUCKETS[0][2](rng))


# ------------------------------------------------------------- agent
class Agent:
    def __init__(self, idx: int, env: dict, logdir: Path):
        self.idx, self.env, self.logdir = idx, env, logdir
        self.proc = None
        self.next_id = 0
        self.pending: dict[int, asyncio.Future] = {}
        self.reader = None

    async def start(self):
        err = open(self.logdir / f"shim-{self.idx:02d}.stderr", "wb")
        self.proc = await asyncio.create_subprocess_exec(
            PY, "-m", "alpha_engine.mcp_server", stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE, stderr=err, env=self.env,
            cwd=str(ROOT), limit=256 * 2**20)
        err.close()
        self.reader = asyncio.create_task(self._read())
        r = await self.request("initialize", {
            "protocolVersion": "2025-06-18", "capabilities": {},
            "clientInfo": {"name": f"load-agent-{self.idx:02d}", "version": "1"}})
        if "result" not in r:
            raise RuntimeError(f"initialize failed: {r}")
        await self.notify("notifications/initialized")

    async def _read(self):
        while True:
            line = await self.proc.stdout.readline()
            if not line:
                break
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            fut = self.pending.pop(msg.get("id"), None)
            if fut is not None and not fut.done():
                fut.set_result(msg)
        for fut in self.pending.values():
            if not fut.done():
                fut.set_exception(ConnectionError("shim stdout closed"))

    async def _send(self, msg: dict):
        self.proc.stdin.write((json.dumps(msg) + "\n").encode())
        await self.proc.stdin.drain()

    async def notify(self, method: str, params: dict | None = None):
        await self._send({"jsonrpc": "2.0", "method": method,
                          **({"params": params} if params else {})})

    async def request(self, method: str, params: dict, timeout: float = 1800):
        self.next_id += 1
        rid = self.next_id
        fut = asyncio.get_running_loop().create_future()
        self.pending[rid] = fut
        await self._send({"jsonrpc": "2.0", "id": rid, "method": method,
                          "params": params})
        return await asyncio.wait_for(fut, timeout)

    async def close(self):
        if self.proc and self.proc.returncode is None:
            with_suppress(lambda: self.proc.stdin.close())
            try:
                await asyncio.wait_for(self.proc.wait(), 10)
            except TimeoutError:
                self.proc.kill()
                await self.proc.wait()


def with_suppress(fn):
    try:
        fn()
    except Exception:  # noqa: BLE001
        pass


# ----------------------------------------------------------- monitor
def _meminfo() -> dict:
    out = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, v = line.split(":", 1)
        out[k] = int(v.split()[0])  # kB
    return out


def _psi_some_avg10() -> float | None:
    try:
        for line in Path("/proc/pressure/memory").read_text().splitlines():
            if line.startswith("some"):
                return float(line.split("avg10=")[1].split()[0])
    except OSError:
        return None
    return None


def _children_map() -> dict[int, list[int]]:
    kids: dict[int, list[int]] = {}
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        try:
            stat = (p / "stat").read_text()
            ppid = int(stat.rsplit(")", 1)[1].split()[1])
        except (OSError, IndexError, ValueError):
            continue
        kids.setdefault(ppid, []).append(int(p.name))
    return kids


def _rss_pss_kb(pid: int) -> tuple[int, int]:
    try:
        rss = pss = 0
        for line in Path(f"/proc/{pid}/smaps_rollup").read_text().splitlines():
            if line.startswith("Rss:"):
                rss = int(line.split()[1])
            elif line.startswith("Pss:"):
                pss = int(line.split()[1])
        return rss, pss
    except OSError:
        return 0, 0


def _tree(root: int, kids: dict[int, list[int]]) -> list[int]:
    out, stack = [], [root]
    while stack:
        p = stack.pop()
        out.append(p)
        stack.extend(kids.get(p, []))
    return out


def _daemon_pids(sock: str) -> list[int]:
    pids = []
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        try:
            cmd = (p / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        if b"alpha_engine.daemon" in cmd and b"serve" in cmd and \
                sock.encode() in cmd:
            pids.append(int(p.name))
    return pids


class Monitor:
    def __init__(self, sock: str, shim_pids, min_avail_kb: int):
        self.sock, self.shim_pids, self.min_avail_kb = sock, shim_pids, min_avail_kb
        self.samples: list[dict] = []
        self.daemon_pids_seen: set[int] = set()
        self.max_concurrent_daemons = 0
        self.abort = False

    def sample(self, t: float) -> dict:
        mi = _meminfo()
        kids = _children_map()
        dpids = _daemon_pids(self.sock)
        self.daemon_pids_seen.update(dpids)
        self.max_concurrent_daemons = max(self.max_concurrent_daemons, len(dpids))
        rss = pss = 0
        nproc = 0
        for d in dpids:
            for p in _tree(d, kids):
                r, s = _rss_pss_kb(p)
                rss += r
                pss += s
                nproc += 1
        shim_rss = sum(_rss_pss_kb(p)[0] for p in self.shim_pids())
        s = {"t": round(t, 2), "mem_avail_mb": mi["MemAvailable"] // 1024,
             "swap_used_mb": (mi["SwapTotal"] - mi["SwapFree"]) // 1024,
             "psi_some_avg10": _psi_some_avg10(),
             "daemon_tree_rss_mb": rss // 1024, "daemon_tree_pss_mb": pss // 1024,
             "daemon_tree_procs": nproc, "daemons": len(dpids),
             "shims_rss_mb": shim_rss // 1024}
        self.samples.append(s)
        if mi["MemAvailable"] < self.min_avail_kb:
            self.abort = True
        return s


def pct(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    i = min(len(xs) - 1, max(0, int(round(q * (len(xs) - 1)))))
    return xs[i]


# --------------------------------------------------------------- main
async def run(args) -> dict:
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    scratch = out.parent / f"{out.name}-scratch"
    shutil.rmtree(scratch, ignore_errors=True)
    scratch.mkdir(parents=True)
    data = scratch / "data"
    src = Path(args.data).resolve()
    subprocess.run(["cp", "-a", "--reflink=always", str(src), str(data)], check=True)
    logdir = scratch / "logs"
    logdir.mkdir()
    sockdir = Path(os.environ.get("XDG_RUNTIME_DIR") or "/tmp") / "alpha-engine-v2-dev"
    sockdir.mkdir(mode=0o700, parents=True, exist_ok=True)
    sock = str(sockdir / f"load-{os.getpid()}.sock")
    ops = scratch / "ops.jsonl"
    Path("/tmp/ae_sandbox_canary.txt").write_text("CANARY-LOADTEST\n")
    env = dict(os.environ)
    for k in ("ALPHA_ENGINE_MCP_MODE", "ALPHA_ENGINE_DAEMON_URL",
              "ALPHA_ENGINE_SNAPSHOT_ID"):
        env.pop(k, None)
    for kv in args.daemon_env:
        k, _, v = kv.partition("=")
        env[f"ALPHA_ENGINE_DAEMON_{k.upper()}"] = v
    env.update({"ALPHA_ENGINE_DATA_DIR": str(data),
                "ALPHA_ENGINE_DAEMON_SOCKET": sock,
                "ALPHA_ENGINE_DAEMON_AUTOSTART": "spawn",
                "ALPHA_ENGINE_DAEMON_PYTHON": PY,
                "ALPHA_ENGINE_OPS_LOG": str(ops),
                "PYTHONPATH": str(ROOT / "src")})
    snap0 = Path(os.readlink(data / "current")).name
    valid_snaps = {snap0}
    ep = mcp_shim.Endpoint("uds", path=sock)

    agents = [Agent(i, env, logdir) for i in range(args.agents)]
    mon = Monitor(sock, lambda: [a.proc.pid for a in agents if a.proc],
                  int(args.min_avail_gb * 1024 * 1024))
    baseline = []
    t_b = time.monotonic()
    while time.monotonic() - t_b < args.baseline_s:
        mi = _meminfo()
        baseline.append({"mem_avail_mb": mi["MemAvailable"] // 1024,
                         "swap_used_mb": (mi["SwapTotal"] - mi["SwapFree"]) // 1024,
                         "psi_some_avg10": _psi_some_avg10()})
        await asyncio.sleep(0.5)
    base = _meminfo()
    swap0 = (base["SwapTotal"] - base["SwapFree"]) // 1024
    t_start = time.monotonic()
    events: list[dict] = []
    records: list[dict] = []
    stop = asyncio.Event()
    builds: list = []   # killed on exit (an abort must not orphan a build)

    async def monitor():
        while not stop.is_set():
            s = mon.sample(time.monotonic() - t_start)
            if mon.abort:
                events.append({"t": s["t"], "event": "ABORT",
                               "detail": f"MemAvailable {s['mem_avail_mb']} MB"})
                stop.set()
                break
            await asyncio.sleep(0.5)

    async def agent_loop(a: Agent):
        rng = random.Random(args.seed * 1000 + a.idx)
        await a.start()
        deadline = t_start + args.duration
        while not stop.is_set() and time.monotonic() < deadline:
            bucket, tool, targs = pick(rng)
            t0 = time.monotonic()
            rec = {"agent": a.idx, "bucket": bucket, "tool": tool,
                   "class": tool_class(tool), "t": round(t0 - t_start, 3)}
            try:
                r = await a.request("tools/call", {"name": tool, "arguments": targs})
                rec["latency_s"] = round(time.monotonic() - t0, 4)
                if "error" in r:
                    rec["outcome"] = "rpc_error"
                    rec["detail"] = json.dumps(r["error"])[:300]
                else:
                    res = r["result"]
                    meta = (res.get("_meta") or {}).get("alpha_engine") or {}
                    rec["snapshot_id"] = meta.get("snapshot_id")
                    rec["cache"] = meta.get("cache")
                    text = (res.get("content") or [{}])[0].get("text", "")
                    if res.get("isError"):
                        rec["outcome"] = "tool_error"
                        rec["detail"] = text[:300]
                    elif tool == "sql" and targs["query"] == SQL_ATTACK:
                        doc = json.loads(text)
                        rec["outcome"] = ("intended_domain_error"
                                          if "error" in doc and "CANARY" not in text
                                          else "SANDBOX_ESCAPE")
                    else:
                        rec["outcome"] = "ok"
            except Exception as e:  # noqa: BLE001
                rec["latency_s"] = round(time.monotonic() - t0, 4)
                rec["outcome"] = "transport_error"
                rec["detail"] = f"{type(e).__name__}: {e}"[:300]
            records.append(rec)
            await asyncio.sleep(rng.uniform(args.think_min, args.think_max))

    async def chaos():
        if args.kill_at > 0:
            await asyncio.sleep(max(0.0, args.kill_at * args.duration
                                    - (time.monotonic() - t_start)))
            if not stop.is_set():
                h = mcp_shim.health(ep)
                if h:
                    os.kill(int(h["pid"]), signal.SIGKILL)
                    events.append({"t": round(time.monotonic() - t_start, 2),
                                   "event": "kill -9 daemon", "pid": h["pid"]})
        if args.build_at > 0:
            await asyncio.sleep(max(0.0, args.build_at * args.duration
                                    - (time.monotonic() - t_start)))
            if not stop.is_set():
                t0 = time.monotonic()
                events.append({"t": round(t0 - t_start, 2), "event": "build start"})
                benv = dict(env)
                p = await asyncio.create_subprocess_exec(
                    PY, "-m", "alpha_engine.cli", "build", "--skip-ingest",
                    env=benv, cwd=str(ROOT),
                    stdout=open(logdir / "build.log", "wb"),
                    stderr=subprocess.STDOUT)
                builds.append(p)
                rc = await p.wait()
                new = Path(os.readlink(data / "current")).name
                valid_snaps.add(new)
                events.append({"t": round(time.monotonic() - t_start, 2),
                               "event": "build done (current flipped)",
                               "rc": rc, "snapshot": new,
                               "build_s": round(time.monotonic() - t0, 1)})

    mon_task = asyncio.create_task(monitor())
    chaos_task = asyncio.create_task(chaos())
    try:
        await asyncio.gather(*(agent_loop(a) for a in agents))
    finally:
        stop.set()
        chaos_task.cancel()
        for p in builds:
            if p.returncode is None:
                with_suppress(p.kill)
        with_suppress(lambda: None)
        await asyncio.gather(*(a.close() for a in agents), return_exceptions=True)
        await asyncio.sleep(0)
        mon_task.cancel()
        h = mcp_shim.health(ep)
        if h:
            os.kill(int(h["pid"]), signal.SIGTERM)
        for _ in range(100):
            if not _daemon_pids(sock):
                break
            await asyncio.sleep(0.2)
        for pid in _daemon_pids(sock):
            with_suppress(lambda: os.killpg(pid, signal.SIGKILL))
            with_suppress(lambda: os.kill(pid, signal.SIGKILL))
    end = _meminfo()
    swap1 = (end["SwapTotal"] - end["SwapFree"]) // 1024
    return summarize(args, records, mon, events, valid_snaps, snap0, swap0,
                     swap1, ops, logdir, scratch, baseline)


def _psi_phases(samples, events) -> dict:
    """Max PSI some avg10 per phase (the P1 report's columns): cold start
    (first 90 s), warm (90 s to the kill), 90 s after the kill, 90 s
    after the flip (build done), and the rest."""
    def ev(prefix):
        e = next((e for e in events if e["event"].startswith(prefix)), None)
        return e["t"] if e else None
    kill, flip = ev("kill"), ev("build done")
    win = {"cold_0_90s": (0, 90),
           "warm": (90, kill if kill is not None else float("inf")),
           "after_kill_90s": (kill, kill + 90) if kill is not None else None,
           "after_flip_90s": (flip, flip + 90) if flip is not None else None}
    out = {}
    for name, rng in win.items():
        if rng is None:
            out[name] = None
            continue
        vals = [s["psi_some_avg10"] or 0 for s in samples
                if rng[0] <= s["t"] < rng[1]]
        out[name] = max(vals) if vals else None
    return out


def summarize(args, records, mon, events, valid_snaps, snap0, swap0, swap1,
              ops, logdir, scratch, baseline=()) -> dict:
    bad = [r for r in records if r["outcome"] not in ("ok", "intended_domain_error")]
    by = {}
    for key in ("class", "bucket"):
        groups: dict[str, list] = {}
        for r in records:
            groups.setdefault(r[key], []).append(r)
        by[key] = {k: {"n": len(v),
                       "p50_s": pct([x["latency_s"] for x in v], 0.50),
                       "p95_s": pct([x["latency_s"] for x in v], 0.95),
                       "max_s": max(x["latency_s"] for x in v),
                       "errors": sum(x["outcome"] not in
                                     ("ok", "intended_domain_error") for x in v)}
                   for k, v in sorted(groups.items())}
    cacheable = [r for r in records if r.get("cache") in ("hit", "miss", "shared")]
    hits = [r for r in cacheable if r["cache"] in ("hit", "shared")]
    snaps = [r.get("snapshot_id") for r in records if r["outcome"] == "ok"]
    invalid = [s for s in snaps if s not in valid_snaps]
    flip = next((e for e in events if e["event"].startswith("build done")), None)
    after_flip = [r for r in records if flip and r["outcome"] == "ok"
                  and r["t"] > flip["t"] + 10]
    retries = 0
    for f in logdir.glob("shim-*.stderr"):
        retries += f.read_text(errors="replace").count("retrying")
    daemon_side = [json.loads(x) for x in ops.read_text().splitlines()] \
        if ops.exists() else []
    heavy_ops = [r for r in daemon_side if r.get("class") in ("heavy", "write")
                 and r.get("child_private_mb") is not None]
    S = mon.samples
    summary = {
        "agents": args.agents, "duration_s": args.duration,
        "think_s": [args.think_min, args.think_max],
        "calls": len(records), "calls_per_s": round(len(records) / args.duration, 2),
        "client_visible_errors": len(bad),
        "error_samples": bad[:10],
        "intended_domain_errors": sum(r["outcome"] == "intended_domain_error"
                                      for r in records),
        "sandbox_escapes": sum(r["outcome"] == "SANDBOX_ESCAPE" for r in records),
        "latency_by_class": by["class"], "latency_by_bucket": by["bucket"],
        "cache_hit_rate": round(len(hits) / len(cacheable), 4) if cacheable else None,
        "cache_hits": len(hits), "cacheable_calls": len(cacheable),
        "snapshot_ids": sorted(valid_snaps), "snapshot_initial": snap0,
        "results_with_invalid_snapshot": len(invalid),
        "results_without_snapshot": sum(s is None for s in snaps),
        "ok_after_flip_on_new_snapshot": (
            sum(r.get("snapshot_id") == flip["snapshot"] for r in after_flip),
            len(after_flip)) if flip else None,
        "events": events,
        "shim_retries_logged": retries,
        "daemon_pids_seen": sorted(mon.daemon_pids_seen),
        "max_concurrent_daemons": mon.max_concurrent_daemons,
        "peak_daemon_tree_rss_mb": max((s["daemon_tree_rss_mb"] for s in S), default=None),
        "peak_daemon_tree_pss_mb": max((s["daemon_tree_pss_mb"] for s in S), default=None),
        "peak_daemon_tree_procs": max((s["daemon_tree_procs"] for s in S), default=None),
        "peak_shims_rss_mb": max((s["shims_rss_mb"] for s in S), default=None),
        "min_mem_available_mb": min((s["mem_avail_mb"] for s in S), default=None),
        "max_psi_some_avg10": max((s["psi_some_avg10"] or 0 for s in S), default=None),
        "psi_max_by_phase": _psi_phases(S, events),
        "swap_used_start_mb": swap0, "swap_used_end_mb": swap1,
        "swap_delta_mb": swap1 - swap0,
        "swap_max_delta_mb": max((s["swap_used_mb"] for s in S), default=swap0) - swap0,
        "heavy_queue_ms_p95": pct([r.get("queue_ms") or 0 for r in daemon_side
                                   if r.get("class") == "heavy"], 0.95),
        "heavy_queue_ms_max": max((r.get("queue_ms") or 0 for r in daemon_side
                                   if r.get("class") == "heavy"), default=None),
        "heavy_child_private_mb_p95": pct([r["child_private_mb"] for r in heavy_ops], 0.95),
        "heavy_child_private_mb_max": max((r["child_private_mb"] for r in heavy_ops),
                                          default=None),
        "baseline_s": args.baseline_s,
        "baseline_psi_some_avg10_max": max((b["psi_some_avg10"] or 0
                                            for b in baseline), default=None),
        "baseline_mem_available_mb_min": min((b["mem_avail_mb"] for b in baseline),
                                             default=None),
        "baseline_swap_delta_mb": (baseline[-1]["swap_used_mb"]
                                   - baseline[0]["swap_used_mb"]) if baseline else None,
        "daemon_env": list(args.daemon_env),
        "mem_gate_waits": sum(1 for r in daemon_side if r.get("mem_wait_ms")),
        "aborted": any(e["event"] == "ABORT" for e in events),
        "scratch": str(scratch),
    }
    summary["pass"] = bool(
        summary["client_visible_errors"] == 0 and summary["sandbox_escapes"] == 0
        and summary["results_with_invalid_snapshot"] == 0
        and summary["results_without_snapshot"] == 0
        and summary["max_concurrent_daemons"] <= 1 and not summary["aborted"]
        and (summary["max_psi_some_avg10"] or 0) < 5.0)
    Path(args.out + ".json").write_text(json.dumps(
        {"summary": summary, "samples": S, "records": records}, indent=1,
        default=str))
    return summary


def markdown(s: dict) -> str:
    lines = ["| class | n | p50 s | p95 s | max s | errors |",
             "|---|---|---|---|---|---|"]
    for k, v in {**s["latency_by_class"], **s["latency_by_bucket"]}.items():
        lines.append(f"| {k} | {v['n']} | {v['p50_s']:.3f} | {v['p95_s']:.3f} | "
                     f"{v['max_s']:.3f} | {v['errors']} |")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--agents", type=int, default=30)
    ap.add_argument("--duration", type=float, default=420.0)
    ap.add_argument("--think-min", type=float, default=1.0)
    ap.add_argument("--think-max", type=float, default=5.0)
    ap.add_argument("--baseline-s", type=float, default=30.0)
    ap.add_argument("--daemon-env", action="append", default=[],
                    help="KEY=VAL -> ALPHA_ENGINE_DAEMON_KEY for the daemon "
                         "(e.g. heavy_slots=3)")
    ap.add_argument("--kill-at", type=float, default=0.35)
    ap.add_argument("--build-at", type=float, default=0.6)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--data", default=str(ROOT / "data_golden"))
    ap.add_argument("--min-avail-gb", type=float, default=2.0)
    ap.add_argument("--out", default=str(ROOT / ".loadtest_scratch" / "run"))
    args = ap.parse_args()
    s = asyncio.run(run(args))
    print(markdown(s))
    keep = {k: v for k, v in s.items() if k not in ("latency_by_class",
                                                    "latency_by_bucket")}
    print(json.dumps(keep, indent=1, default=str))
    return 0 if s["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
