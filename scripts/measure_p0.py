"""P0 measurement harness: import cost and per-call peak RSS of MCP tools.

Each scenario runs in a fresh interpreter (so ``ru_maxrss`` is the peak of
that one call) against a reflink clone of the frozen store:

    .venv/bin/python scripts/measure_p0.py --src src --data .golden_scratch/measure-data
    # baseline code from another checkout (e.g. `git worktree add /tmp/ae_before a4efbb0`)
    .venv/bin/python scripts/measure_p0.py --src /tmp/ae_before/src --data ...

Reports per scenario: wall seconds of the call, RSS after importing
``alpha_engine.mcp_server``, process peak RSS (ru_maxrss), and whether the
process holds a CUDA context (``nvidia-smi --query-compute-apps``).
Run one at a time on small machines; nothing here runs in parallel.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import textwrap

SCENARIOS = {
    "import": None,
    # the library surface other projects import (P3a dependency diet)
    "import_library": ("__import__", ["alpha_engine.backtest",
                                      "alpha_engine.optimize",
                                      "alpha_engine.viz"]),
    "get_price_history": ("get_price_history", {"symbol": "AAPL"}),
    "chart_bars": ("chart_bars", {"title": "Factor betas",
                                  "labels": ["MKT", "SMB", "HML", "MOM"],
                                  "values": [1.05, -0.21, 0.33, 0.12]}),
    "run_factor_analysis_default": ("run_factor_analysis", {}),
    "run_factor_analysis_pit_mom_126d": ("run_factor_analysis",
                                         {"signal_name": "mom_126d"}),
    "run_factor_analysis_snapshot": ("run_factor_analysis",
                                     {"signal_name": "mom_126d",
                                      "universe_basis": "snapshot"}),
    "run_momentum_backtest_default": ("run_momentum_backtest", {}),
    "run_momentum_backtest_snapshot_2015": (
        "run_momentum_backtest", {"universe_basis": "snapshot",
                                  "start": "2015-01-01"}),
    "run_param_sweep_400_snapshot": (
        "run_param_sweep",
        {"lookbacks": ",".join(str(x) for x in range(21, 421, 20)),
         "top_ns": ",".join(str(x) for x in range(5, 105, 5)),
         "universe_basis": "snapshot"}),
    "run_param_sweep_400_default": (
        "run_param_sweep",
        {"lookbacks": ",".join(str(x) for x in range(21, 421, 20)),
         "top_ns": ",".join(str(x) for x in range(5, 105, 5))}),
    "optimize_portfolio_max_sharpe": (
        "optimize_portfolio", {"symbols": "AAPL,MSFT,XOM,JPM,JNJ,PG"}),
    "optimize_portfolio_black_litterman": (
        "optimize_portfolio", {"symbols": "AAPL,MSFT,XOM,JPM,JNJ,PG",
                               "method": "black_litterman",
                               "max_weight": 0.35}),
}

CHILD = textwrap.dedent(r'''
    import json, os, resource, subprocess, sys, time
    def rss_mb():
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**20
    def tree_rss_mb():
        """PSS of every descendant process (e.g. the kaleido browser)."""
        parent = {}
        for d in os.listdir("/proc"):
            if not d.isdigit():
                continue
            try:
                with open(f"/proc/{d}/stat") as f:
                    parent[int(d)] = int(f.read().rsplit(")", 1)[1].split()[1])
            except (OSError, IndexError, ValueError):
                continue
        todo, desc = [os.getpid()], []
        while todo:
            p = todo.pop()
            kids = [c for c, pp in parent.items() if pp == p]
            desc += kids
            todo += kids
        total = 0.0
        for k in desc:
            try:  # PSS: shared renderer pages are not double counted
                with open(f"/proc/{k}/smaps_rollup") as f:
                    total += next(int(l.split()[1]) for l in f
                                  if l.startswith("Pss:")) / 1024
            except (OSError, StopIteration):
                continue
        return total
    def cuda_ctx():
        try:
            out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                                  "--format=csv,noheader"], capture_output=True,
                                 text=True, timeout=20).stdout
        except Exception:
            return None
        for line in out.splitlines():
            pid, _, mem = line.partition(",")
            if pid.strip() == str(os.getpid()):
                return mem.strip()
        return False
    base = rss_mb()
    t0 = time.perf_counter()
    import alpha_engine.mcp_server as ms
    t_imp = time.perf_counter() - t0
    rss_imp = rss_mb()
    heavy = sorted(m for m in ("vectorbt", "plotly", "kaleido", "cvxpy", "pypfopt",
                               "skfolio", "sklearn", "yfinance", "numba", "scipy",
                               "backtesting") if m in sys.modules)
    spec = json.loads(sys.argv[1])
    out = {"import_s": round(t_imp, 3), "rss_base_mb": round(base, 1),
           "rss_after_import_mb": round(rss_imp, 1), "heavy_modules_loaded": heavy}
    if spec and spec[0] == "__import__":
        t1 = time.perf_counter()
        for m in spec[1]:
            __import__(m)
        out["call_s"] = round(time.perf_counter() - t1, 3)
        out["heavy_modules_loaded"] = sorted(
            m for m in ("vectorbt", "plotly", "kaleido", "cvxpy", "pypfopt",
                        "skfolio", "sklearn", "yfinance", "numba", "scipy",
                        "backtesting") if m in sys.modules)
    elif spec:
        import asyncio
        from fastmcp import Client
        tool, args = spec
        async def call():
            async with Client(ms.mcp) as c:
                return await c.call_tool_mcp(name=tool, arguments=args)
        t1 = time.perf_counter()
        res = asyncio.run(call())
        out["call_s"] = round(time.perf_counter() - t1, 3)
        txt = "".join(getattr(c, "text", "") for c in res.content)
        out["is_error"] = bool(res.is_error)
        out["result_head"] = txt[:160].replace("\n", " ")
    out["children_pss_mb"] = round(tree_rss_mb(), 1)
    out["peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    out["rss_end_mb"] = round(rss_mb(), 1)
    out["cuda_context"] = cuda_ctx()
    print("@@" + json.dumps(out))
''')


def run(src: str, data: str, name: str) -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = src
    env["ALPHA_ENGINE_DATA_DIR"] = os.path.abspath(data)
    env["PYTHONWARNINGS"] = "ignore"
    spec = SCENARIOS[name]
    proc = subprocess.run([sys.executable, "-c", CHILD, json.dumps(spec)],
                          env=env, capture_output=True, text=True, timeout=1800)
    for line in proc.stdout.splitlines():
        if line.startswith("@@"):
            return json.loads(line[2:])
    return {"error": proc.stderr[-800:]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--only", action="append", default=[])
    ap.add_argument("--label", default="")
    args = ap.parse_args()
    names = args.only or list(SCENARIOS)
    out = {}
    for n in names:
        out[n] = run(args.src, args.data, n)
        print(n, json.dumps(out[n]), flush=True)
    print("@@ALL " + json.dumps({"label": args.label, "results": out}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
