> **Historical (superseded by v2).** Kept for reference only; the current design is [README.md](README.md) and [ARCHITECTURE_V2_PLAN.md](ARCHITECTURE_V2_PLAN.md).

# Alpha Engine — End-to-End Plan

Goal: an end-to-end alpha engine usable by any AI agent, based on **public/free data sources**, for **US public equities only**.

## 1. Research findings

### 1.1 Backtesters (open source)

| Framework | Type | Why (not) |
|---|---|---|
| **vectorbt** (free 0.25.x) | vectorized, NumPy/Numba | ✅ Primary. Extremely fast signal→portfolio backtests, parametric sweeps; agent-friendly |
| **backtesting.py** | event-driven, simple | ✅ Secondary. Readable strategy classes, commissions/slippage built in |
| **bt** (pmorissette) | portfolio/rebalancing-level | ✅ Secondary. Best for multi-asset weight-based strategies |
| zipline-reloaded | event-driven pipeline | ⚠️ Heavy (bundles/ingest infra); skip for v1 |
| NautilusTrader | production event-driven | ⚠️ Overkill for v1 research loop; revisit later |
| Backtrader | event-driven | ⚠️ Legacy/maintenance mode; skip |

Decision: **vectorbt + backtesting.py + bt** as the backtest layer.

### 1.2 Public data sources (US equities)

| Source | Cost | Key needed | Coverage | Role |
|---|---|---|---|---|
| **yfinance** (Yahoo) | free | no | full EOD OHLCV + splits/divs since IPO | ✅ Primary EOD |
| **Stooq** | free (personal) | no | daily bars CSV | ✅ Fallback |
| **Wikipedia S&P500 page** | free | no | current constituents | ✅ Universe |
| Polygon.io free tier | free | yes (5y EOD) | EOD | optional |
| Alpha Vantage | free 25 req/day | yes | EOD/fundamentals | optional |
| Tiingo | free tier | yes | EOD + fundamentals | optional |
| SEC EDGAR company facts | free | no | fundamentals | future phase |
| Nasdaq Data Link | mixed | yes | datasets | future phase |

Decision: **yfinance primary → Stooq fallback → Wikipedia constituents**. No API keys required for v1.

### 1.3 Portfolio optimizers (open source)

- **PyPortfolioOpt** — MVO, Black-Litterman, HRP, shrinkage (cvxpy under the hood) ✅
- **skfolio** — scikit-learn-style, modern estimators, cross-validation ✅
- **Riskfolio-Lib** — widest model coverage (also cvxpy) ✅

### 1.4 Storage design (50 GB budget)

- **Parquet (zstd) per ticker** under `data/` — one file per symbol, columnar, instant partial loads.
- **DuckDB catalog** for cross-sectional queries, returns matrices, signal cache.
- Budget math (well under 50 GB):
  - ~8,000 liquid/tradable US tickers × ~30y daily OHLCV ≈ **2–4 GB**
  - splits/dividends/metadata ≈ **<0.5 GB**
  - fundamentals (later) ≈ **1–2 GB**
  - intraday (optional, S&P500 only) ≈ **5–10 GB**

## 2. Architecture

```
alpha_engine/
├── PLAN.md
├── README.md
├── config.yaml            # storage paths, universe settings, budget guardrails
├── environment.yml        # conda env spec
├── data/                  # local store (parquet + duckdb) — 50GB budget
│   ├── prices/{SYM}.parquet
│   ├── catalog.db         # duckdb catalog
│   └── meta/universe.parquet
├── src/alpha_engine/
│   ├── config.py          # config loader
│   ├── universe.py        # S&P500 → expandable to all liquid US equities
│   ├── ingest.py          # yfinance/Stooq → parquet (incremental, resumable)
│   ├── catalog.py         # duckdb catalog + views (returns, adjusted prices)
│   ├── indicators.py      # momentum, vol, etc. (pandas/numba)
│   ├── backtest/
│   │   ├── vectorbt_runner.py
│   │   ├── backtesting_runner.py
│   │   └── metrics.py     # Sharpe, drawdown, turnover, CAGR
│   └── optimize.py        # PyPortfolioOpt / skfolio wrappers
├── src/alpha_engine/mcp_server.py   # MCP server (stdio) for any agent
├── scripts/
│   ├── build_universe.py
│   ├── ingest_all.py
│   └── demo_momentum.py
└── tests/
    └── test_smoke.py
```

## 3. Implementation steps

1. **Conda env** `alpha_engine` (python 3.12): vectorbt, backtesting, bt, yfinance, pandas, pyarrow, duckdb, pyportfolioopt, skfolio, riskfolio-lib, cvxpy, fastmcp/mcp, pytest.
2. **Universe pipeline**: scrape S&P500 constituents (Wikipedia) → universe parquet with liquid/tradable flags. Later phases extend to full US liquid universe (e.g. all NYSE/NASDAQ >$5 price, >100k ADV).
3. **Ingest pipeline**: pull full adjusted EOD history per ticker (yfinance, Stooq fallback), write per-ticker parquet, incremental daily update, resume on failure, size guardrails (50GB cap check).
4. **Catalog**: DuckDB views over parquet for agent queries (prices, returns, latest quotes, ticker search).
5. **Backtest layer**: vectorbt runner (signals in, full stats out), backtesting.py runner (strategy classes), shared metrics module.
6. **Optimizer layer**: wrappers around PyPortfolioOpt / skfolio (MVO, HRP, equal weight benchmarks).
7. **MCP server** `alpha_engine` (stdio): tools = `list_instruments`, `get_price_history`, `get_latest_quotes`, `run_momentum_backtest`, `optimize_portfolio`, `refresh_data`, `engine_status`. Register in your MCP client config so any agent can use it.
8. **E2E test**: simple momentum strategy (e.g. top-N 3/6/12-month momentum, monthly rebalance) over S&P500, verify results + report Sharpe/drawdown/turnover.

## 4. Verification

- `pytest tests/` — smoke tests (universe build, ingest sample, backtest run, MCP tool calls).
- `python scripts/demo_momentum.py` — prints full backtest report.
- MCP tool invocation from an agent session.

## 5. Implementation status (session 2026-08-13)

- ✅ Conda env `alpha_engine` (python 3.12) at /opt/anaconda/envs/alpha_engine; all deps installed.
- ✅ S&P500 universe (Wikipedia, 503 tickers) + full EOD history ingested: 164 MB parquet + duckdb catalog (0.17 GB used of 50 GB budget).
- ✅ Backtest layer (vectorbt cross-sectional momentum + weighted runner, backtesting.py SMA runner) + metrics.
- ✅ Optimizer layer (PyPortfolioOpt MVO, skfolio HRP & max-Sharpe, equal-weight benchmark).
- ✅ MCP server `alpha_engine` registered with an MCP client (stdio).
- ✅ E2E test: 126d/20-name monthly momentum on S&P500, 2010→2026: CAGR 53.4%, Sharpe 1.11, maxDD -49% (equal-weight bench: CAGR 17.5%, Sharpe 1.04). 12/12 tests pass.
- Deviations from plan: HRP moved from pypfopt→skfolio (scipy 1.15 incompatibility); fastmcp package used instead of `mcp.server.fastmcp` (MCP SDK 2.x moved it out).
- Next steps: survivorship-bias-free history (point-in-time constituents), fundamentals (SEC EDGAR), full liquid-US universe (~8k tickers), intraday for S&P500.
