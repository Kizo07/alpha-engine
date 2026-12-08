> **Historical (superseded by v2).** Kept for reference only; the current design is [README.md](README.md) and [ARCHITECTURE_V2_PLAN.md](ARCHITECTURE_V2_PLAN.md).

# Alpha Engine — Enhancements Plan

Date: 2026-08-14 · Status after the 2026-08-14 bug-fix pass (see git history):
17/17 tests pass, repo pushed to github.com/Kizo07/alpha-engine.

## v0.5 update (2026-08-23) — research toolkit + hardware tuning

Full single-factor research workflow ported in (panel-based, pandas 3
compatible), plus hardware-aware performance work. All offline tests pass
(86 total).

### New: factor research toolkit (`src/alpha_engine/factors/`)
- `prep.py` — forward returns (look-ahead-safe), winsorize, z/rank norm,
  group (sector) neutralization, per-date OLS regression neutralization
  with HC0 t-stats, rolling beta vs equal-weight universe, idiosyncratic vol.
- `ic.py` — Spearman/Pearson IC series, ICIR/t-stat/hit rate, IC decay by
  horizon, month-of-year seasonality.
- `quantiles.py` — quantile-basket backtests: bins assigned on rebalance
  dates only and HELD until the next rebalance; per-bin + long-short
  daily returns/wealth/metrics, one-way turnover, coverage; fee drag;
  timing rule labels@t earn from t+1 (test-enforced).
- `expressions.py` — custom-factor DSL with whitelisted AST evaluator:
  arithmetic/comparisons/`ifelse/nvl/isnull`, `.shift/.diff/.pct_change`,
  trailing-window funcs `@mavg @msum @mhigh @mlow @mstd @mkurt @mskew
  @mcount @mexpavg @mgrowth @mzscore @mslope @m2slope`, windows
  `20d/2w/1m/1q/1y`; `FactorRegistry` YAML persistence.
- `ml.py` — walk-forward ridge/OLS/RF composite scores with
  label-overlap leakage guards; rank-blend combiner.

### New modules
- `risk_model.py` — cross-sectional regressions → factor return time
  series → EWMA/Newey-West factor covariance (PSD-projected) → specific
  risk → portfolio common/specific vol decomposition.
- `attribution.py` — multi-period Brinson-Fachler (within-sector
  normalized returns; identity vs active return holds exactly) and
  factor attribution via time-series regression on marts factors.
- `portfolio.py` — weight-schedule tracker: long-format parquet
  persistence + params JSON, buy-and-hold drift daily returns,
  one-way turnover, summary vs equal-weight benchmark.
- `factor_lab.py` — store→research glue (price panels, built-in signals,
  expression resolution, compact tearsheet summaries).

### Upgraded
- `optimize.py` — Black-Litterman (Idzorek view confidences) + MVO with
  max-weight caps and sector-ceiling constraints.
- MCP server: `run_factor_analysis`, `run_param_sweep`,
  `attribute_portfolio` tools; `optimize_portfolio` gains
  black_litterman/max_weight.
- CLI: `factor-report`, `sweep`, `attribute` subcommands.

### Performance (hardware-fit)
- `perf.py` — one-shot hardware profile (cores/RAM/GPU); DuckDB pragma
  tuning (memory_limit ≈ 35% of available RAM, threads, unordered scans)
  applied to every read connection; BLAS/OpenMP env defaults; optional
  float32 panel helper.
- `backtest/kernels.py` — numba-compiled momentum grid sweep
  (`njit(parallel=True)`, cached); identical-accounting CUDA variant used
  automatically when a GPU is present (float32 screening grade; verified
  bit-comparable Sharpe vs CPU on local data). CPU kernel validated to
  match an independent pandas reference within 30bp CAGR.

### Gotchas discovered (pandas 3 / numba)
- pandas 3 removed `DataFrame.groupby(axis=1)`; flex-arithmetic with
  Series needs explicit `axis=`; comparison ops don't broadcast Series
  without it; `nlargest` now RETURNS NaN entries (must dropna before
  top-k selection or you trade garbage rows); `clip(lower=Series)` no
  longer broadcasts as before — use numpy.
- numba CUDA target rejects builtin `max()`; `cuda.local.array` wants
  tuple shapes; module-level int constants are fine as constexpr.

## Original phases (2026-08-14)

## Goals

1. Make the project installable and CI-verifiable (not just runnable on this machine).
2. Richer analytics output with zero extra dependencies.
3. Better operational robustness (logging, CLI, test isolation).

---

## Phase 1 — Packaging & CI (execute now)

### 1.1 `pyproject.toml`
- PEP 621 metadata, setuptools backend, `pip install -e .` support.
- Dependencies mirror `requirements.txt`; console script `alpha-engine` for the CLI (1.3).

### 1.2 Test isolation: network vs offline
- `pytest.ini` options inside `pyproject.toml`: marker `network`.
- Mark all tests that hit Wikipedia/Yahoo/Stooq with `@pytest.mark.network`.
- Default run stays `pytest tests/` (local data already ingested);
  CI uses `-m "not network"`.

### 1.3 CLI entry point
- `src/alpha_engine/cli.py` with subcommands:
  - `alpha-engine status` → engine status summary
  - `alpha-engine refresh [--symbols A,B]` → universe + ingest refresh
  - `alpha-engine demo` → run momentum demo
- Registered as a console script in `pyproject.toml`.

### 1.4 GitHub Actions CI
- `.github/workflows/ci.yml`: Python 3.12, `pip install -e .[dev]`, `pytest -m "not network"`.
- Runs on every push/PR.

## Phase 2 — Analytics enhancements (execute now)

### 2.1 Extended performance metrics
- Add to `performance_report`: `calmar` (CAGR / |maxDD|), `win_rate`,
  `best_day`, `worst_day`, `n_months` (approx).
- Keep all existing keys backward compatible.

### 2.2 Benchmark inside the momentum backtest
- `run_cross_sectional_momentum` additionally computes an equal-weight
  universe benchmark over the same window and returns it as
  `metrics["equal_weight_benchmark"]` (total_return, cagr, sharpe, max_drawdown).

### 2.3 New indicators
- `sma`, `ema`, `rsi` (Wilder), `zscore` cross-sectional helper in
  `indicators.py`, plus unit tests on deterministic inputs.

## Phase 3 — Robustness (execute now)

### 3.1 Logging
- `logging` module (module-level loggers, INFO level) in `ingest.py`:
  log failed downloads, stooq fallbacks, per-run ingest summary.
  No more fully silent `except:` blocks without a log line.

### 3.2 README updates
- Document pip install, CLI, CI badge, test markers, new metrics.

## Phase 4 — Future work (documented, intentionally not executed now)

- **Point-in-time universe**: survivorship-bias-free constituents history
  (Wikipedia revision history or paid source) — biggest research-accuracy win.
- **SEC EDGAR fundamentals ingest** (company facts API) → value factors
  (as new raw specs + staging models, per DATASETS_DBT_PLAN.md).
- **Full liquid US universe** (~8k tickers) beyond S&P500.
- **Walk-forward optimizer sweeps** in vectorbt; parameter grid CLI.
- **riskfolio-lib** wrappers alongside PyPortfolioOpt/skfolio.
- **Intraday data** for S&P500 (budget allowing).
- **Signal cache** materialized in DuckDB for agent-fast queries
  (momentum_scores mart is the first step; see DATASETS_DBT_PLAN.md §12).

> v0.3 update: the spec-driven datasets + dbt layer landed — see
> `DATASETS_DBT_PLAN.md` (independently reviewed, approve-with-changes,
> all critical/important findings addressed). The signal-cache item above is
> now partially delivered via `marts.momentum_scores`.

---

## Execution checklist

- [x] 1.1 pyproject.toml
- [x] 1.2 network/offline test markers
- [x] 1.3 CLI entry point
- [x] 1.4 GitHub Actions CI
- [x] 2.1 extended metrics
- [x] 2.2 benchmark in momentum backtest
- [x] 2.3 new indicators + tests
- [x] 3.1 logging in ingest
- [x] 3.2 README updates
- [x] full test suite green, commit & push
