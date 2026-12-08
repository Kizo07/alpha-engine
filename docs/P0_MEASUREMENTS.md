# P0 measurements (engine part)

Measured 2026-11-17 on a dev workstation (24 logical cores, 15 GB RAM, one NVIDIA GPU),
uv env (`.venv`, py3.13, plotly 5.24 / kaleido 0.2.1), against a reflink
clone of the frozen golden store (`data_golden`).

* **Before** = HEAD `a4efbb0` (checked out with
  `git worktree add --detach /tmp/ae_before a4efbb0`, run via `PYTHONPATH`).
* **After** = this P0 change set.
* Harness: `scripts/measure_p0.py --src <src> --data <store clone>`. Every
  scenario runs in a fresh interpreter (one at a time) and calls the tool
  through the FastMCP in-memory client; peak RSS is the process
  `ru_maxrss`, CUDA context = the process shows up in
  `nvidia-smi --query-compute-apps`.

## Results

| scenario | import s (warm) | RSS after import | call s | peak RSS | CUDA ctx |
|---|---|---|---|---|---|
| `import alpha_engine.mcp_server` | 1.5–3.0 → **0.55–0.75** | 436 → **207 MB** | – | 432 → **205 MB** | no → no |
| `get_price_history(AAPL)` | | | 0.51 → 0.10 | 723 → **254 MB** | **194 MiB → none** |
| `chart_bars` (one PNG export) | | | 0.70 → 0.70 | 535 → **269 MB** | no → no |
| `run_factor_analysis()` (no signal) | | | 3.67 → 0.03 | 2357 → **209 MB** | 194 MiB → none |
| `run_factor_analysis(mom_126d)` PIT, default start | | | 3.68 (PIT error) → 2.75 (result) | 2337 → **855 MB** | 194 MiB → none |
| `run_factor_analysis(mom_126d, snapshot)` | | | 3.67 → 2.77 | 1931 → **1081 MB** | 194 MiB → none |
| `run_momentum_backtest()` PIT, default start | | | 0.93 (PIT error) → 1.31 (result) | 1421 → **996 MB** | 194 MiB → none |
| `run_momentum_backtest(snapshot, 2015)` | | | 3.14 → 0.65 | 1183 → **721 MB** | 194 MiB → none |
| `run_param_sweep` 400 combos, snapshot | | | 2.34 (CUDA) → 1.68 (CPU) | 1382 → **805 MB** | **1756 MiB → none** |
| `run_param_sweep` 400 combos, PIT default | | | 0.96 (PIT error) → 1.85 (result) | 1405 → **858 MB** | 194 MiB → none |

"Before" PIT-default rows returned the F5 "PIT unavailable" error after
loading the full panel, so their peaks are comparable loads but their
times are not comparable work.

Heavy modules loaded by the import: before `backtesting, cvxpy, numba,
plotly, pypfopt, scipy, sklearn, vectorbt, yfinance`; after none of them
(they load inside the tools that need them).

### Target check: heavy-call peak < 1 GB

Met for every measured call except the **snapshot-basis factor analysis
over the full 1980–2026 history: 1.08 GB** (was 1.93 GB). Its cost is the
DuckDB→Arrow result plus two dense 11.8k×517 pivots and the quantile /
IC intermediates; the remaining lever is the P1 mmapped panel store
(no per-call pivot). PIT default momentum backtest is at 0.996 GB, just
under the line.

## Where the savings come from

| change | effect |
|---|---|
| F14: no GPU probe on the read path (`tune_duckdb_connection` no longer calls `hardware_profile()`→`gpu_available()`) | −~300 MB RSS and −194 MiB VRAM in every process that reads data |
| Lazy heavy imports (viz/plotly, optimize/cvxpy/PyPortfolioOpt/skfolio, sklearn, yfinance, vectorbt, backtesting, numba kernels) | import 436 → 207 MB, ~1.6 s → ~0.6 s |
| F17 engine on numba (vectorbt `Portfolio` no longer built) | momentum backtest 3.1 s → 0.65 s, −460 MB |
| Factor tools load only the panels the signal needs (`load_price_panels(fields=...)`; built-ins need CLOSE + ADJ_CLOSE instead of six pivots) | factor analysis −850 MB |
| F15 caps: DuckDB `threads=4`, `memory_limit=1.5GB` per connection; BLAS/OpenMP/numba/polars pools 4; RF `n_jobs=4` (config `performance:`, env overrides) | bounded per-process pools (was 24 threads and ~3.3 GB DuckDB limit per connection) |
| Sweep on CPU by default | 400 combos: kernel 0.22 s CPU vs 0.9 s CUDA (1.9 s on first call incl. JIT); no 1.7 GB CUDA context |

## PNG export (F11)

`viz.save_figure` starts kaleido's persistent sync server once per process
when kaleido>=1 is installed, and serialises exports with a process-wide
lock (the sync server multiplexes one task/return queue); kaleido 0.2.x
keeps its own in-process server. Measured with `viz.save_figure`:

| env | first export | next exports | 16 concurrent exports (8 threads) |
|---|---|---|---|
| uv: plotly 5.24 / kaleido 0.2.1 | 0.57 s | 0.04–0.05 s | 0.77 s, 16 distinct files |
| conda: plotly 6.9 / kaleido 1.4 | 2.0 s (server start) | 0.12–0.13 s (was 1.7–1.85 s each) | 1.48 s, 16 distinct files |

Files are written to a private temp name and renamed into place; MCP chart
tools and `render_report(png_dir=...)` name PNGs `<stem>-<content hash>.png`
and default HTML reports `<stem>_<timestamp>_<content hash>.html` (F18).

## F17 reference (engine agreement)

Momentum 126/20, snapshot basis, 2015-01-01..2026-11-13, 5 bps, frozen
store:

| engine | CAGR | Sharpe | MaxDD | total return |
|---|---|---|---|---|
| `run_cross_sectional_momentum` (MCP `run_momentum_backtest`) | 37.4935 % | 1.20163 | −36.883 % | 44.185× |
| `kernels.run_sweep` (CPU) | 37.4935 % | 1.20163 | −36.883 % | – |
| `run_weighted(prices, runner weights)` | 37.4935 % | 1.20163 | −36.883 % | 44.185× |
| F17 doc "Hand B" reference | 37.49 % | 1.20 | −36.9 % | 44.2× |

Runner vs CPU kernel agree to ~1e-15 on every metric; the CUDA path
(float32 inputs, float64 accumulation) differs by ≤5e-4 relative on the
400-combo grid.

## P1a follow-up

The snapshot data plane (mmapped panels) brings the full-history
snapshot-basis factor analysis to 830 MB peak and cuts the summed PSS of 4
concurrent panel readers from 2710 MB to 910 MB; see `docs/P1_MEASUREMENTS.md`.

## P3a follow-up (dependency diet, plotly 6 / kaleido 1)

vectorbt, backtesting.py and PyPortfolioOpt removed; plotly 5.24 →
6.9, kaleido 0.2.1 → 1.5.1 (+ pillow pinned explicitly). Lock 204 → 162
packages, `.venv` 2.0 → 1.6 GB. Same harness (`scripts/measure_p0.py`,
now also `import_library`, two `optimize_portfolio` scenarios and the
PSS of descendant processes), fresh reflink clone of `data_golden` per
run; before = `3d1f140` in its own env, after = P3a.

| scenario | before → after |
|---|---|
| `import alpha_engine.mcp_server` | 0.94 → 1.01 s, 165 → 159 MB (noise) |
| `import alpha_engine.{backtest,optimize,viz}` | peak 242 → 239 MB; `pypfopt` no longer loaded |
| `optimize_portfolio` max_sharpe / BL | 0.60 → 0.62 s / 0.38 → 0.39 s; peak 380 → 365 / 365 → 349 MB |
| factor / momentum / sweep scenarios | unchanged within run-to-run noise (±10 %) |
| `chart_bars` (first export, server start) | 0.6–0.85 → 1.1–1.5 s; browser PSS **178 → 430–450 MB** |
| `save_figure` warm / 16 exports on 8 threads | 0.084–0.091 → 0.127–0.135 s / 0.81 → 1.47 s |

kaleido 1 renders in a real headless Chrome (system, flatpak or Chrome
for Testing; `viz.render.chrome_path()`), so a process that has exported a
PNG holds ~430–450 MB of browser PSS (kaleido 0.2.1's bundled renderer:
~180 MB). In the daemon that is one persistent browser for the light chart
tools; a forked heavy `render_report(png_dir=...)` starts its own (exits
with the worker).
