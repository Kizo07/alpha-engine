# P1a measurements: snapshot data plane

Measured on 2026-11-17 on the dev box (24 logical cores, 15 GB RAM, btrfs),
uv env (`.venv`, py3.13, pandas 3.0.6, polars 1.44, duckdb 1.5.5). All runs
use reflink clones of the frozen golden store, with the same code in both
columns:

* **legacy** = a clone of `data_golden_p0` (no snapshot). Readers take the
  old path: DuckDB, then Arrow, then a polars pivot on every call.
* **snapshot** = a clone of `data_golden` (one frozen snapshot). Readers
  memory-map the panels written at build time.

Harnesses:

* `scripts/measure_p0.py --src src --data <clone>` gives the per-call peak
  RSS. Each scenario runs in a fresh interpreter through the FastMCP
  in-memory client.
* `scripts/measure_p1.py share|build --data <clone>` gives page sharing and
  build cost.

## Peak RSS per call (P0 scenarios)

| scenario | call s legacy -> snapshot | peak RSS legacy -> snapshot |
|---|---|---|
| `import alpha_engine.mcp_server` | – | 203 -> 206 MB |
| `get_price_history(AAPL)` | 0.16 -> 0.13 | 269 -> 270 MB |
| `chart_bars` | 0.89 -> 0.69 | 332 -> 333 MB |
| `run_factor_analysis()` (no signal) | 0.03 -> 0.04 | 218 -> 218 MB |
| `run_factor_analysis(mom_126d)` PIT, default start | 4.35 -> **1.26** | 838 -> **766 MB** |
| `run_factor_analysis(mom_126d, snapshot)` full history | 3.96 -> **1.56** | 929 -> **830 MB** |
| `run_momentum_backtest()` PIT, default start | 1.76 -> **0.54** | 943 -> **789 MB** |
| `run_momentum_backtest(snapshot, 2015)` | 0.64 -> 0.34 | 715 -> **489 MB** |
| `run_param_sweep` 400 combos, snapshot | 1.70 -> 1.10 | 819 -> **554 MB** |
| `run_param_sweep` 400 combos, PIT default | 1.81 -> 1.19 | 866 -> **613 MB** |

Target check: the full-history snapshot-basis factor analysis peaks at
**830 MB**, under the 1 GB target (P0 recorded 1081 MB, and 929 MB on the
legacy path today). Peak RSS also counts the mapped panel pages. Those
pages are file-backed and shared, as the next table shows. What remains
private is the analysis itself: signals, forward returns, quantiles, and
the PIT-masked copies (`universe_mask` writes new frames).

## Four concurrent readers: shared pages

Each of the 4 processes loads `load_price_panels(universe_basis="snapshot")`
over the full history with all six fields (11808 x 517 each), touches
every value, then holds. The figures come from `/proc/<pid>/smaps_rollup`
and are in MB.

| store | Rss (sum) | **Pss (sum)** | Shared_Clean (sum) | Private_Dirty per process |
|---|---|---|---|---|
| legacy (per-process pivots) | 3071 | **2710** | 477 | 571-603 |
| snapshot (mmapped panels) | 2038 | **910** | 1503 | 132-135 |

With snapshots, each process maps about 376 MB as `Shared_Clean`: the six
float64 panels (6 x 48.8 MB) plus the libraries. Pss shows those pages
split 4 ways, and each reader's private memory drops from about 590 MB to
about 133 MB. The total proportional footprint of the 4 readers falls by
2.98x, and the saving grows with every extra reader.

## Read latency (same process, warm)

The panel path compared with the SQL pivot it replaces, over the golden
store:

| read | panel | SQL pivot |
|---|---|---|
| `adj_close_matrix(503 names, full history)` | 0.05 s (first touch 0.37 s) | 0.47-0.69 s |
| `adj_close_matrix(503 names, 2015-2020)` | 0.008 s | 0.12 s |
| `load_price_panels(snapshot, all fields, full)` | 0.03 s | 1.60 s |
| `load_price_panels(pit, all fields, from 1999)` | 0.17 s | 1.85 s |

Parity is exact (`assert_frame_equal(check_exact=True)`, plus index and
column dtypes and frame `attrs`) for 9 matrix cases x 2 fields and 30
panel cases (snapshot and PIT bases, open and closed windows, field
subsets, empty windows, unknown tickers).

## Snapshot build

`alpha-engine build --skip-ingest` on the golden store (517 tickers, 2.55 M
price rows, 572 source files):

| metric | value |
|---|---|
| wall | 10.7-16 s (dbt build ~8 s, panels ~2 s, freshness ~1 s) |
| builder process peak RSS | 1.13 GB (panel writing) |
| dbt child peak RSS | 1.32 GB (runs before the panels, not concurrently) |
| `catalog.duckdb` | 135-145 MB (the accumulated legacy `catalog.db` was 257 MB) |
| `panels/` | 321 MB (6 x 48.8 MB float64 + 7 x 6.1 MB bool masks) |
| `parquet/` (reflinked) | 204 MB apparent, **0.1 MB exclusive** (`btrfs filesystem du`) |
| new disk per snapshot | **~460-480 MB** |

At the default retention (7 recent + 6 month-ends, `max_gb: 15`), steady
state is 6-13 snapshots, about 3-6 GB.

## Design notes (deviations from the brief)

* **Panels are stored forward-filled, with validity masks**, not raw. The
  old factor panels forward-fill inside the requested window, and the
  matrices are raw. Both are now derived exactly from one
  `<field>.npy` (ffill over the full history) plus a `valid_<field>.npy`
  mask. Raw values are `where(valid, ff, NaN)`. For a window, the only
  cells that differ are leading cells carried in from before `start`;
  they are re-blanked per column, and only those columns are copied.
  Full-universe panel reads are therefore zero-copy views. With six raw
  plus six ffilled float64 arrays, a snapshot would need about 590 MB
  instead of 321 MB.
* **The "membership mask" is `present.npy`** (a `(date, ticker)` row
  exists). The old pivots decide columns and rows by row existence, not
  by value. PIT S&P membership still comes from the intervals table at
  read time (`load_membership_panel`), unchanged.
* **Raw views use absolute paths** into the snapshot's own `parquet/`.
  This keeps `data/catalog.db` usable by external tools that open it
  directly. DuckDB's `file_search_path` would make snapshots relocatable,
  but every opener would then have to set it.
* **Frames handed out are views on a cached base frame.** Under pandas 3
  copy-on-write, the first mutation copies; the read-only mmap can never be
  written. The golden corpus and the offline suite found no mutation that
  failed.
