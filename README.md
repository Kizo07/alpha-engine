# Alpha Engine (v2)

Research engine for **US equities on public data**, served to many AI agents
at once over MCP. Python 3.13 (one uv env), numpy/numba core, DuckDB + dbt
for relational work, immutable data snapshots, one shared daemon.

Design and phase history: [`ARCHITECTURE_V2_PLAN.md`](ARCHITECTURE_V2_PLAN.md)
(incl. "Status as built"). Operations: [`docs/OPERATIONS.md`](docs/OPERATIONS.md).
Sources: [`docs/SOURCES.md`](docs/SOURCES.md).

## Architecture

```
 sources/*.yaml ──> fetch engine ──> data/{prices,ext,factors,lse,...}   writable source tree
 (declarative)      (rate limits,    data/landing/<source>/              raw answers, deduped
                     retries, budget,
                     guarded writes,
                     block|warn)
                         │
                         ▼  alpha-engine build  (validate specs -> reflink -> raw views
                         │                       -> dbt staging/marts -> panels -> manifest)
 data/snapshots/<id>/  parquet/ (reflinks) · catalog.duckdb · panels/*.npy · manifest.json
 data/current -> snapshots/<id>      atomic flip; a failed build never touches it
                         │  read-only, mmapped, pinned per call
                         ▼
 core/ontology.py + core/registry.py   @op: name, typed request/response, cost class
 ops/{data,research,portfolio,viz,      (light|heavy|write), cacheable, PIT policy,
      spark,admin,meta}.py              profiles (research|spark|admin)
                         │  generates MCP tools, CLI `op` commands, `describe`
                         ▼
 alpha-engined (systemd user service, Unix socket)
   light ops in-process · heavy ops in a fresh fork (forkserver) · write slot 1
   single-flight + result cache keyed by snapshot content · shared kaleido renderer
   ops.jsonl telemetry · graceful SIGTERM (drain, kill workers, remove sockets, exit 0)
                         ▲
 stdio shim  `python -m alpha_engine.mcp_server` (~25 MB, no numpy): every MCP
 client keeps its existing launch config; reconnects and
 retries idempotent calls across daemon restarts; in-process fallback.
```

## Install

```bash
uv sync                                   # .venv (py3.13); SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt if needed
.venv/bin/alpha-engine status
deploy/install.sh --dry-run && deploy/install.sh   # timers + alpha-engined (user units)
```

PNG export needs Chrome/Chromium (kaleido 1): system, flatpak,
`BROWSER_PATH` or `kaleido_get_chrome`.

## Use

```bash
alpha-engine status                         # versions, snapshot, freshness digest
alpha-engine op list [--profile research]   # every registered op
alpha-engine op run_factor_analysis --signal-name mom_126d --universe-basis snapshot
alpha-engine refresh | build [--skip-ingest] # ingest -> new snapshot
alpha-engine ext list | ext refresh --source cftc
alpha-engine daemon status | stop | endpoint
```

MCP: point the agent at `.venv/bin/python -m alpha_engine.mcp_server`
(stdio). `ALPHA_ENGINE_PROFILE=research|spark|admin` limits the tool list
(research: 25 tools, ~3.9k tokens; write ops only in `admin`). Call
`engine_status` first and `describe` for the op/dataset index; `sql` runs
sandboxed read-only SQL over the pinned snapshot.

Library surface used by other projects stays importable: `Portfolio`,
`FactorRegistry`, `run_weighted`, `optimize_skfolio`, `alpha_engine.viz.*`,
`alpha_engine.backtest.metrics` (`tests/test_library_surface.py`).

## Data

* **Snapshots** (`data/snapshots/<UTCts>-<hash>/`): reflinked parquet, the
  DuckDB catalog (raw views + dbt marts), dense float64 panels
  (`adj_close, close, open, high, low, volume` + validity masks) and a
  manifest (code/config/input hashes, coverage, `schema_hash` per dataset).
  Readers pin one snapshot per call; GC keeps the last 7 + 6 month-ends and
  never removes `current` or leased snapshots.
* **Datasets**: `datasets/{raw,staging,mart}/*.yaml` (schema, constraints,
  schema.org/JSON-LD); dbt owns raw -> staging -> marts (`returns_daily`,
  `momentum_scores`, `quotes_latest`, `factors_daily`, `risk_free_*`).
* **Sources** (27 specs, `sources/*.yaml`): price leg yfinance -> Stooq
  (optional LSE vendor leg with your own key, see `LSE_SETUP.md`),
  universe + PIT membership, French/AQR/JKP/global-q/FRED/UST
  factors, thematic factors, CBOE, CFTC, FINRA short interest, EDGAR
  (companyfacts, Form 4, 13F), earnings, FOMC, macro sentiment, Wikipedia
  attention, LSE vendor tables. Severity `block` (prices, universe,
  pit_universe, ff) stops a snapshot publish; `warn` carries the previous
  file forward.
* **Conventions**: naive dates; `ret_1d = adj_close / lag - 1`; labels at
  *t* earn returns from *t+1*; monthly factor rows are month-end dates
  (join by month period, not day equality); PIT reads fail loudly outside
  1996+ coverage and stamp their basis (`sp500-pit`, `snapshot`, ...).

## Extend

| add | steps |
|---|---|
| source | dataset spec `datasets/raw/<x>.yaml` + pure parser (`extdata/`) + `sources/<x>.yaml` (`http`/`yfinance` pipeline or `python` builder) + a scenario under `tests/fixtures/sources/<x>/` (payloads, expected) -> covered by `test_source_parity` |
| op | request model in `core/ontology.py` + `@op("name", request=..., cost="light|heavy", profiles={...}, example={...})` pure function in `ops/<domain>.py` -> MCP tool, CLI `op name`, `describe`, admission, cache and telemetry come for free; `test_op_contract` validates the example |
| factor | an expression string (DSL: `CLOSE/@mavg(CLOSE,1y)-1`, windows `20d/1m/1y`) via `FactorRegistry.define("NAME=EXPR")` or `factor-report --expr`; a new built-in signal goes into `factor_lab.BUILTIN_SIGNALS` |
| mart | dbt model in `dbt_alpha/models/` + its spec under `datasets/mart/` |

## Operate

* `alpha-engine-daily.timer` (18:00): one ordered pipeline (LSE legs if a key is set ->
  factors -> `build`), contract `data/reports/status/latest_refresh.json`
  written on success, failure and skip. `alpha-engine-ext-weekly.timer`
  (Sat 06:00): every non-LSE ext source, then `build --skip-ingest`.
* `alpha-engined.service`: `MemoryHigh=6G`/`MemoryMax=7G`, heavy slots from
  `daemon.memory_budget_gb`, `KillMode=mixed` + graceful stop.
* Landing zone, replay (`ALPHA_ENGINE_FETCH_REPLAY`), budgets, LSE
  behaviour, backups (`scripts/prune_backups.sh`): `docs/OPERATIONS.md`.

## Test

```bash
.venv/bin/python -m pytest -m "not network and not golden" -q   # offline suite (incl. localdata)
.venv/bin/python -m pytest -m golden -q                         # golden corpus, in-process
GOLDEN_VIA=daemon .venv/bin/python -m pytest -m golden -q       # same corpus through shim + daemon
```

Integration-first: the golden corpus (160 MCP/CLI cases on a frozen
`data_golden` store, frozen clock, signed intended-diff register
`tests/golden/INTENDED_DIFFS.yaml`; the corpus itself is recorded locally
from your own store with `tests/golden/record.py` and is not shipped), the op contract, source parity on
recorded vendor payloads with a network-cut replay, snapshot invariants,
purity (no I/O in `core/`), daemon end to end. Markers: `network` (opt-in,
isolated from `data/`), `localdata` (reads the local store), `golden`.
Unmarked tests cannot reach the network (`tests/conftest.py` guard).

## Caveats

* The current-constituent universe carries survivorship bias; use the PIT
  basis (1996+) for historical work.
* The LSE price leg covers <= 5 names on most days before 2003-09. Its
  isolated bad prints (one-day closes <= 10 % of both neighbours that revert,
  9 rows 2007-2010, e.g. 0.01) are dropped in the raw `prices` view
  (`datasets/raw/prices.yaml` `origin.bad_prints`), so dbt staging, panels
  and every reader agree; ~20 other one-day artefacts (spike-ups, unadjusted
  splits/spin-offs) remain (see `tests/test_factors_reconciliation.py`).
* JKP factors are CC BY-NC.

## Configuration

* `ALPHA_ENGINE_SEC_USER_AGENT`: SEC EDGAR requires a User-Agent naming you
  and a contact email (e.g. `alpha_engine research you@example.org`); set it
  before running the EDGAR sources.
* `LSE_API_KEY` (or `LSE_API_KEY_FILE`): optional London Strategic Edge key.
  Without it the LSE legs are skipped and prices come from Yahoo.
* `ALPHA_ENGINE_DATA_DIR`: alternative data root (default `data/`).

## Data licensing

No market data ships with this repo; every source is fetched by you, into
your local `data/` (git-ignored), under that provider's terms. Notably:
Yahoo Finance (via `yfinance`) and Cboe data are for personal use and may
not be redistributed; London Strategic Edge data is governed by its API
terms; JKP factors are CC BY-NC; Kenneth French, AQR, global-q, FRED, SEC
EDGAR, CFTC and FINRA data come with their own attribution requirements.
Test fixtures contain only synthetic data or small samples from free public
sources.

## License

MIT (see [`LICENSE`](LICENSE)).
