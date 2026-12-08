# alpha_engine operations: scheduled refresh, shared MCP daemon

## Schedule

| Unit (user systemd) | When | Script | Contract |
|---|---|---|---|
| `alpha-engine-daily.timer` -> `.service` | daily 18:00 local, `Persistent=true` | `scripts/daily_refresh.sh` | `data/reports/status/latest_refresh.json` |
| `alpha-engine-ext-weekly.timer` -> `.service` | Saturday 06:00 local, `Persistent=true` | `scripts/ext_refresh.sh` | `data/reports/status/latest_ext_weekly.json` |

`Persistent=true` means a run missed because the machine was off or asleep
fires at the next boot/resume.

The old `alpha-engine-lse` (18:00) + `alpha-engine-daily` (19:00) pair is
retired. The two timers raced for one `flock -n` lock. When the LSE job
overran, the daily job printed "skipping" and exited 0, so the canonical
contract went stale without anyone noticing (F16).

## Ordering: one pipeline

```
daily_refresh.sh
  lock  (flock -w 1800 on /tmp/alpha_engine_refresh.lock)
  1  lse_stocks_daily    ext refresh --source lse_stocks_daily   timeout 25 min
  2  lse_yields_daily    ext refresh --source lse_yields_daily   timeout  5 min
  3  lse_fundamentals    ext refresh --source lse_fundamentals   timeout 25 min
  4  lse_insider         ext refresh --source lse_insider        timeout 10 min
  5  factors_refresh     factors refresh --no-sync-views          timeout 30 min
  6  build               build (prices ingest -> new snapshot)    timeout 40 min
  contract               python -m alpha_engine.refresh_contract  (always)
```

Why a single unit and not two units joined by `After=`? The steps depend on
each other in order (LSE candles feed the price leg of `build`), and they
all write through the same DuckDB writer. One script runs them in a fixed
order, and a single build replaces the old pair (`build --skip-ingest` at
18:00 plus `build` at 19:00). `After=` only orders jobs queued in the same
transaction. It would not stop two separately timed units from overlapping.

When a step fails, the later steps still run. For example, `build` runs on
the previous LSE files, because the LSE writes are guarded. The job exits
with the first non-zero step code.

The weekly ext job takes the same lock and waits up to 1 h for it. Its
sources are everything in `alpha-engine ext list` except `lse_*`, which the
daily job owns. Each source runs as its own step with a 1 h timeout. A final
`build --skip-ingest` step follows.

## Budgets and expected runtime

| Layer | Daily | Weekly ext |
|---|---|---|
| In-code per-source budget (spec `budget_s`; LSE via `ext_data.lse.budget_s`) | stocks 1200 s, yields 120 s, fundamentals 1200 s, insider 300 s | 3300 s per source (exhausted = exit 1, previous file kept for full-refresh sources) |
| Per-step `timeout` (script) | see table above | 1 h per source, build 40 min |
| Whole-job budget (script; later steps get `min(step, remaining)`) | 3 h (`--budget`) | 6 h (`AE_EXT_BUDGET_S`) |
| Lock wait | 30 min (`--lock-wait`) | 1 h (`AE_EXT_LOCK_WAIT_S`) |
| Unit `TimeoutStartSec` (backstop only) | 3 h 15 min | 6 h 15 min |

Expected daily cost, measured 2026-11-17 on a scratch copy (503 tickers):

- **LSE vendor legs:** ~1,100 calls, about 8-10 min. The calls are 505
  candles, 7 yield series, 503 dividends, and a rotating 1/7 of the
  universe for splits, reports and snapshot top-ups (~72 tickers x 3-5
  calls). Insider adds ~8-10 day-slices. Throttle: `max(sleep_s,
  60/calls_per_min)` between every HTTP attempt, 0.35 s by default (about
  170/min, under the 200/min key cap).
- **Factors refresh:** ~1 min.
- **build:** ~1-2 min. The price leg took 7 s and 0.84 GB peak RSS (before
  the change: 20 s and 3.96 GB). `build --skip-ingest` (snapshot build, see
  below) takes 11-16 s; the builder process peaks at 1.13 GB (panel
  writing) and the dbt child at 1.32 GB, one after the other.

A normal day takes about 12-15 min. The unit memory limits are
`MemoryHigh=3G` (throttle), `MemoryMax=4G` (hard) and `MemorySwapMax=1G`.
Check the `memory peak` value in `journalctl --user -u alpha-engine-daily`
after the first few runs.

### Declarative ingest (P4): sources, landing zone, severity

Every fetch step above runs a `sources/<id>.yaml` spec through the one
fetch engine (`alpha_engine.fetch`); the commands, flags, JSON output and
exit codes are unchanged. Reference: `docs/SOURCES.md`.

- **Retry / breaker for every source** (formerly LSE only, see below):
  only 429, 5xx and network errors are retried; 410 kills an endpoint
  and 401/403 every endpoint for the rest of the run; 25 consecutive
  client errors or 5 consecutive retry-exhausted failures do the same.
  Expected misses (a year or article that does not exist) are declared
  `not_found_ok` and cost one call.
- **Landing zone** `data/landing/<source>/<date>/`: every raw answer
  (errors included) with a `manifest.jsonl`; identical payloads are
  stored once (`objects/<sha256>`) and hard-linked. Caps in
  `fetch.landing` (`max_payload_mb` 256, `keep_days` 30,
  `max_source_mb` 2048). Not copied into snapshots. Replay a source
  offline with `ALPHA_ENGINE_FETCH_REPLAY=data/landing`.
- **Per-source status** `data/landing/_status/<source>.json` (outcome
  `fresh|partial|stale|failed|disabled`, calls, dead endpoints, budget)
  and a `sources` section in every `latest_*.json` contract.
- **Severity gate.** `block` sources -- `prices`, `universe`,
  `pit_universe`, `ff` (factors + risk-free) -- stop the snapshot
  publish when their last run in this job ended `stale` or `failed`:
  `build` exits 1 (`block-severity source(s) failed, current snapshot
  kept`), `current` is untouched and the contract shows it. All other
  sources are `warn`: the previous file is carried forward and the
  failure is reported. The window is the job (`AE_JOB_STARTED_AT`,
  exported by `_refresh_lib.sh`), else the current snapshot's build
  time. Emergency override: `ALPHA_ENGINE_SOURCE_GATE=off`.
- **Kill switches.** A spec can set `disabled: true` (source never runs)
  or `disabled_endpoints`; the LSE specs read
  `ext_data.lse.disabled_endpoints`. All sources are enabled today
  (the LSE 410 endpoints below stay visible as failures until the owner
  decides).

### LSE fetch behaviour (`sources/lse_*.yaml`, builders in `src/alpha_engine/extdata/sources_lse.py`)

- Only 429, 5xx and network errors are retried. A 429 honours
  `Retry-After`. Any other 4xx fails the request at once (404 for an
  unknown symbol costs 1 call, not 4).
- The circuit breaker shuts off an endpoint for the rest of the run after
  any one of these:
  - a single `410 Gone`
  - a single `401`/`403` (this shuts off every endpoint)
  - 25 consecutive client errors
  - 5 consecutive retry-exhausted failures
- Tickers are walked stalest first. A budget-truncated run still writes its
  partial merge, and the next run continues where it stopped.
- Failures are now loud. Before, a source returned `ok` even if its body
  failed (old parquet kept), its budget ran out, or an endpoint was dead.
  Now each of these makes the `ext refresh --source X` step exit 1, so it
  shows in the contract (spec `report: strict`).
  - If the vendor has retired an endpoint for good, list it under
    `ext_data.lse.disabled_endpoints` in `config.yaml`. Listed endpoints
    are never called and are not counted as failures.
  - Status on 2026-11-17: `/ref/financial_reports`, `/ref/stock_fundamentals`
    and `/ref/insider_trades` have answered 410 since about 2026-10-24.
- Rotation: `ext_data.lse.fundamentals_rotation_days` (default 7) controls
  how the reports, splits and snapshot top-ups are spread across the week.
  Dividends are fetched daily because `adj_close` compounds them.
- Overlap refresh now keeps the freshly fetched bar (`keep="last"`), and
  bars dated after today are dropped. Before, an evening run stored the
  vendor's partial next-day UTC bar and the overlap could never correct it.

## Freshness contract

`latest_refresh.json` is written by `alpha_engine.refresh_contract` at the
end of **every** daily run, whatever the outcome. The write is atomic (a tmp
file in the same directory, then `os.replace`). The schema keeps every
existing key and adds a few new ones:

```json
{
 "generated_at": "2026-11-17T18:13:02-06:00",
 "steps": {"lse_stocks_daily": 0, "lse_yields_daily": 0,
           "lse_fundamentals": 1, "lse_insider": 1,
           "factors_refresh": 0, "build": 0},
 "overall_exit": 1,
 "freshness": {"...": "catalog.freshness_report()"},
 "freshness_error": null,
 "outcome": "failed",
 "job": "daily",
 "reason": null,
 "started_at": "2026-11-17T18:00:00-06:00",
 "log": ".../data/reports/logs/daily_refresh_2026-11-17_180000.log",
 "snapshot_id": "20261117T235830Z-666f7740",
 "snapshot_created_at": "2026-11-17T23:58:42Z"
}
```

| outcome | when | `steps` | exit |
|---|---|---|---|
| `ok` | all steps exit 0 | all 0 | 0 |
| `failed` | some step non-zero; or SIGTERM/SIGINT before the budget (unit stop, shutdown); or the script died | codes; not-run = `null`; interrupted step = 143/130 | first non-zero |
| `skipped` | lock still held after the bounded wait | all `null` | **75** (never 0) |
| `timeout` | a step hit its `timeout`, or the job budget ran out | timed-out/unreached steps = 124 | 124 |

Steps that were never run are `null`. A missing LSE key records the four LSE
steps as 78, the remaining steps still run, and the outcome is `failed`.
`freshness` is computed on every outcome, against the snapshot named in
`snapshot_id` (the one `data/current` points at when the contract is
written; `null` before the first snapshot). `refresh_history.jsonl` lines
carry `snapshot_id` too. If the catalog cannot be read,
the reason goes in `freshness_error` and the contract is still written.
Every write also appends one line to
`data/reports/status/refresh_history.jsonl`. That file shows whether the
contract has been current on N consecutive days.

Other jobs write the same schema to `latest_<job>.json`:
`latest_ext_weekly.json`, and `latest_lse.json` for a manual LSE-only run.

Any non-zero exit puts the unit into the `failed` state. To see it, run
`systemctl --user --failed` or `systemctl --user status alpha-engine-daily`.

Tested in `tests/test_refresh_contract.py`, which runs the real bash runner
with a stub CLI through the `ok`, `failed`, `skipped` and `timeout`
outcomes.

## Data snapshots

Readers never see the writable source tree (`data/prices`, `data/lse`,
...). They read an immutable snapshot, and `build` publishes a new one:

```
data/snapshots/<UTCts>-<hash8>/
   parquet/<prices|benchmarks|factors|ext|fundamentals|lse|meta>/
                    reflink copies of the source files (cp --reflink=auto,
                    never hardlinks), read-only
   catalog.duckdb   raw views over THIS snapshot's parquet (paths relative
                    to the snapshot dir) + dbt staging/marts
   panels/          dates.npy, tickers.json, present.npy and per field
                    (adj_close, close, open, high, low, volume):
                    <field>.npy (float64, forward-filled) + valid_<field>.npy
   manifest.json    id, created_at, code {hash, git_head, dirty},
                    config_hash, inputs_hash, per-dataset coverage +
                    schema_hash, panel shape, build info
   leases/          pins (see below)
data/current     -> snapshots/<id>          relative symlink
data/catalog.db  -> current/catalog.duckdb  for tools that hardcode the path
```

`alpha-engine build [--skip-ingest]` runs, under a build lock
(`data/snapshots/.build.lock`): spec validation, dbt YAML generation,
reflink of the sources, raw views, `dbt build` (the profile path comes from
`ALPHA_ENGINE_DB`, set to the staged `catalog.duckdb`), the column-contract
assertions, the panels and their row-count check, `dbt source freshness`
(non-fatal), JSON-LD, the manifest, then `chmod a-w`, then
`os.replace` of the `current` symlink. If any step fails, the staged
directory is removed and `current` is not touched; the exit code is dbt's
when dbt failed, otherwise 1. A snapshot is complete only once it has a
`manifest.json` and no `.building` marker.

Builds never block or degrade readers. Each read opens the snapshot's
catalog read-only and memory-maps its panels, and the old snapshot stays
intact until GC removes it. Each MCP tool call, and each CLI read command,
pins one snapshot for its whole duration. The id is recorded as `snapshot`
in `data/logs/ops.jsonl`.

The first build moves the old regular `data/catalog.db` to
`data/catalog.db.pre-snapshot` (kept; delete it by hand) and replaces it
with the symlink. Its views point into a read-only snapshot, so opening it
read-write fails loudly instead of mutating a snapshot.

Write paths that used to recreate views in place now publish a snapshot:
`refresh`, `datasets sync`, `ext refresh` and `factors refresh` (unless
`--no-sync-views`), and the MCP `refresh_data` tool. The daily pipeline
passes `--no-sync-views` to every step before `build`, so it publishes one
snapshot per run. Setting `storage.snapshots.enabled: false` restores the
legacy in-place `data/catalog.db`.

**Relocatable (P3).** Raw views store parquet paths relative to the
snapshot directory (`read_parquet('parquet/prices/*.parquet')`). Every
connection the engine opens goes through `store.connect_catalog`, which
sets DuckDB `file_search_path` to the catalog's resolved directory; dbt
gets the same through `profiles.yml` (`settings.file_search_path` from
`ALPHA_ENGINE_DB_DIR`, set by the CLI), and the `sql` sandbox allows the
relative `parquet/` root (DuckDB rejects `..` escapes). A snapshot
directory copied, reflinked or moved elsewhere (including into another
checkout) works unchanged. External tools that open
`data/catalog.db` directly and query raw or staging views must run
`SET file_search_path = '<snapshot dir>'` first (marts are tables and
need nothing).

**Pre-flip cache warming (P3).** After the prewarm and before the flip,
the builder replays the most frequent recent calls on the staged
snapshot (`cache_warm.py`): telemetry records the arguments of cacheable,
artifact-free calls (`params` in `ops.jsonl`), the top `top_k` distinct
calls of the last `window_h` hours run serially in the builder exactly as
a daemon worker would, and their answers land under the keys the daemon
computes after the flip. Config `storage.snapshots.warm_cache`:
`enabled` (true), `top_k` (30), `budget_s` (60), `window_h` (24),
`tail_mb` (32), `max_psi` (10) / `min_available_gb` (3.0) -- calls wait
while memory PSI is above / `MemAvailable` below these; heavy calls weigh
4x in the ranking; `ALPHA_ENGINE_WARM_<KEY>` env vars override. A failed
warm-up never fails the build. It cuts post-flip heavy latency but not
the post-flip PSI peak (long tail of one-off keys). See
`docs/P3_LOADTEST.md`.

**Disk cost** per snapshot on btrfs: about 135-145 MB of catalog plus 321
MB of panels. The reflinked `parquet/` tree is 204 MB apparent but only
0.1 MB exclusive (`btrfs filesystem du`). `check_storage_budget` counts
the derived files and skips the reflinked trees and the symlinks.

**Retention and pins** (`storage.snapshots` in `config.yaml`):

```bash
alpha-engine snapshot list                 # id, current, derived MB, leases
alpha-engine snapshot show [ID]            # manifest (default: current)
alpha-engine snapshot gc [--dry-run] [--keep-last N] [--keep-month-ends N] [--max-gb X]
alpha-engine snapshot pin [ID] --ttl 30d   # lease: GC keeps it until expiry
alpha-engine snapshot unpin ID             # drop CLI leases
```

GC runs after every successful build (`gc_on_build`). It keeps the last
`keep_last` (7) snapshots and the last snapshot of each of the newest
`keep_month_ends` (6) months. It then evicts the oldest remaining ones while
the kept derived size exceeds `max_gb` (15). It never removes `current` or
a snapshot with a valid lease. A lease is `leases/*.json` holding `{pid,
expires_at}`; it is valid until `expires_at`, and only while `pid` is alive
when one is set (CLI pins have `pid: null`). GC also clears stale `.building`
dirs, but only when no build holds the lock. Removal renames a snapshot to
`.trash-*` before deleting it, so a half-deleted snapshot is never visible.

Long-running jobs use `store.leased()` (in-process pin + lease). The
in-process pin alone (`store.pinned()`) does not stop GC. That is safe for
ordinary calls, because the snapshot `current` just replaced is still in
the newest 7.

**Golden store.** `data_golden/` holds one frozen snapshot. Freeze it with
`ALPHA_ENGINE_DATA_DIR=data_golden .venv/bin/alpha-engine build --skip-ingest`.
The golden harness requires it, and refreshing `data/` can no longer shift
golden results.

## Install / cut over

From the **final** checkout. The units contain `@REPO@`, which is replaced
with the checkout path at install time.

```bash
cd /path/to/final/alpha_engine
deploy/install.sh --dry-run     # show what would change
deploy/install.sh               # render units, retire alpha-engine-lse, enable timers
systemctl --user list-timers | grep alpha-engine
```

`install.sh` is idempotent and does the following:

1. Writes only the unit files that changed into `~/.config/systemd/user/`.
2. Disables the `alpha-engine-lse.timer`, and moves the `alpha-engine-lse.*`
   files to `~/.config/systemd/user/alpha-engine-retired/` for rollback.
3. Runs `daemon-reload`.
4. Runs `enable --now` on both timers.
5. Runs `enable --now` on `alpha-engined.service` (the shared MCP daemon,
   see below) and restarts it if its unit file changed. `--no-daemon`
   skips this.

Starting a timer does not start the service, but `Persistent=true` can
catch up a missed run straight away. If `alpha-engine-lse.service` is
running at install time, it is left alone to finish.

To roll back, move the retired files back, run `deploy/install.sh` from the
old checkout (or restore its units), then run `systemctl --user
daemon-reload`.

## Manual runs

```bash
scripts/daily_refresh.sh                    # full daily pipeline (same as the timer)
scripts/daily_refresh.sh --no-lse           # factors + build only
scripts/lse_refresh.sh                      # LSE legs + build -> latest_lse.json
scripts/ext_refresh.sh                      # weekly alt-data
systemctl --user start alpha-engine-daily   # run via systemd, with unit limits
```

All of these share the refresh lock. Logs go to
`data/reports/logs/<job>_refresh_<timestamp>.log`.

The scripts read these environment overrides (meant for tests):

- `AE_LOCK_FILE`
- `AE`, `AE_PY`
- `ALPHA_ENGINE_DATA_DIR`
- `AE_STATUS_DIR`
- `AE_NO_FRESHNESS=1`

## Price-store backups (F12)

`build` used to copy the whole `data/prices` store to
`data/prices_yfinance_backup_YYYYMMDD` every build day. That added up to 30
directories and 3.5 GB. The copy is now opt-in:

```yaml
ingest:
  backup_yfinance_store: false   # default; true or {enabled: true, keep: 3}
  backup_keep: 3                 # newest N new-format copies kept
```

When enabled, copies go to `data/backups/prices/YYYYMMDD/`. Each one is
written to a `.partial` directory and then renamed. After each backup,
copies beyond the newest `keep` are pruned automatically. Automatic pruning
only touches this new-format directory.

The legacy `prices_yfinance_backup_*` directories are never deleted
automatically. To clean them up:

```bash
scripts/prune_backups.sh --dry-run --keep 3    # default: list + space it would free
scripts/prune_backups.sh --apply --keep 3      # delete (refuses while a refresh holds the lock)
```

The script ranks legacy and new copies together by date and keeps the
newest N. It also keeps the **oldest** legacy copy, which is the only real
pre-LSE-migration yfinance store; pass `--no-keep-first` to drop it too.
On 2026-11-17 a dry run against the live data would free about 3.0 GB.
`catalog.db.bak-*` and `*.parquet.bak-*` files are not touched.

## Shared MCP daemon (alpha-engined)

Every MCP client still launches `python -m
alpha_engine.mcp_server` over stdio. Since v2 P1b that command is a **light
stdio shim** (stdlib + PyYAML, ~25 MB RSS, no numpy/pandas/duckdb) that
proxies to **one shared daemon**:

```
agent ─stdio─ shim (python -m alpha_engine.mcp_server, ~25 MB) ─┐
agent ─stdio─ shim ──────────────────────────────────────────────┤ MCP streamable HTTP,
...                                                               │ stateless JSON, Unix socket
                                                                  ▼
alpha-engined  (uvicorn + the existing FastMCP object, ~0.3-0.9 GB)
  ├─ light tools: in-process, light_slots (8) at a time
  ├─ heavy tools: fresh fork per call from a forkserver preloaded with the
  │   engine + current panel mappings (~0.4 GB shared); 4 at a time
  │   + memory gate; per-class hard timeout kills the worker's process group
  ├─ write tool (refresh_data): forked, one at a time
  └─ result cache + single-flight (data/cache/results)
```

### Endpoint and security

* Default: Unix socket `$XDG_RUNTIME_DIR/alpha-engine/<key>.sock`, `key` =
  sha256(repo root, resolved data dir)[:12] -- every shim and the systemd unit
  compute the same path; a different `ALPHA_ENGINE_DATA_DIR` (tests, golden)
  gets its own daemon. Socket mode 0600 in a 0700 directory.
* Loopback TCP instead: `daemon.host`/`daemon.port` (or
  `ALPHA_ENGINE_DAEMON_URL=http://127.0.0.1:N`). The daemon refuses
  non-loopback hosts and requires `Authorization: Bearer <token>` read from
  a 0600 token file (`daemon.token_file`, default
  `$XDG_RUNTIME_DIR/alpha-engine/daemon.token`, created on first start).
* `alpha-engine daemon endpoint` prints the endpoint; `alpha-engine daemon
  status` prints `/health` (pid, snapshot, slots, queue, cache, forkserver
  state; exit 3 when down); `alpha-engine daemon stop` sends SIGTERM.

### Shim behaviour

| situation | behaviour |
|---|---|
| daemon healthy | proxy: each JSON-RPC message is one HTTP POST; `initialize` is answered first so later requests carry the negotiated protocol version |
| daemon not running | **autostart** (`daemon.autostart`): `systemd` → `systemctl --user start alpha-engined` (only if the unit is installed and the endpoint is the default one); `spawn` (default) → detached `python -m alpha_engine.daemon serve --idle-exit 3600` with `daemon.python` (default `<repo>/.venv/bin/python`, so a conda-python shim still gets the uv-env daemon). A spawn lock (`<sock>.spawn.lock`) plus the daemon's singleton lock (`<sock>.lock`) make N simultaneous shims start exactly one daemon |
| still not healthy after `start_timeout_s` (90) | falls back to in-process serving (the legacy full server) with a warning on stderr |
| daemon dies mid-session (crash, `kill -9`, restart) | a request that could not be delivered is sent once the daemon is back; a request lost in flight is **retried once** if idempotent (every method except `tools/call` of `refresh_data`); `refresh_data` is never retried and gets JSON-RPC error -32001 ("may or may not have completed") |
| `ALPHA_ENGINE_MCP_MODE=inprocess` (or `daemon.mode: inprocess`) | legacy in-process server, no daemon |

The daemon is stateless (state = snapshots + cache files), so restarts lose
nothing; the HTTP transport is stateless too (no MCP session to rebuild).
A spawned daemon exits after `idle_exit_s` (3600) without calls; the next
shim request starts a new one. Its log is `data/logs/daemon.log`.

### Admission, isolation and sizing

| class | tools | how |
|---|---|---|
| light | engine_status, list_instruments, get_price_history, get_latest_quotes, get_factor_history, get_lse_history, get_lse_yields, get_lse_fundamentals, universe_members_as_of, chart_bars, chart_fan, chart_price, chart_fundamentals | in the daemon, `light_slots` concurrent (8), soft timeout 120 s (error returned; the thread finishes in the background) |
| heavy | run_factor_analysis, run_momentum_backtest, run_param_sweep, optimize_portfolio, attribute_portfolio, portfolio_risk_decomposition, brinson_attribution, ml_signal_scores, render_report, cross_section_returns, run_backtest, causal_test, risk_decompose, sql | fresh fork per call; `heavy_slots` = `memory_budget_gb / heavy_peak_gb` (5.0 / 0.85 → 5), set to 4 in config.yaml from the load test; hard timeout 300 s kills the worker's process group and returns `{"error", "kind": "timeout", ...}` |
| write | refresh_data | forked, one at a time, timeout 3600 s, never cached or retried |

Unknown (new) tools default to heavy. Charts stay light on purpose: the
persistent kaleido renderer makes an export 0.05-0.13 s in-process, versus
0.6-2 s for a fresh renderer in every forked worker (P0 F11). Since P3a
(kaleido 1) the renderer is a headless Chrome/Chromium (~430-450 MB PSS
while alive; found via `BROWSER_PATH`, `kaleido_get_chrome`'s download,
PATH, or a flatpak export).

**Shared renderer (P3c).** The daemon runs that browser once for itself
*and* its forked workers: at start it listens on a private Unix socket
(`<daemon endpoint>.render.sock`, mode 0600, next to the daemon's own
socket) and
exports `ALPHA_ENGINE_RENDER_SOCKET` before the forkserver starts. A forked
call's PNG export (`render_report` with `png_dir`) sends the figure JSON
there and writes the PNG bytes it gets back (pixel-identical to an
in-process export); renders are serialised with the daemon's own chart
exports. Outside the daemon (CLI, library, in-process MCP) nothing
changes, and any IPC failure falls back to an in-process render.
`/health` shows `renderer` (`socket`, `requests`);
`ALPHA_ENGINE_SHARED_RENDERER=0` turns it off (every worker starts its
own browser, the pre-P3c behaviour). Measured on the golden store, 4
concurrent `render_report(single_name, png_dir)` calls (2 PNGs each),
2 runs per mode: daemon process-tree peak PSS 1948-2064 MB with a browser
per worker vs 1303-1309 MB shared (-650-750 MB), peak RSS 5.3-5.5 GB vs
2.7 GB, 44-46 vs 16-17 processes; per-call latency 1.8-1.9 s vs 2.1-2.5 s
(8 exports queue on one browser, the first one also starts it).

The LSE light
reads push the symbol filter into the parquet scan (a full read of the
statements file peaked at +1.2 GB per call; now ~+0.2 GB).

Worker thread caps: `max(1, cores // heavy_slots)` for BLAS/OpenMP/numba/
polars and DuckDB (`ALPHA_ENGINE_THREADS` / `ALPHA_ENGINE_DUCKDB_THREADS`
are set for the daemon and its forkserver). On top of the slot count a
**memory gate** starts another concurrent worker only while `MemAvailable >=
min_available_gb + heavy_peak_gb` (2.5 + 0.85 GB); the only running worker is
never held back. Queue wait beyond `queue_timeout_s` (600) returns a `busy`
error. `ops.jsonl` records `class`, `queue_pos`, `queue_ms`, `mem_wait_ms`,
`run_ms`, `cache`, `child_pid`, `child_maxrss_mb`, `child_private_mb`,
`via`, `shim_pid`.

Sizing overrides for tuning without editing config.yaml:
`ALPHA_ENGINE_DAEMON_<KEY>` for `memory_budget_gb`, `heavy_peak_gb`,
`heavy_slots`, `light_slots`, `min_available_gb`, `queue_timeout_s`,
`cache_max_mb`, `cache_content_keys`, plus `ALPHA_ENGINE_DAEMON_TIMEOUT_{LIGHT,HEAVY,WRITE}_S`
(read when the daemon starts). `ALPHA_ENGINE_SHIM_TRACE=<dir>` makes each
shim log every message it forwards (debugging only).

When `current` flips (a build), the daemon notices within `flip_check_s`
(5 s) and hands over in stages (P2): it pre-warms the new snapshot's page
cache in one paced background reader (panels, catalog, hot parquet;
`prewarm_rate_mb_s` 200, held while memory PSI `some avg10` >
`psi_pause` 10), opens a **warm-up window** (`warmup_s` 30 s) in which at
most `warm_slots` workers run (FIFO; default = `heavy_slots`, i.e. off --
see `docs/P2_LOADTEST.md`), and re-preloads the
forkserver once the warm-up finished and at most one heavy worker runs
(at the latest `restart_max_delay_s`, 20 s, after the flip). After
`drop_old_after_s` (60 s), once no lease pins it, the superseded
snapshot's page cache is released (`POSIX_FADV_DONTNEED`). Daemon start
uses the same paced warm-up and window. `alpha-engine build` already
pre-warms the snapshot before it flips `current`
(`storage.snapshots.prewarm`, `prewarm_rate_mb_s` 400), so the daemon's
pass is mostly cache hits. Running workers are never affected.
`/health` shows `prewarm` and `admission.warming` / `warm_waits`;
`ops.jsonl` records `warm_wait_ms`.

### Snapshot pinning

Every call is pinned to one snapshot at admission (`store.pinned`); heavy
calls also hold a pid-tied GC lease while queued/running and pass the id to
their worker. Every result carries it as MCP result metadata:
`_meta["alpha_engine"] = {"snapshot_id", "class", "cache", "queue_ms"}` (the
text content is unchanged). A caller may pin an older snapshot without any
schema change: request `_meta: {"alpha_engine/snapshot_id": "<id>"}`, or
`ALPHA_ENGINE_SNAPSHOT_ID=<id>` in the agent's environment (the shim sends
it as the `X-AE-Snapshot` header; an in-process server reads the variable).
An unknown id fails the call.

### Operations registry, profiles, errors (P2)

Every MCP tool is an `@op` (`src/alpha_engine/ops/<domain>.py`: data,
research, portfolio, viz, spark, admin, meta) with a typed request model
(`core/ontology.py`). The registry (`core/registry.py`) is the single
source for the tool list and schemas, the daemon's admission class
(`light|heavy|write`), per-op timeout (class timeout unless the op sets
`timeout_s`), the cache policy (`cacheable`, `artifacts`), the shim's
never-retry set (`/health` `write_tools`) and `describe`.

* **Profiles**: `ALPHA_ENGINE_PROFILE=all|research|spark|admin`
  (comma-combinable) in the agent's environment; the shim sends it as
  `X-AE-Profile`, an in-process server reads it directly. `all` (default)
  is the historical full surface, byte-identical. A profile lists only its
  ops, with compact descriptions and without the (identical) output
  schema, and refuses other tools as unknown. Sizes of `tools/list`
  (compact JSON): all 29 tools 30.0k chars; research 25 tools 15.7k
  (~3.9k tokens); spark 5 tools 5.3k; admin 3 tools 1.3k. Write ops
  (`refresh_data`) are only in `admin`; `engine_status` and `describe`
  are in every profile.
* **`describe`**: compact index of ops (cost, profiles, PIT policy,
  params), datasets (relation, columns, snapshot coverage), error kinds
  and stamp vocabulary; `detail=true` or `name=<op|dataset>` for full
  entries.
* **Errors**: each tool keeps its historical error text and shape (plain
  string, PIT JSON, or a raised error for the spark contract tools and
  chart argument checks). Every error answer additionally carries
  `_meta.alpha_engine.error_kind` (`pit_uncovered`, `invalid_param`,
  `not_found`, `data_unavailable`, `insufficient_history`,
  `contract_violation`, `sandbox_refused`, `timeout`, `busy`, `internal`,
  ...); `ops.jsonl` records it as `op_error`. Error answers are never
  cached.
* **CLI**: `alpha-engine op list [--profile P]`, `alpha-engine op describe
  [NAME] [--detail]`, `alpha-engine op NAME --param value ...` (flags from
  the request model; `--flag/--no-flag` for booleans, JSON for dict
  params). Exit 0 = result, 1 = error answer, 2 = usage. The hand-written
  commands (`demo`, `sweep`, `attribute`, `refresh`, `status`, ...) are
  unchanged and share the op helpers (`ops/_common.py`).

### Result cache

Key = sha256 of canonical JSON `{tool, params (kb_hashing.canonical_json),
snapshot, code_hash, config_hash, uv.lock hash, python+prefix}`. `snapshot`
is the snapshot's content identity (P3c: manifest format, `inputs_hash`,
build code hash, config hash), so a rebuild over unchanged inputs keeps
the cache warm across the flip (`daemon.cache_content_keys`, default on;
`false` keys by snapshot id). `sql` and `describe`, whose answers name the
snapshot, always key by its id. Since
P3 no key has a calendar date: every op resolves "today" from the
pinned snapshot's data end (`OpContext.as_of`, F18). Identical concurrent
calls compute once (single-flight). Results are
JSON files `data/cache/results/<k[:2]>/<k>.json` (atomic writes), LRU by
mtime under `cache_max_mb` (1024). Never cached: write ops and ops
declared `cacheable=False` (`refresh_data`, `engine_status`), `isError`
results and raised calls, answers with `_meta.alpha_engine.error_kind`,
text answers that are not JSON or JSON objects with an `error` key, calls
without a snapshot.
Chart/report results are served from cache only while every artifact path
they name still exists. `cache: false` disables it. Safe to delete the
directory at any time.

### Functional core contracts (P3)

* **Config** is loaded once by the shell (CLI `main`, the op adapter's
  `OpContext`, the daemon) as a deep-frozen `Config` and passed down;
  computation modules never call `load_config()` (`tests/test_purity.py`).
  Public library functions keep `cfg=None`, resolved at that boundary by
  `config.resolve_config`.
* **AsOf**: every op call runs with the `AsOf` of its pinned snapshot
  (`snapshot_id`, `data_end` = "today", window). `store.read_wide` /
  `read_panels` never return a row past `as_of.end`; SQL fallbacks clip to
  the same end. Freshness/staleness (`engine_status`, `freshness_report`)
  is the one wall-clock measurement and is never cached.
* **PIT policy at runtime**: `registry.invoke` checks each answer against
  the op's declared `pit` policy -- `required`: only `sp500-pit` stamps
  unless the caller asked for `universe_basis="snapshot"` (which must be
  stamped `snapshot`); `fallback_with_warning`: a non-PIT basis must
  carry `warning`. A violation is an `internal` error, never a number.
* **Provenance**: every successful answer carries
  `_meta.alpha_engine.provenance` = `{op, params, params_hash,
  snapshot_id, as_of, code_hash, config_hash, env, computed_at}`;
  `knowledge_commit.bundle_from_op` (and `bundle_from_*(...,
  provenance=)`) project KB bundles from it without re-deriving code or
  environment.
* **Tests are offline by default**: `tests/conftest.py` blocks non-loopback
  sockets and DNS for every test not marked `network` (subprocesses via
  `tests/_netguard/sitecustomize.py`); `network` tests run only with
  `--network` or `-m network` and write into a scratch data root.

### `sql` tool

Read-only DuckDB over the pinned snapshot's `catalog.duckdb` (raw views,
`staging.*`, `marts.*`). One SELECT / WITH / DESCRIBE / SHOW / EXPLAIN /
SUMMARIZE (or FROM-first) statement; DuckDB must parse it as SELECT or
EXPLAIN. The connection is opened read-only with
`allowed_directories` = the snapshot's `parquet/` tree,
`enable_external_access=false`, then `lock_configuration=true`; extension
autoload/autoinstall off; 2 threads, 1 GB memory, spill to
`data/cache/sql_tmp`. Timeout via `interrupt()` (default 30 s, cap 120),
rows capped (default 1000, cap 5000), JSON output with column types.
`tests/test_daemon.py` proves a canary file outside the snapshot cannot be
read via `read_text`, `read_csv`, `read_blob`, a replacement scan, `COPY`,
`ATTACH`, `INSTALL`/`LOAD` or `SET` -- through the tool and directly on the
sandboxed connection.

### systemd unit

`deploy/systemd/alpha-engined.service` (user unit, `Restart=always`,
`MemoryHigh=6G`, `MemoryMax=7G`, `MemorySwapMax=1G`, `OOMPolicy=continue` so
an OOM-killed worker does not take the daemon down, `KillMode=mixed`,
`TimeoutStopSec=30`). Stop/restart (P5): SIGTERM reaches the daemon only;
it stops accepting, drains in-flight requests for <= `daemon.drain_s`
(15 s; a second SIGTERM/SIGINT skips the drain), kills its heavy workers
and the forkserver, closes the shared renderer (and its browser), removes
the endpoint socket and `<endpoint>.render.sock`, clears the pid in
`<endpoint>.lock` (the file itself stays: it is a flock target) and exits
0. systemd SIGKILLs anything still left in the cgroup afterwards.
`ExecStart` serves the default endpoint with `--wait-lock`: if a
shim-spawned daemon still holds the endpoint, the unit waits for it to exit
instead of crash-looping. `deploy/install.sh` renders, enables and starts it
(restarting it when the unit file changed); `--no-daemon` skips it.

### Connecting MCP clients

1. Run `deploy/install.sh --dry-run`, then `deploy/install.sh`: it installs
   the timers and `alpha-engined.service` and starts the daemon. Check
   `alpha-engine daemon status`.
2. Optional: set `daemon.autostart: systemd` in `config.yaml`, so a shim
   that finds the daemon down asks systemd instead of spawning its own.
3. Point each MCP client at `<repo>/.venv/bin/python -m alpha_engine.mcp_server`
   (stdio). The shim has no numpy import, so any Python 3 works; the daemon
   always runs in the uv env.
4. Verify: `tail -n 20 data/logs/ops.jsonl` shows `"via":"daemon"`; agents
   see `_meta.alpha_engine.snapshot_id` on results.
5. Roll back without code changes: `ALPHA_ENGINE_MCP_MODE=inprocess` in the
   client's environment (or `daemon.mode: inprocess` in config.yaml), then
   `systemctl --user disable --now alpha-engined`.

Load-test results and sizing rationale: `docs/P1_LOADTEST.md`,
`docs/P2_LOADTEST.md` (warm-up / flip hand-over), `docs/P3_LOADTEST.md`
(pre-flip cache warming, content-identity cache keys).
