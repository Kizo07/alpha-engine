# P1b load test: 30 agents, one shared daemon

Run on 2026-11-17 on the dev box (24 logical cores, 15 GB RAM; at the time
13-15 GB of other users' pages already sat in zram swap, `vm.swappiness=150`,
`MemAvailable` ~4.8-5.3 GB idle). uv env (`.venv`, py3.13, fastmcp 4.0.5,
uvicorn 0.53). Four 7-minute runs; run 4 uses the shipped defaults
(`heavy_slots: 4`, `light_slots: 8`, `min_available_gb: 2.5`, cache on).
Raw results: `.loadtest_scratch/run{1..4}.json` (gitignored).

## Method

`scripts/load_test.py` (one asyncio driver process, ~50 MB):

* **Data**: a btrfs reflink clone of the frozen store (`data_golden`, 517
  tickers, 2.55 M price rows) under `.loadtest_scratch/<run>-scratch/data`.
* **Agents**: N separate `python -m alpha_engine.mcp_server` processes -- the
  production stdio shim -- each driven over its stdin/stdout by a minimal
  JSON-RPC client (initialize, notifications/initialized, tools/call). All
  shims start at once with `autostart=spawn`; none is told where a daemon
  is beyond the socket path, so the first wave also tests the spawn lock.
* **Workload** (weights per call): 60 % light reads (price history, quotes,
  instruments, factor history, LSE candles / yields / statements, PIT
  rosters, `engine_status`); 25 % `run_factor_analysis` /
  `run_momentum_backtest` drawn from small parameter grids (6 signals x 2
  bases x 2 horizons; 3 lookbacks x 3 top-N x 2 bases x 2 starts), so
  repeats occur; 10 % sweeps, optimizers (MVO / min-vol / HRP),
  `attribute_portfolio`, `portfolio_risk_decomposition`, Brinson,
  `ml_signal_scores`, `cross_section_returns`, spark `risk_decompose` /
  `causal_test`; 5 % charts (bars with random values, price, fan, a
  single-name report) and `sql` (catalog queries plus a sandbox probe that
  must come back as a refusal). Think time uniform 1-5 s per agent.
* **Chaos**: `kill -9` of the daemon at 35 % of the run; `alpha-engine build
  --skip-ingest` (dbt + panels, flips `current`) at 60 %.
* **Sampling** every 0.5 s: `MemAvailable`, memory PSI `some avg10`, swap
  used, daemon process-tree RSS and PSS (daemon + forkserver + workers +
  resource tracker), shim RSS; 30 s of idle baseline first. The run aborts
  if `MemAvailable` drops below 2 GB.
* **Client-visible error** = JSON-RPC error, transport failure, or an
  `isError` tool result. The `sql` sandbox probe returning a JSON refusal is
  an intended domain error and counted separately.

## Results (run 4, shipped defaults)

| metric | value | target |
|---|---|---|
| calls (30 agents, 420 s) | 4017 (9.6/s) | |
| client-visible errors | **0** (13 intended sandbox refusals, 0 escapes) | 0 |
| daemon `kill -9` at 147 s | recovered; shims respawned exactly one new daemon (2 daemon pids over the run, never 2 at once) | transparent |
| `current` flip at 268 s (build 16.5 s) | every result after flip+10 s on the new snapshot (1352/1352) | consistent |
| results with an invalid / missing snapshot id | 0 / 0 | 0 |
| cache hit rate (hit + shared, cacheable calls) | 74.3 % | |
| peak daemon tree RSS / PSS (daemon + forkserver + workers) | 3825 / 2613 MB | < 7 GB unit cap |
| peak RSS of the 30 shims together | 740 MB (~25 MB each) | 40-60 MB each |
| heavy worker private memory p95 / max | 295 / 435 MB | |
| heavy queue wait p95 / max | 3.6 ms / 6.6 s | |
| `MemAvailable` minimum | 2951 MB | > 2 GB |
| memory PSI `some avg10` max | **17.7 %** (cold start); 4.6-6.8 % warm; idle baseline 2.4 % | < 5 % |
| swap used, end - start / max excursion | +995 MB / +3028 MB | ~0 |

Latency per class (client-side, includes cache hits):

| class / bucket | n | p50 s | p95 s | max s |
|---|---|---|---|---|
| light (admission class) | 2504 | 0.005 | 0.287 | 6.44 |
| heavy (admission class) | 1513 | 0.004 | 1.604 | 10.12 |
| light reads (60 %) | 2411 | 0.005 | 0.241 | 6.44 |
| factor analysis / backtests (25 %) | 989 | 0.004 | 2.196 | 10.12 |
| sweeps / optimize / attribution / risk / ML / spark (10 %) | 428 | 0.004 | 1.020 | 4.97 |
| charts + sql (5 %) | 189 | 0.048 | 1.230 | 6.64 |

The p50s are cache hits; a heavy miss runs 0.3-1.3 s in its worker
(`run_factor_analysis` ~1.1-1.3 s, `run_momentum_backtest` ~0.4-0.6 s).

## Tuning runs and where the memory pressure comes from

| run | heavy slots / gate | errors | hit rate | heavy p95 / max s | peak tree PSS MB | min avail MB | PSI max: cold 0-90 s / warm / after kill / after flip | swap delta / max MB |
|---|---|---|---|---|---|---|---|---|
| 1 | 5 / 2.5 GB | 0 | 68.3 % | 2.46 / 10.3 | 3003 | 2572 | 17.5 / 0.2 / 9.2* / 13.2 | +302 / +2378 |
| 2 | 3 / 3.0 GB | 0 | 73.9 % | 2.55 / 26.6 | 2464 | 3349 | 18.3 / 0.6 / **0.0** / 8.5 | +1266 / +2539 |
| 3 | 2 / 3.5 GB | 0 | 73.3 % | 8.73 / 31.7 | 2243 | 2901 | 15.4 / 1.9 / 0.5 / 10.3 | +944 / +1971 |
| 4 | 4 / 2.5 GB | 0 | 74.3 % | 1.60 / 10.1 | 2613 | 2951 | 17.7 / 6.8** / 5.5 / 16.0 | +995 / +3028 |

\* run 1: the daemon code was edited during the run, so the respawned daemon
had a new code hash and every cache key missed (a cold restart). \*\* run 4
started from an idle baseline that was itself at 2.4 % (other activity on
the box).

Findings:

* **Correctness targets are met in every run**: zero client-visible errors
  across a `kill -9` and a `current` flip, exactly one daemon, every result
  stamped with a snapshot that existed, results after the flip all on the
  new snapshot, no sandbox escape.
* **The PSI / swap target is met only with a warm working set.** Steady
  state and a daemon restart with the cache intact (run 2: 0.0 % after the
  kill) stay at or below the idle baseline. The peaks (15-18 % `avg10`) come
  in two transients: the first ~60 s from a cold start (30 agents at once,
  empty cache, cold page cache) and ~40-60 s after the `current` flip (a new
  snapshot means new cache keys and new file inodes: reflinked parquet and
  freshly written panels share disk extents but not page cache, so the
  working set is read in again). On this box the kernel answers page-cache
  growth by swapping other users' anon pages to zram (`swappiness=150`), so
  swap moves by 1-3 GB while `MemAvailable` never fell below 2.6 GB.
* **Fewer heavy slots does not fix it**: 2 slots (run 3) still peaked at
  15.4 % and quadrupled the heavy p95 (8.7 s) and the queue (p95 7 s). A
  solo `build --skip-ingest` measured 0.18 % PSI, so the build itself is not
  the cause. Slot count is therefore set for latency: 4 (run 4: heavy p95
  1.6 s, queue p95 4 ms) instead of the budget-derived 5, with the memory
  gate (`MemAvailable >= 2.5 + 0.85 GB` before a second concurrent worker)
  as a backstop (2 waits in run 4).
* Memory per heavy call: worker private memory p95 ~0.3 GB, max ~0.43 GB
  (P1a fresh-process peaks of 0.5-0.85 GB included ~0.2 GB of imports and
  ~0.3 GB of mapped panels, now shared from the forkserver). `gc.freeze()`
  in the forkserver cut worker private memory ~5-15 %.

## Open issues

* Cold-start / post-flip PSI peaks (above). Candidates for P2: warm the new
  snapshot's catalog and panels (and pre-compute the most requested heavy
  results) before or right after the flip, cap the rate of cache misses
  admitted per second during warm-up, or keep panels and parquet of
  consecutive snapshots on shared inodes so a flip does not cold the page
  cache. Re-measure on a quieter box (less in zram) before deciding.
* The daemon main process grows to ~0.9 GB RSS (light calls: charts with
  plotly/kaleido, `engine_status` freshness queries, Arrow reads); a
  periodic `malloc_trim` + Arrow `release_unused` keeps it from climbing
  further. `engine_status` is the slowest light call (p50 ~1.2 s).
* Light calls have a soft timeout only (a thread cannot be killed).
