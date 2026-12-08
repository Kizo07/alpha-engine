# P3 load test: pre-flip result-cache warming

Run on 2026-11-17 on the same dev box and driver as P1/P2
(`scripts/load_test.py`, shipped defaults: 30 agents = 30 stdio shims,
420 s, 1-5 s think time, `kill -9` of the daemon at 35 %,
`build --skip-ingest` flipping `current` at 60 %). Raw results:
`.loadtest_scratch/p3run{1,2,3}.json` (gitignored).

## What P3 changed

1. **Pre-flip cache warming** (`cache_warm.py`, called by
   `store.build_snapshot` after the page-cache prewarm and before the
   flip). Telemetry now records the arguments of cacheable, artifact-free
   calls (`params` in `ops.jsonl`). The builder ranks the distinct
   successful calls of the last 24 h by frequency, runs the top
   `top_k` serially on the staged snapshot, the way a daemon worker
   does, and stores the answers under the keys the daemon computes after
   the flip. Config: `storage.snapshots.warm_cache`, defaults `top_k` 30,
   `budget_s` 60.
2. **No calendar day in cache keys** (F18): results depend only on
   (op, params, snapshot, code, config, env).

Three runs:

* **run 1:** frequency ranking.
* **run 2:** heavy calls weighted 4x in the ranking.
* **run 3 (shipped):** run 2 plus a memory gate. Each warm call waits
  while PSI `some avg10` > 10 % or `MemAvailable` < 3 GB, within the
  budget.

## Environment

The box was busier than in P2 run 3. The live store's LSE refresh
(`lse_refresh.sh`, another checkout) ran through all three runs, and the
parallel P3a work had just finished. Signs of a noisier box:

* Cold-start PSI was 20.6-22.1 % in every P3 run, against 16.8 % in P2
  run 3. Warming plays no part in the cold start.
* Steady-state ("warm") PSI was 5.3-6.0 %, against 2.4 %.
* `MemAvailable` minimum was 2.4-2.9 GB, against 3.5 GB.

Compare the post-flip columns against each run's own cold and warm
columns, not only against P2.

## Results

| metric | P2 run 3 | P3 run 1 | P3 run 2 | **P3 run 3 (shipped)** |
|---|---|---|---|---|
| warm-up | none | 30 / 30 stored, 43.8 s | 30 / 30, 56.6 s | 19 / 30, 62.6 s (gate held it) |
| build start -> flip | 15.4 s | 60.9 s | 73.5 s | 79.1 s |
| calls (30 agents, 420 s) | 4022 | 3999 | 3953 | 3999 |
| client-visible errors | 0 | 0 | 0 | **0** |
| daemon pids / max concurrent | 2 / 1 | 2 / 1 | 2 / 1 | 2 / 1 |
| results on new snapshot after flip+10 s | 1349/1349 | 916/916 | 809/809 | 746/746 |
| cache hit rate (whole run) | 74.4 % | 75.3 % | 75.5 % | 75.5 % |
| cache hits, first 60 s after flip | 271/531 (51 %) | 281/526 (53 %) | 304/545 (56 %) | 279/525 (53 %) |
| heavy p95, first 60 s after flip | 5.01 s | 3.61 s | **1.30 s** | 2.60 s |
| PSI max: cold 0-90 s | 16.8 | 22.1 | 20.6 | 21.0 |
| PSI max: warm (90 s .. kill) | 2.4 | 5.3 | 5.7 | 6.0 |
| PSI max: build start .. flip | 4.7 | 14.8 | 20.8 | 16.4 |
| PSI max: flip .. +30 s | 18.0 | 17.1 | 19.1 | 20.0 |
| PSI max: flip +30 .. +90 s | 14.2 | 13.3 | 9.1 | 16.5 |
| swap used, end - start | +364 MB | +2763 MB | +1693 MB | +352 MB |
| swap max excursion | +1716 MB | +4131 MB | +2858 MB | +1853 MB |
| `MemAvailable` minimum | 3514 MB | 2916 MB | 2419 MB | 2362 MB |
| peak daemon tree PSS / RSS | 2784 / 4270 MB | 2721 / 3930 | 2197 / 3209 | 2494 / 3885 MB |
| heavy worker private p95 / max | 303 / 352 MB | 284 / 392 | 303 / 403 | 295 / 420 MB |
| heavy latency p95 / max (whole run) | 1.87 / 9.8 s | 2.00 / 13.2 | 1.14 / 18.9 | 2.00 / 13.3 s |
| light latency p95 / max | 0.28 / 3.3 s | 0.35 / 3.2 | 0.41 / 5.0 | 0.46 / 3.1 s |

## Findings

* **Correctness holds.** All three runs had zero client-visible errors
  across the `kill -9` and the flip, one daemon at a time, and every
  post-flip result on the new snapshot. Results counted from flip+10 s
  went down only because the warm-up moves the flip later in the fixed
  420 s run.
* **Warming removes most of the post-flip latency spike.** Heavy p95 in
  the first minute after the flip fell from 5.0 s to 1.3-3.6 s, because
  the most-requested backtests and factor analyses are cache hits from
  the first second on the new snapshot.
* **Warming does not lower the post-flip PSI peak with this workload.**
  The peak stayed at 17-20 % against 18.0 %. In run 1 the first 60 s
  after the flip had 246 misses on 246 distinct keys, and each key was
  requested once. Light reads draw random symbols and windows, and the
  momentum grid has 36 combinations, with only 31 % of them in the top
  30. Before the flip the log held 552 distinct replayable keys. A top-K
  warm-up cannot cover a long tail of one-off keys, and the burst comes
  from that tail.
* **The warm-up itself adds load before the flip.** Runs 1 and 2 ran up
  to 20.8 % PSI between build start and flip. That is the builder
  computing heavy answers in-process while 4 daemon workers run. The
  shipped memory gate (run 3) holds the warm-up under pressure: it
  stored 19 of 30 within the budget and kept swap growth at the P2
  level (+352 MB). It does not lower the peaks either.
* The cold-start peak (21-22 %) does not involve the flip. Warming cannot
  affect it.

## Shipped defaults and next steps

* Shipped: warming on, `top_k` 30, `budget_s` 60, heavy weight 4, memory
  gate PSI 10 % / 3 GB. The cost is up to 60 s of extra build time and
  the flip delayed by that much. The benefit is post-flip latency.
  Disable with `storage.snapshots.warm_cache: false` or
  `ALPHA_ENGINE_WARM_ENABLED=0`.
* Warming cannot fix the PSI target (< 5 %) here. The open option from
  P2 still applies: make cache keys snapshot-independent where an op's
  inputs did not change, using per-dataset input hashes instead of the
  snapshot id, so a flip that changes only some datasets keeps the long
  tail warm. Lower per-worker allocation (numpy-panel core, P3a) and a
  `MemoryHigh`-bounded daemon cgroup are the other levers. Re-measure on
  a quieter box.

## P3c: snapshot content identity in cache keys

Run on 2026-11-17 (evening). Change: the result-cache key holds the
snapshot's **content identity** (manifest format, `inputs_hash` of the
source tree, build code hash, config hash) instead of its id
(`ResultCache.data_id`; `daemon.cache_content_keys`, default on). A
rebuild over unchanged inputs and build code keeps every key, so the flip
no longer starts with a burst of misses. `sql` and `describe` name the
snapshot in their answers and keep the snapshot id. Any data or
build-code change still gives new keys.

The load-test flip (`build --skip-ingest`) is such a rebuild, but the
frozen golden snapshot was built by older code. Both runs therefore start
from a reflinked copy of `data_golden` rebuilt once with the current
code (`.loadtest_scratch/p3c-src`). The box was too busy for 30 agents:
the first 30-agent run aborted at build start (`MemAvailable` 1.9 GB <
2 GB), so both runs below use **20 agents**. Other settings are as
shipped. Raw results: `.loadtest_scratch/p3c-run20-{off,on}.json`.

Background during the runs: the live store's `lse_refresh.sh` (another
checkout) ran throughout. `/tmp` tmpfs held 6.1-6.2 of 7.7 GB. zram swap
held 13.9-14.3 GB of data (5.3-5.4 GB compressed). Idle `MemAvailable`
was 3.6-4.7 GB.

| metric | keys by snapshot id | **content keys (shipped)** |
|---|---|---|
| calls (20 agents, 420 s) / client errors | 2608 / 0 | 2675 / 0 |
| cache hit rate (whole run) | 70.6 % | 76.8 % |
| build start -> flip (incl. pre-flip warming) | 81.3 s (28 warmed) | 16.6 s (29 of 30 already present) |
| cache hits, first 60 s after flip | 141/325 (43 %) | 331/397 (83 %) |
| heavy p95, first 60 s after flip | 8.7 s | 0.13 s |
| PSI max: build start .. flip | 11.9 | 8.3 |
| **PSI max: flip .. +30 s** | **15.9** | **6.8** |
| **PSI max: flip +30 .. +90 s** | **14.0** | **2.5** |
| PSI max: cold 0-90 s / warm (90 s .. build) | 17.6 / 10.3 | 19.4 / 16.4 |
| heavy p95 / light p95 (whole run) | 3.23 / 0.52 s | 1.25 / 0.36 s |
| `MemAvailable` minimum | 2117 MB | 2127 MB |
| swap used end - start / max excursion | +1090 / +2584 MB | +1373 / +2890 MB |
| peak daemon tree PSS | 2379 MB | 2718 MB |

Findings:

* **The post-flip PSI peak drops to the steady-state level** (6.8 % and
  2.5 % against 15.9 % and 14.0 %), and heavy p95 improves, both over
  the whole run and right after the flip. The flip no longer costs a
  burst of misses or a 60 s warm-up.
* The pre-flip phases differ only by box noise. The variant's "warm"
  peak (16.4 %) was in the 90 s after the daemon `kill -9`, the
  restart's cold start, before any build.
* **Scope:** this helps every flip whose source tree and build code did
  not change. That covers rebuilds without ingest, publish/re-runs, and
  this load test. A daily refresh that rewrites prices changes
  `inputs_hash`, so those flips still start cold. Pre-flip warming
  (top-K) and the staged hand-over remain the mitigation there. Finer
  keys (per-dataset content hashes plus declared op inputs) would help
  only ops that read none of the refreshed datasets. Every heavy op reads
  prices, so that was not built.
