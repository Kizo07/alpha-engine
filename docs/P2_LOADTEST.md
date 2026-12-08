# P2 load test: snapshot warm-up and flip hand-over

Run on 2026-11-17 on the same dev box as P1 (24 logical cores, 15 GB RAM),
same driver (`scripts/load_test.py`, 30 agents = 30 stdio shims, 420 s,
1-5 s think time, `kill -9` of the daemon at 35 %, `build --skip-ingest`
flipping `current` at 60 %). Raw results: `.loadtest_scratch/p2run{1,2,3}.json`
(gitignored). The driver now also reports PSI maxima per phase
(`psi_max_by_phase`: cold 0-90 s / warm / 90 s after the kill / 90 s
after the flip), the columns of the P1 report.

## Environment (background memory use)

The box was busier than during P1:

* `/tmp` is a tmpfs holding a ~6.1 GB file (other work), i.e. RAM or swap.
* zram swap (`zstd`, 15.3 GB) was **nearly full**: 13.4-14.7 GB of data
  (5.5 GB of RAM after compression) before the runs, so new swap-outs
  spilled to the NVMe swap partition (283 MB -> 866 MB used over the
  session). `vm.swappiness=150`.
* Idle `MemAvailable` 5.5-6.2 GB; idle PSI `some avg10` 0-4.6 %.

## What P2 changed (shipped defaults)

1. **Builder pre-warm**: `build_snapshot` reads the new snapshot's hot
   files (panels, `catalog.duckdb`, the parquet behind the raw views and
   the LSE reads; `store.hot_files`) sequentially with
   `POSIX_FADV_WILLNEED`, paced at 400 MB/s, before it flips `current`:
   662-673 MB in 1.7 s per build.
2. **Daemon hand-over on a flip** (`daemon.on_flip`): a paced background
   warm-up of the new snapshot (200 MB/s, held while PSI > 10 %), then the
   forkserver re-preload once warm and at most one heavy worker runs
   (bounded at 20 s) instead of immediately; 60 s later the superseded
   snapshot's page cache is released with `POSIX_FADV_DONTNEED` (once no
   lease pins it).
3. **Incremental cold start**: the daemon no longer maps + faults all
   panels synchronously before serving; the same paced warmer runs in the
   background while the forkserver preloads.
4. **Warm-up admission window** (`warmup_s` 30 s, FIFO `warm_slots`):
   implemented, but **off by default** (`warm_slots = heavy_slots`) --
   see run 2.

## Results

| metric | P1 run 4 | P2 run 1 | P2 run 2 | **P2 run 3 (shipped)** |
|---|---|---|---|---|
| config | 4 slots | + warm window 2 slots / 45 s (unfair poll) | + window 2 slots / 30 s FIFO | window off |
| calls (30 agents, 420 s) | 4017 | 3805 | 3876 | **4022** |
| client-visible errors | 0 | 0 | 0 | **0** (13 intended sandbox refusals, 0 escapes) |
| daemon pids / max concurrent | 2 / 1 | 2 / 1 | 2 / 1 | **2 / 1** |
| results on new snapshot after flip+10 s | 1352/1352 | 1230/1230 | 1297/1297 | **1349/1349** |
| cache hit rate | 74.3 % | 73.8 % | 74.0 % | 74.4 % |
| PSI `some avg10` max: cold 0-90 s | 17.7 | 13.7 | 16.2 | **16.8** |
| PSI max: warm (90 s .. kill) | 6.8 | 5.5 | 4.3 | **2.4** |
| PSI max: 90 s after `kill -9` | 5.5 | 9.0 | 0.2 | **0.3** |
| PSI max: 90 s after the flip | 16.0 | 14.1 | 15.8 | **18.0** |
| idle baseline PSI max | 2.4 | 4.6 | 0.0 | 0.0 |
| swap used, end - start | +995 MB | +3346 MB | +553 MB | **+364 MB** |
| swap max excursion | +3028 MB | +4072 MB | +1872 MB | **+1716 MB** |
| `MemAvailable` minimum | 2951 MB | 3002 MB | 3554 MB | **3514 MB** |
| peak daemon tree PSS / RSS | 2613 / 3825 MB | 1952 / 2748 | 2322 / 3465 | 2784 / 4270 MB |
| peak RSS of the 30 shims | 740 MB | 751 MB | 751 MB | 740 MB |
| heavy worker private p95 / max | 295 / 435 MB | 309 / 368 | 318 / 398 | 303 / 352 MB |
| heavy queue wait p95 / max | 3.6 ms / 6.6 s | 3.0 s / 43.6 s | 2.9 s / 12.0 s | **2.4 ms / 6.7 s** |
| heavy latency p95 / max (client) | 1.60 / 10.1 s | 4.91 / 44.6 s | 5.57 / 14.2 s | **1.87 / 9.8 s** |
| light latency p95 / max | 0.29 / 6.4 s | 0.48 / 5.1 s | 0.28 / 3.2 s | **0.28 / 3.3 s** |

Latency per bucket, run 3: light reads p95 0.25 s; factor analysis /
backtests p95 2.5 s (max 9.8); sweeps / optimize / attribution / risk /
ML / spark p95 0.91 s; charts + sql p95 2.05 s. p50 is 3-7 ms everywhere
(cache hits).

## Findings

* **Correctness held in every run**: zero client-visible errors across the
  `kill -9` and the flip, exactly one daemon at a time, every result
  stamped with a snapshot that existed and all post-flip results on the
  new one. The P2 registry/adapter changes are invisible to clients.
* **Swap and the after-kill transient improved**: swap growth over the run
  fell from +995 MB to +364 MB and the max excursion from +3.0 to +1.7 GB;
  PSI after the daemon restart is ~0 (likely because the restarted daemon reads a page
  cache that was never dropped, and its start no longer faults all panels
  synchronously); steady state 2.4 % vs 6.8 %.
* **The cold-start and post-flip PSI peaks are not fixed** (16.8 % and
  18.0 % vs 17.7 % / 16.0 %; target < 5 %). The samples show why the
  pre-warm cannot fix them: PSI climbs while `MemAvailable` stays at
  4.6-5.9 GB and the hot files are already cached (the builder warmed
  662 MB in 1.7 s before the flip). The stalls come from the burst of
  cache misses -- every key is new after a flip or a cold start -- i.e. 4
  workers each allocating ~300 MB within a second, on a box where
  `swappiness=150` answers the allocation burst by swapping other users'
  anon pages to an almost full zram (and then NVMe) rather than by dropping
  page cache.
* **Limiting concurrency during warm-up does not help**: 2 slots for 30-45 s
  (runs 1-2) left the peaks at 13.7-16.2 % (within run-to-run noise) while
  tripling the heavy p95 (4.9-5.6 s) and, before the FIFO fix, starving
  single calls for up to 44 s (the first gate polled; newcomers won every
  freed slot). The window stays available (`daemon.warm_slots`) but is off
  by default.

## Open issues (P3 candidates)

* The miss burst itself: make cache keys snapshot-independent where an op's
  inputs did not change between snapshots (per-dataset input hashes instead
  of the snapshot id), so a flip does not invalidate the whole cache; or
  pre-compute the most requested heavy results on the new snapshot before
  the flip.
* Per-worker allocation: the numpy-panel functional core (P3) should cut
  the ~300 MB private per heavy call that the pandas pivots still cost.
* Re-measure on a quieter box (zram not full); the PSI target may also need
  a `MemoryHigh`-bounded daemon cgroup (systemd unit) rather than a
  shim-spawned daemon in the session scope, as here.
