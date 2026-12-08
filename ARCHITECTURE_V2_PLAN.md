# alpha_engine v2 — Architecture Plan (reviewed)

Status: BUILT (P0-P5, see §10 "Status as built") · REVIEWED · 2026-11-17 · draft → independent review (Fable 5.2, high) →
this revision. Scope: simplify with zero functionality loss; functional core;
spec/ontology driven; serve tens of concurrent AI subagents on this machine
(a single workstation: 24 logical cores, 15 GB RAM, one NVIDIA GPU).

---

## 0. Goals and non-negotiables

1. **No functionality loss** — every MCP tool (27), CLI command, factor source
   (7 incl. `thematic`), ext source (17), mart, library import surface used by
   other projects, and external contract (spark-mcp §15.2, Knowledge Plane
   hashes incl. `schema_hash`, `latest_refresh.json`). Proven by a golden corpus
   with a signed-off intended-diff register (§7).
2. **Tens of concurrent agents** without swap pressure, OOM, lock errors, or
   inconsistent data.
3. **Functional core** — pure, immutable, explicit inputs; I/O only in the shell.
4. **Spec-driven** — typed ontology + declarative datasets/sources/transforms;
   operations registered once, surfaced everywhere.
5. **Cheap extension** — new source/dataset/factor/analysis = spec + pure
   function + ≤1 integration test.

## 1. Current state — verified findings

(Draft findings fact-checked by the reviewer; corrections applied.)

| # | Finding | Evidence |
|---|---|---|
| F1 | Every agent spawns its own stdio MCP process. Consumers: several MCP clients (agent CLIs, quantflow, spark-mcp), each with its own launch config | client configs |
| F2 | Import ≈ 435–450 MB RSS (≈ 333 MB private-dirty), ~2 s warm; vectorbt alone +171 MB / +0.75 s | measured |
| F3 | One factor analysis peaks 2.36 GB. Breakdown: **CUDA context ~300 MB**, DuckDB→Arrow ~390 MB, six pandas pivots ~960 MB. Panels are 11808×517 (49 MB/field, ~293 MB for six fields) — data is small, overhead is not | measured |
| F4 | DuckDB single writer; builds must not overlap reads | README |
| F5 | **Bug, 3 tools**: `run_factor_analysis`, `run_momentum_backtest`, `run_param_sweep` fail on defaults under PIT (default start predates 1996 PIT coverage; retry only clips `end`); `run_param_sweep` has no `start` param, so a PIT sweep is unreachable | reproduced |
| F6 | **Two environments diverge materially**: MCP = conda py3.12, plotly 6.9, kaleido 1.4, skfolio 0.20; cron = .venv py3.13, plotly 5.24, kaleido 0.2.1, skfolio 1.0.5. The conda env is shared with other local tools | env inspection |
| F7 | 59 `load_config()` sites (44 are `cfg or load_config()` defaults) | grep |
| F8 | PIT wiring duplicated (mcp_server ×6, cli ×3, viz ×2, spark_bridge, factor_lab). Tool *methods* are genuinely distinct (Brinson ≠ factor regression; FF time-series `risk_decompose` ≠ cross-sectional `portfolio_risk_decomposition`) | grep |
| F9 | 1488 + 576 LOC hand-wired surfaces; 25 ad-hoc `json.dumps`; three error styles (raise / plain string / JSON) | wc, grep |
| F10 | vectorbt unpin chain; PyPortfolioOpt + skfolio + cvxpy; `run_sma_cross` un-wired; dbt = 17 models via subprocess (no import cost) | pyproject, grep |
| F11 | Chart export lock is process-wide; under kaleido 1.4 (MCP env) each export launches Chromium: 1.7–1.85 s vs 0.07–0.10 s with `kaleido.start_sync_server()` | measured |
| F12 | 30 backup dirs = 3.5 GB, created by `ingest_lse.py:140` every build day; 24 modified + 5 untracked files | du, git |
| F13 | 339 test functions / 38 files, mostly unit-level | grep |
| **F14** | **Every read connection creates a numba CUDA context** (`catalog._connect_ro` → `perf.tune_duckdb_connection` → `hardware_profile()` → `gpu_available()`): +300 MB RSS, +194 MiB VRAM per process | perf.py:20-37, 109-118 |
| **F15** | **Thread/memory oversubscription**: every DuckDB connection gets `threads=24` and `memory_limit` = 35 % of available RAM (~3.3 GB) per process; `apply_thread_env` has no callers; RF uses `n_jobs=-1` | perf.py, ml.py:57 |
| **F16** | **Refresh pipeline is failing its freshness contract**: 18:00 LSE job ran 17.6 h (11-15) and 2 h 08 (11-16); the 19:00 daily job hit `flock -n` and skipped with exit 0 both days; `latest_refresh.json` last written 11-14; 11/23 datasets stale; weekly ext job has no timer | logs, systemctl |
| **F17** | **Current backtest numbers disagree across engines**: momentum 126/20 from 2015 → vectorbt runner CAGR 58.0 % vs same weights through `run_weighted` 38.7 % vs sweep kernel 41.7 %; a PIT run from 2010 reports $1M → ~$1.2B. Likely `from_signals(size=np.inf, cash_sharing=True)` (`vectorbt_runner.py:92-103`) is not equal-weight top-N (mechanism inferred, divergence measured) | reviewer measurement |
| **F18** | Cache-hostile semantics: wall-clock windows (`mcp_server.py:1058,1238`; `spark_bridge.py:365,582`; `catalog.py:380`); chart/report tools write fixed `{stem}.png` names into caller dirs (concurrent overwrite) | code |

Keep (already good): guarded writes, fail-loud PIT with stamps, t+1 labels,
dataset YAML specs + JSON-LD, pure parsers, numba sweep kernels, KB hashing
with cross-implementation vectors, freshness contract.

## 2. Language / runtime decision

**Stay on Python. No rewrite in another language.** (Reviewer concurs.)
Measured costs are architectural (process-per-agent, CUDA probe, oversubscribed
pools, re-pivoting, Chromium-per-export), not interpreter-bound. The quant stack
that must not regress (cvxpy, skfolio, scikit-learn, numba/CUDA, deer-flow hash
port) is Python. Compute core = **numpy 2-D + numba** on dense date×ticker
matrices; **Polars/DuckDB for ingest and relational work** only. Port a kernel
to Rust (PyO3) only if a profiled hot spot demands it.

Unify on **one uv env (py3.13)** for alpha_engine: daemon, CLI, cron, CI. The
conda env is *not* removed — other local tools still use it; alpha_engine
just stops using it.

## 3. Target architecture

```
  datasets/*.yaml  sources/*.yaml  transforms/*.yaml        core/ontology.py (frozen Pydantic:
  (existing specs) (new, declarative) (SQL + constraints)    entities, ErrorKind, basis stamps, op I/O)
          │               │                 │                         │
          ▼               ▼                 ▼                         ▼
   ┌──────────── SHELL ────────────┐                        @op registry (name → pure fn,
   │ fetch engine (guarded, rate-  │                        I/O models, cost class, cacheable,
   │ limited, per-source severity) │                        pit policy, profile)
   │ snapshot builder → panels     │                                │
   └──────────────┬────────────────┘                                ▼
                  ▼                                   alpha-engined (systemd user service)
   data/snapshots/<id>/  ← reflinks of parquet        ├ existing FastMCP object, Unix socket / token
     marts.duckdb, panels/*.npy, manifest.json        ├ heavy-op semaphore, fork-per-heavy-call
   data/current → <id>                                ├ single-flight + hash-named result files
                                                      └ ops.jsonl telemetry
                                                                │
   stdio shim (`python -m alpha_engine.mcp_server`, ~40 MB) ────┘  ← all existing MCP consumers unchanged
   CLI · spark adapter · KB projection · read-only snapshot access for scripts
```

### 3.1 Ontology: typed Python, not LinkML

The reviewer showed LinkML would not generate the parts that matter here (MCP
tools, CLI, assertion SQL, schema.org DataCatalog) and risks `schema_hash`
continuity. So:

- **`core/ontology.py`** — frozen Pydantic models for entities (Instrument,
  Universe, Membership, Snapshot, Signal, Strategy, Portfolio, Experiment),
  `ErrorKind`, the full basis/stamp vocabulary (`sp500-pit | snapshot |
  snapshot-fallback | prices-availability | caller-list-unvalidated`,
  `pit_tail_provisional`, `pit_window_truncated_to`, `tradability_mask`,
  `sector_basis`, `member_counts`) and every op's request/response model.
  FastMCP derives JSON Schemas from these directly.
- **Keep `datasets/*.yaml` + `_schema.json` as-is** (JSON-LD emitter unchanged).
  Invariant test: every spec's `schema_hash` is unchanged.
- **Add YAML only where it removes code**: `sources/*.yaml` (fetch: URL,
  parser ref, cadence, rate limit, severity, output dataset) and
  `transforms/*.yaml` (SQL, inputs, constraints with `block`/`warn` severity).
  Python-constructed datasets (e.g. `thematic`) declare a `python:` builder.
- **`@op` registry** — one decorator: name, request/response models, cost
  class, `cacheable`, `pit` policy (`required | fallback_with_warning | none` —
  `universe_members_as_of` and `cross_section_returns` keep their current
  semantics), profile (`research | spark | admin`). MCP tools, CLI subcommands,
  docs and the `describe` op are generated from it at runtime. No codegen dir.

### 3.2 Data plane: immutable snapshots, cheap on btrfs

```
data/landing/<source>/...      append-only fetches, content-hash dedupe
data/snapshots/<ts>-<hash>/
   parquet/ (reflinks/hardlinks of immutable source files — near-zero space)
   marts.duckdb                materialised marts only
   panels/{adj_close,close,open,high,low,volume,membership}.npy   dense float64, mmapped
   meta/ lse/ ext/             (reflinked) — all inputs ops read live in the snapshot
   manifest.json               versions, coverage, schema hashes, code+config hash
data/current → snapshots/<id>  atomic swap after assertions pass
```

- Builder never mutates `current`; failed build ≠ broken store. Per-source
  tolerance preserved: a failed source carries its previous file forward
  (warn), blocking constraints stop the swap.
- Readers: read-only, no locks; builds never degrade reads (fixes F4).
- Panels written **once per build**; loaders (`adj_close_matrix`,
  `close_matrix`, `load_price_panels`) just mmap (fixes F3's ~1.3 GB of pivots).
- Retention: last 7 + month-ends, with size caps on landing, snapshots,
  artifacts, cache, logs. Ad-hoc yfinance backups stop (F12).
- **dbt stays** for now (subprocess, no import cost); replacing it with a spec
  transform runner is optional and last (P5).

### 3.3 Functional core

1. `core/` has no I/O, no `load_config`, no global state (import-linter).
2. Inputs: frozen models + read-only numpy views; `cfg` passed explicitly from
   the shell (removes 44 `cfg or load_config()` defaults gradually).
3. Errors as values: `ErrorKind` + message + stamps; adapters render. Spark
   adapter still **raises** `ValueError` (its contract).
4. Composition: `evaluate_signal = tearsheet ∘ quantile_bt ∘ ic ∘ neutralize ∘ normalize ∘ signal`.
5. PIT/look-ahead enforced once in the snapshot reader (`AsOf` resolved from
   the snapshot, never wall clock — fixes F5 class and F18 windows).
6. Expression DSL keeps its grammar/whitelist; evaluates on numpy panels
   (numba for rolling windows incl. `_ts_slope`).
7. **One backtest engine** (numba kernels generalised: weighted, top-N,
   signal/SMA-cross, costs, purge/embargo, CPU default, CUDA opt-in) — only
   after F17 is resolved and signed off. Then remove vectorbt/backtesting.py.
8. **Optimizer**: re-implement the PyPortfolioOpt formulas in cvxpy (parity
   tol 1e-6 on weights); keep skfolio for HRP. Then drop PyPortfolioOpt.
9. `viz.py` split into pure figure builders + renderer, **behind an
   `alpha_engine.viz` facade** (imported by report-forge, Concentration_Research
   v1–v3, concentration-econophysics, quantflow skill). `backtest/metrics.py`
   path stays importable.

### 3.4 Runtime for many agents

- **`alpha-engined`** (systemd user service, `Restart=always`,
  `MemoryHigh=6G`, `MemoryMax=7G`; build unit gets its own limits) serves the
  **existing FastMCP object** on a Unix socket (or loopback + token).
- **stdio shim**: `python -m alpha_engine.mcp_server` becomes a ~40 MB proxy
  with reconnect, so existing MCP client configs need no change and
  daemon restarts don't kill agent sessions.
- **Concurrency**: one heavy-op semaphore sized by measurement; each heavy call
  runs in a **fresh fork from a forkserver** (memory returned on exit, hard-kill
  timeouts possible). Light ops run in-process. Thread caps per worker
  (DuckDB, BLAS, numba = cores / concurrent heavy ops).
- **No async job system, no GPU admission** — every analytic op measured
  0.1–3 s; a 400-combo sweep is 0.12–0.21 s on CPU vs 1.4 s on CUDA (re-JIT).
  Revisit only if a measured p95 > 30 s.
- **Cache**: in-memory single-flight + hash-named result files. Key =
  `sha256(op, canonical(params), snapshot_id, code_hash, config_hash)`. Never
  cache errors or freshness. Snapshot pinned at admission; optional
  `snapshot_id` param; GC skips pinned snapshots.
- **Artifacts** content-addressed under `data/artifacts/<hash>/`, then copied
  to caller paths (fixes concurrent `{stem}.png` overwrite). Kaleido via
  `start_sync_server()` in the renderer; drop the global lock.
- **`sql` op**: read-only, `enable_external_access=false`,
  `lock_configuration=true`, timeout, row cap (prevents reading
  arbitrary local files such as credential stores via `read_text`/`COPY`).
- **Tool profiles** (`research | spark | admin`) instead of a merged mega-tool
  surface; keep task-named tools, add `describe` and `sql`. Budget: research
  profile `tools/list` ≤ 4k tokens (today 28.5k chars ≈ 7k). Write ops
  (`refresh_data`, build) only in `admin`.
- **Telemetry**: `ops.jsonl` (op, caller, params hash, snapshot, cache hit,
  queue ms, run ms, peak RSS) — added in P0 so sizing uses real data.

### 3.5 Contracts (unchanged externally)

- spark §15.2 `run_backtest` / `causal_test` / `risk_decompose`: same names,
  payloads, raise-on-violation.
- KB: `kb_hashing` byte-identical; `knowledge_commit` = projection from
  provenance `{op, params, snapshot_id, code_hash, env}`; `vintage` semantics
  preserved (currently mtime-based — keep or migrate with KB-side agreement).
- `latest_refresh.json`: same schema incl. step exit codes; written on
  success, failure **and** skip.
- CLI: all subcommands incl. `status`, `report`, `demo --rf`; exit codes kept.

## 4. Functionality preservation map (corrected)

| Area | Disposition |
|---|---|
| 27 MCP tools | All kept by name, generated from `@op`; split into profiles. New: `describe`, `sql`. |
| Data reads | `get_*` tools share one snapshot reader; keep tail-N per group, limit clamps (5000/2000), weekday filter on LSE reads. |
| Methods | Brinson and factor-regression attribution stay separate ops; FF time-series vs cross-sectional risk stay separate. |
| Backtests | `run_momentum_backtest`, `run_backtest` (spark), `run_param_sweep` (+ new `start`), CLI `demo [--rf]`, `run_weighted`, `run_sma_cross` → one engine after F17 sign-off. |
| Optimizers | MVO / BL (cvxpy re-impl, parity tol), HRP + `optimize_skfolio` (skfolio), equal weight. |
| Factor research | `run_factor_analysis`, CLI `factor-report`, `FactorRegistry` YAML, ML scores — unchanged semantics. |
| Sources | 7 factor (incl. `thematic` via `python:` builder) + 17 ext + price leg (LSE → yfinance → Stooq) as `sources/*.yaml`; parsers unchanged. |
| Viz | Facade keeps all builders/themes; `chart_*`, `render_report`, CLI `report`. |
| Library API | `Portfolio`, `FactorRegistry`, `run_weighted`, `optimize_skfolio`, `viz.*`, `backtest/metrics.py` stay importable. |
| Scripts | staleness/freshness reports kept as scripts. |
| CI | Move to py3.13 + kaleido 1 (needs Chrome install step). |

## 5. Extensibility recipe

| Add… | Steps |
|---|---|
| source | `sources/x.yaml` + pure parser + dataset spec |
| mart | `transforms/x.yaml` (or dbt model until P5) |
| factor | expression string in `FactorRegistry` or pure function |
| analysis | pure function + `@op(...)` decorator → MCP/CLI/schema/cache/telemetry free |
| universe | universe source + membership transform. Note: price store holds 517 tickers vs 1209 ever-members — full PIT coverage needs a delisted-ticker backfill first |

## 6. Dependency diet (after parity)

Remove from alpha_engine: vectorbt, backtesting, PyPortfolioOpt, plotly<6 and
kaleido 0.2 pins. Optional later: dbt-duckdb. Keep: numpy, numba, polars,
duckdb, pyarrow, scipy, scikit-learn, cvxpy, skfolio, plotly 6, kaleido 1,
fastmcp, pydantic, requests, lxml, openpyxl, xlrd, yfinance.

## 7. Phases (re-sequenced: multi-agent win first)

| Phase | Size | Content | Exit criteria |
|---|---|---|---|
| **P0 Quick wins + truth** | S | Remove CUDA probe from read path (F14); cap DuckDB threads/memory and call `apply_thread_env` (F15); kaleido `start_sync_server` (F11); lazy-import vectorbt; fix F5 in 3 tools + add sweep `start`; fix refresh scheduling — one ordered unit or `flock -w`, contract written on every outcome, install weekly timer (F16); stop daily backups (F12); commit/shelve WIP; `ops.jsonl` telemetry. **Investigate F17** and build the **intended-diff register**. Record goldens in *both* envs with frozen clock, diff them, then unify on the uv env | Re-measured F2/F3/F14 (target heavy-call peak < 1 GB); freshness contract current for 3 consecutive days; intended-diff register signed off by owner |
| **P1 Daemon + snapshots + panels** | M | Snapshot builder (dbt still inside), reflinked parquet, `.npy` panels written at build end, loaders mmap them; `alpha-engined` serving existing FastMCP object; stdio shim with reconnect; heavy-op semaphore + fork-per-heavy-call; single-flight cache; content-addressed artifacts; `sql` op | Load test 30 simulated agents: zero client errors across a daemon restart and a `current` flip mid-load; memory PSI `some avg10` < 5 %; p95 per op class recorded; no swap growth |
| **P2 Registry + ontology** | M | `core/ontology.py`, `@op` registry, generated MCP/CLI from it, profiles, uniform error rendering (spark still raises) | Golden parity (modulo signed diffs); research-profile `tools/list` ≤ 4k tokens; `schema_hash` invariants hold |
| **P3 Functional core (selective)** | M–L | Explicit cfg; single PIT/AsOf reader; unified numba backtest engine; cvxpy MVO/BL; viz facade split. Port only modules touched or profiled hot; delete their unit tests as each is ported | Per-op parity within declared tolerances; vectorbt/backtesting/PyPortfolioOpt removed |
| **P4 Declarative ingest** | M | `sources/*.yaml` + generic fetch engine; landing zone with dedupe; per-source block/warn severity | Snapshot built from new ingest = old (row-level diff) |
| **P5 (optional) dbt replacement** | M | Spec transform runner if dbt is still a pain | Row-level equality with dbt-built marts |

## 8. Testing (minimal, integration-first)

1. **Golden corpus** through MCP/CLI on a frozen snapshot with frozen clock;
   tolerances per field; intended-diff register. Figures compared as figure
   JSON, not pixels.
2. **One generated contract test** — every `@op` example validates against
   its response model.
3. **Invariants kept**: t+1 / no look-ahead, PIT no-future-read,
   `hash_vectors.json`, `schema_hash` stability, failed build leaves `current`.
4. **Load test** (P1 exit).
5. Delete implementation-coupled unit tests as modules are ported (not
   deferred to the end).

## 9. Risks

| Risk | Mitigation |
|---|---|
| Golden corpus freezes wrong numbers (F17) | Intended-diff register signed before recording |
| Env unification changes behaviour (F6) | Goldens recorded in both envs and diffed first |
| Daemon restarts drop sessions | stdio shim with reconnect; stateless daemon |
| Memory pressure under load | systemd MemoryHigh/Max, fork-per-heavy-call, PSI-based exit criteria |
| Snapshot disk growth | reflinks + retention + size caps |
| cvxpy re-impl drifts from PyPortfolioOpt | 1e-6 weight-tolerance parity on corpus |
| Downstream projects import `viz` / `metrics.py` by path | facade + path kept; smoke-import those projects in CI |
| `sql` op escapes sandbox | `enable_external_access=false`, `lock_configuration` |
| Unverified: URL-based MCP entries / mcp-remote reconnect | shim approach avoids depending on either |

---

## 10. Status as built (2026-11-17, branch `v2/architecture`)

All phases P0-P4 shipped, then P5 as bug fixes + finishing; the optional
dbt replacement was **not** built (dbt stays, subprocess, no import
cost). Gates at P5: golden 160/160 in-process and `GOLDEN_VIA=daemon`;
offline suite green (`-m "not network and not golden"`).

| phase | shipped | deviations from the plan | residual |
|---|---|---|---|
| **P0** quick wins + truth | no CUDA probe on reads (F14), per-process DuckDB/BLAS/numba caps (F15), lazy imports (import 436 -> 207 MB), kaleido sync server (F11), F5 fixed in 3 tools + sweep `start`, one ordered daily pipeline with contract on every outcome + weekly ext timer (F16), backups opt-in + `prune_backups.sh` (F12), `ops.jsonl`; F17 root-caused (vectorbt runner held a single name), all momentum paths on one numba engine; golden corpus (uv + conda) + intended-diff register | env unified on uv py3.13 in P3a rather than P0 (after the conda/uv diff was recorded) | the LSE vault answers 410 on `/ref/financial_reports`, `/ref/stock_fundamentals`, `/ref/insider_trades` since ~2026-10-24: fail-fast now, but the sources report failed until the owner lists them in `ext_data.lse.disabled_endpoints` or the vendor restores them |
| **P1** snapshots + daemon | immutable reflinked snapshots, mmapped panels, atomic `current`, leases + GC; `alpha-engined` (FastMCP over a Unix socket), stdio shim with reconnect/in-process fallback, fork-per-heavy-call from a forkserver, single-flight result cache, content-addressed artifacts, sandboxed `sql` | memory gate on `MemAvailable` in addition to slots | load test: zero client errors across a daemon kill and a flip, but memory PSI `some avg10` peaks 17-22 % on a cold start (box with full zram) against the < 5 % target |
| **P2** registry + ontology | `core/ontology.py`, `@op` registry (29 ops), generated MCP/CLI/`describe`, profiles (research `tools/list` 15.7k chars ~3.9k tokens), `error_kind` on every error, pre-flip warming, staged forkserver restart | `all` profile kept as the default (byte-identical historical surface) | cold-start PSI peak unchanged (page-cache faults of the working set, not allocation) |
| **P3** functional core | explicit frozen config, AsOf reader + runtime PIT policy, F18 (no wall clock in ops), numba SMA-cross, cvxpy MVO/BL (0.0 max weight diff), viz package behind the facade; vectorbt/backtesting/PyPortfolioOpt removed (204 -> 162 locked packages); shared kaleido renderer for forked workers; cache keyed by snapshot *content* identity | purity enforced by `test_purity` instead of import-linter | **renderer trade-off**: one shared browser saves ~650-750 MB PSS under concurrent PNG exports but serialises them (2.1-2.5 s vs 1.8-1.9 s per call); **daily cold flips**: content keys keep the cache warm only when inputs are unchanged, a daily price refresh still flips cold (post-flip PSI ~15-20 % for ~90 s; top-K warming helps latency, not PSI) |
| **P4** declarative ingest | 26 `sources/*.yaml` + one fetch engine (retry/breaker/budget/rate limit/UA policy), landing zone with dedupe and offline replay, block/warn severity gate on publish; byte parity with the legacy fetchers on recorded payloads | -- | found six ext datasets empty in the live store (fixed in P5) |
| **P5** fixes + finishing | `cftc` (legacy COT report), `finra_si` (API field rename), `pageviews` (date format, company articles), `edgar` (universe walk, 404s, typing, refresh), `form4` (raw XML instead of the XSL view, window + incremental), `thirteenf` (`reportDate`, CIKs, value units) verified live; graceful daemon SIGTERM (drain, kill workers, remove sockets, exit 0; `KillMode=mixed`); the 4 long-standing offline failures fixed (tests imported the live checkout; weekend date; as-of-aware reconciliation); README, `docs/CUTOVER.md` | -- | LSE price leg holds <= 5 names/day before 2003-09; its 9 isolated bad prints (closes <= 10 % of both neighbours that revert, 0.01-0.51, 2007-2010) are dropped in the raw `prices` view (owner-approved, `origin.bad_prints`; staging, marts and panels agree, golden diffs registered as P5); ~20 other one-day artefacts (spike-ups such as BRK-B 1813 / TEL 1000, unadjusted splits/spin-offs) remain and the reconciliation test skips moves > +100 %; FINRA has no rows for `BRK-B`/`BF-B`; Vanguard 13F is 13F-NT only |

Owner decisions still open before/at cutover: the LSE dead endpoints
(disable vs wait) and the PSI target (accept peaks on a cold start/daily
flip, or move the daemon's working set to a quieter box / smaller panels).
