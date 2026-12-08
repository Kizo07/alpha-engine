> **Historical (superseded by v2).** Kept for reference only; the current design is [README.md](README.md) and [ARCHITECTURE_V2_PLAN.md](ARCHITECTURE_V2_PLAN.md).

# Alpha Engine — YAML-Spec-Driven Datasets with schema.org + dbt

Date: 2026-08-14 · Status: **IMPLEMENTED & RE-REVIEWED** (v3)
Review 1 (plan): approve-with-changes; critical fixes C1/C2 and important
fixes I1–I6 incorporated and shipped.
Review 2 (post-implementation): approve-with-changes; all findings fixed:

- CRITICAL: staging relations were silently skipped by the column-contract
  check (`_relation_for` mapped them to `main.*` while dbt creates
  `staging.*`) — fixed via explicit `staging.` prefixes in staging specs +
  layer-based schema inference; missing relations now surface as problems.
- Contract check wired into `alpha-engine build` (fails on violations;
  distinguishes "cannot verify" from "verified").
- Identifier hardening: regex patterns on `origin.view` / `origin.model` /
  `origin.location` in `_schema.json`; view name quoted in DDL.
- `_connect_ro` broadened to `duckdb.Error` (graceful degradation while
  dbt holds the write lock).
- `stg_prices` dedup now prefers `source='yahoo'` on (ticker, date) ties
  (stooq rows are unadjusted; alphabetical order had them winning).
- `constraints.unique` now emits generated dbt `unique` tests (was dead).
- dbt source freshness executed in the build path (was dead config).
- Relationships singular test: returns_daily (ticker,date) ∈ stg_prices.
- run_dbt: TimeoutExpired handled; `--target-path`/`--log-path` overrides
  for test isolation (dbt artifacts no longer written into the repo by tests).
- Momentum reconciliation covers mom_63d/126d/252d; JSON-LD emits creator;
  ref() regex accepts double quotes; staging specs moved to
  `datasets/staging/` (was under `mart/`).

Implementation notes (deltas vs plan):
- Raw views project the full spec column contract in spec order; spec columns
  missing from legacy parquet (e.g. `source`) are NULL-cast (§5).
- Spec file locations are resolved against the configured data root, making
  synthetic test stores work unmodified (§5).
- dbt schema naming uses a custom `generate_schema_name` macro so relations
  land in exactly `staging.*` / `marts.*` (§7).
- Review I1 momentum-convention divergence is asserted by design in tests:
  exact match on gap-free series, documented divergence on gapped ones.

## Review outcome & amendments (v2)

- **C1 (critical) — DuckDB single-writer lock:** all read paths
  (`catalog.py`) switch to `read_only=True` connections; `_ensure_views` is
  removed from read paths (view creation moves to explicit build/sync);
  `dbt build` is the sole writer and must not overlap MCP activity
  (documented). Read-only connections may fail while dbt writes — callers
  degrade gracefully to empty results.
- **C2 (critical) — spec↔SQL authority enforcement:** tests now assert exact
  column set/order/dtype via `PRAGMA table_info` for every built relation;
  `datasets sync` fails on any `.sql` model without a matching spec
  (unmanaged models); spec `depends_on` must equal the `ref()` set used in
  the model SQL.
- **I1:** `momentum_scores` documented as informational with a stated
  convention (trailing trading-row log-return compounding); reconciled
  against pandas on gap-free synthetic data in tests.
- **I2:** ingest records per-row `source` (`yahoo`/`stooq`); staging
  backfills `'yahoo'` for legacy parquet; mart spec surfaces the caveat
  (Stooq rows are unadjusted).
- **I3:** dbt-duckdb installed into the same conda env, duckdb version
  aligned by pip; CI covers.
- **I4:** `date` and `volume` map to `urn:alpha-engine:*` (schema.org
  properties removed — no honest match); mart JSON-LD `distribution` points
  at the DuckDB relation, not a parquet path.
- **I5:** spec `constraints` are contract documentation + dbt-test source
  only (views carry no DDL constraints) — stated in `_schema.json`.
- **I6:** per-spec `version` field (recorded in JSON-LD and dbt `meta`);
  migration steps extended with read-only switch, `quotes_latest` ↔
  `latest_quotes` reconcile, and a conventions section (§13).

## 13. Conventions (binding documentation)

- Dates are naive (timezone stripped at ingest); no DST handling.
- `returns_daily.ret_1d` = `adj_close / lag(adj_close) - 1`; first row per
  ticker is dropped (null return).
- `momentum_scores.mom_Nd` = compounded `ret_1d` over the trailing **N
  trading rows** (row-based window, calendar gaps ignored) — matches the
  Python `price/price.shift(N) - 1` only on gap-free series; the mart is
  informational, backtests remain authoritative.
- Tickers are dash-normalized (`BRK-B`); Stooq-sourced rows carry
  `source='stooq'` and **unadjusted** `adj_close` (≈ `close`).

## 1. Goals

1. **Every dataset is declared in a versioned YAML spec** — the single source of
   truth for identity, physical location, schema, constraints, refresh, and
   lineage. Code reads specs; specs drive DuckDB DDL and dbt configuration.
2. **schema.org alignment** — datasets and columns carry semantic metadata
   (schema:Dataset envelope, schema:PropertyValue for variables,
   schema:Corporation.tickerSymbol for instruments) and a machine-readable
   JSON-LD data catalog can be emitted on demand.
3. **dbt transformation layer** — dbt (dbt-duckdb adapter) owns all
   raw → staging → mart SQL, with dbt tests as the data-quality gate.
4. **Backward compatible** — existing Python API (`catalog.py` functions),
   MCP tools, and CLI keep working; they are re-pointed at dbt marts with
   fallback to raw views.

## 2. Non-goals (this phase)

- No new data sources (SEC EDGAR, fundamentals) — specs must make adding them
  cheap, but no new ingest is implemented now.
- No point-in-time universe (survivorship fix) — unchanged.
- No orchestration engine (Airflow/dagster); a single `alpha-engine build`
  command chains ingest → views → dbt for now.

## 3. Current state

- Raw data: `data/prices/{TICKER}.parquet` (OHLCV + adj_close + dividends +
  splits), `data/meta/universe.parquet`, `data/meta/ticker_stats.parquet`.
- DuckDB catalog (`data/catalog.db`) holds hand-written views over those files.
- Transformations (returns matrices, momentum scores) are computed ad hoc in
  Python inside backtests/optimizers — not persisted, not tested as data.

## 4. Target architecture

```
datasets/                          # single source of truth (YAML specs)
  _schema.json                     # JSON Schema validating every spec file
  raw/
    prices.yaml                    # file-backed raw dataset + ingest binding
    universe.yaml
    ticker_stats.yaml
  mart/
    stg_prices.yaml                # dbt model dataset
    stg_universe.yaml
    stg_ticker_stats.yaml
    returns_daily.yaml
    momentum_scores.yaml
    quotes_latest.yaml
dbt_alpha/                         # dbt project (transformation layer)
  dbt_project.yml
  profiles.yml                     # duckdb profile (path via env var)
  models/
    staging/stg_*.sql              # cast, rename, dedup, normalize tickers
    marts/*.sql                    # returns_daily, momentum_scores, quotes_latest
    staging/schema.yml             # GENERATED from specs (do not hand-edit)
    marts/schema.yml               # GENERATED from specs
src/alpha_engine/datasets.py       # spec loader/validator, DuckDB DDL,
                                   # dbt yaml generator, JSON-LD catalog
```

Data flow:

```
yfinance/stooq ──ingest──> parquet ──spec DDL──> duckdb raw views
                                        │
                                        ▼
                              dbt sources (raw views)
                                        │  dbt build (staging → marts)
                                        ▼
                    duckdb tables: staging.*, marts.*
                                        │
                                        ▼
                catalog.py / MCP tools / CLI / backtests (read marts)
```

## 5. Dataset spec format

One YAML file per dataset. Validated against `datasets/_schema.json`.

```yaml
# datasets/mart/returns_daily.yaml
dataset: returns_daily
layer: mart                       # raw | staging | mart
description: >
  Daily simple returns from adjusted close prices, per ticker.
origin:
  kind: dbt                       # file | dbt
  model: marts.returns_daily      # dbt relation producing this dataset
  depends_on: [stg_prices]
refresh: on_build                 # manual | on_ingest | on_build
schema_org:
  type: Dataset
  name: "Alpha Engine — Daily Returns (US Equities)"
  keywords: [finance, equities, returns, us-market]
  license: "https://creativecommons.org/licenses/by/4.0/"
  temporal_coverage: dynamic      # resolved from data at catalog time
  spatial_coverage: "US"
  creator:
    type: Organization
    name: alpha-engine
  is_based_on: prices
columns:
  - name: date
    dtype: DATE
    constraints: {not_null: true}
    tests: [not_null]
    description: Trading date
    schema_org:
      type: PropertyValue
      property_id: "https://schema.org/dateModified"   # overridden below
  - name: ticker
    dtype: VARCHAR
    constraints: {not_null: true, unique_with: [date]}
    tests: [not_null]
    description: Instrument ticker, dash-normalized (BRK-B)
    schema_org:
      type: PropertyValue
      property_id: "https://schema.org/tickerSymbol"
  - name: ret_1d
    dtype: DOUBLE
    constraints: {}
    tests: []                      # returns may legitimately be extreme
    description: Simple daily return adj_close/adj_close_prev - 1
    schema_org:
      type: PropertyValue
      property_id: "urn:alpha-engine:ret_1d"   # namespaced (no schema.org prop)
```

Raw datasets additionally carry an `ingest` binding:

```yaml
origin:
  kind: file
  location: data/prices/*.parquet
  format: parquet
  view: prices                    # duckdb view name created over the glob
ingest:
  tool: alpha_engine.ingest.ingest_tickers
  cadence: daily
```

Spec authority rules:

- DuckDB raw views are created **only** from raw specs (replaces hand-written
  `build_views`).
- dbt `schema.yml` files (sources + tests + docs) are **generated** from specs
  by `alpha-engine datasets sync`; hand edits are overwritten. The SQL model
  files themselves remain hand-written dbt SQL (dbt's idiomatic layer), but
  must declare the same relation name as the spec.
- A pytest test asserts spec ↔ dbt model ↔ actual DuckDB relation consistency.

## 6. schema.org mapping rationale

schema.org has **no native OHLCV vocabulary**; the honest, standards-friendly
approach:

| Engine concept | schema.org mapping |
|---|---|
| Dataset (any layer) | `schema:Dataset` (name, description, keywords, license, creator, temporalCoverage, spatialCoverage, isBasedOn, distribution → parquet path) |
| Column / variable | `schema:PropertyValue` in `variableMeasured`, with `propertyID` = schema.org URL **where a property exists** (`tickerSymbol`, `volume`, `date`) |
| OHLCV-specific columns | `propertyID` under our own namespace (`urn:alpha-engine:adj_close`) — no false schema.org claims |
| Instrument universe | `schema:Corporation` per ticker (`tickerSymbol`, `name`); dataset-level `about` |
| Column dtype | `schema:DataType` equivalents (Date → `schema:Date`, DOUBLE → `schema:Number`, VARCHAR → `schema:Text`) |

`alpha-engine datasets catalog` emits `data/meta/catalog.jsonld` — a
`schema:DataCatalog` containing one `schema:Dataset` node per spec with
resolved temporal coverage. Future: FIBO mapping for serious financial
semantics (documented as future work, not now).

## 7. dbt layer design

- Adapter: **dbt-duckdb**; profile `alpha_engine` → `data/catalog.db`
  (path overridable via `ALPHA_ENGINE_DB` env var; CI uses a temp copy).
- Sources: the spec-created raw views (schema `main`).
- Staging (`staging` schema): type casts, column ordering, ticker
  normalization (`.`→`-`), dedup by (ticker, date), null-close filtering.
  View materialization (cheap, always fresh).
- Marts (`marts` schema), tables materialized on build:
  - `returns_daily` — per-ticker daily simple returns from adj_close
    (window LAG), plus cumulative lookback returns used by momentum:
    `ret_63d`, `ret_126d`, `ret_252d` (rolling SUM of log returns for
    numerical stability, exponentiated back).
  - `momentum_scores` — long-format momentum factor (date, ticker,
    mom_63d, mom_126d, mom_252d, rank_126d) derived from returns_daily.
  - `quotes_latest` — latest quote per ticker (QUALIFY row_number).
- dbt tests (generated from spec constraints):
  - `not_null` on keys, `unique` combination (ticker, date) via
    custom generic test `unique_combination` (tests/generic/),
  - relationships: returns_daily.ticker ∈ stg_prices.ticker,
  - accepted ranges: `ret_1d` finite (no Inf/NaN) — custom singular test;
    prices positive — generic `not_negative`,
  - source freshness config on prices view (warn after 4 trading days).
- Backfills: full-refresh rebuilds marts from raw parquet — idempotent.

## 8. Integration with existing code

- `catalog.py`: `adj_close_matrix` / `close_matrix` / `price_history` /
  `latest_quotes` gain mart-first read paths (e.g. quotes via
  `marts.quotes_latest`, falling back to raw view if dbt hasn't run).
  Momentum backtests keep in-Python computation (vectorbt needs the wide
  matrix anyway) but `momentum_scores` mart makes the factor inspectable
  via SQL/MCP.
- `mcp_server.py`: `engine_status` reports dbt state (marts present,
  row counts, last build); no tool signature changes.
- `cli.py`: new commands
  - `alpha-engine datasets list|validate|sync|catalog`
  - `alpha-engine build` → ingest (optional --skip-ingest) + raw views
    + `dbt build` + JSON-LD catalog emission.
- `config.py`: `load_config` unchanged; dbt paths under new keys
  `datasets_dir`, `dbt_project_dir`.

## 9. Migration steps (ordered)

1. Add deps: `dbt-duckdb`, `jsonschema`, explicit `pyyaml`.
2. `datasets/_schema.json` + `src/alpha_engine/datasets.py`
   (load/validate/DDL/generate dbt yaml/JSON-LD catalog).
3. Author raw specs (prices, universe, ticker_stats); regenerate existing
   views through specs; verify identical query results before/after.
4. Scaffold `dbt_alpha/` (project, profiles, staging + marts SQL).
5. Author mart/staging specs; `datasets sync` generates schema.yml files.
6. `dbt build` on real data; reconcile `marts.returns_daily` against pandas
   computation (pytest, tolerance 1e-10).
7. Re-point catalog read paths with fallback; add dbt state to engine_status.
8. CLI commands + tests + CI job (synthetic store in tmpdir, offline).
9. Docs: README section, ENHANCEMENTS.md phase 5 marked.

## 10. Risks & mitigations

| Risk | Mitigation |
|---|---|
| dbt-duckdb version churn vs installed duckdb | pin `dbt-duckdb` compatible range; CI covers it |
| DuckDB lock contention (MCP server + dbt) | short-lived connections (already), dbt runs are explicit user actions |
| Spec drift vs actual parquet schema | pytest asserts spec columns ⊆ actual parquet columns for raw datasets |
| schema.org misrepresentation of OHLCV | only map real properties; namespaced URIs otherwise (§6) |
| Windows/path portability of globs | specs store repo-relative POSIX paths; loader resolves via config root |
| dbt adds heavy dep to MCP server import path | keep dbt imports lazy (inside build commands), server never requires dbt |

## 11. Testing & acceptance

- `pytest tests/` — all existing tests stay green (no regressions).
- New `tests/test_datasets.py` — spec validation, DDL creation, dbt yaml
  generation round-trip, JSON-LD catalog emission, raw spec ↔ parquet
  column consistency.
- New `tests/test_dbt_build.py` (marked `localdata`) — run real `dbt build`
  against local data; reconcile returns vs pandas.
- CI (offline): synthesize a tiny parquet store in `$TMPDIR`, run
  `datasets validate` + `dbt build` + dbt tests, then offline pytest.
- Acceptance: `alpha-engine build` runs end-to-end on real data; MCP
  `engine_status` unchanged shape + new `marts` block.

## 12. Future work

- FIBO/OWL ontology mapping for rigorous financial semantics.
- dbt exposures documenting MCP tools; dbt docs site generation.
- Point-in-time universe mart (survivorship fix).
- SEC EDGAR fundamentals as new raw specs + staging models.
- Incremental materializations if marts grow large (currently full-refresh).
