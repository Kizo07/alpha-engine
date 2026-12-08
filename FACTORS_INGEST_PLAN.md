> **Historical (superseded by v2).** Kept for reference only; the current design is [README.md](README.md) and [ARCHITECTURE_V2_PLAN.md](ARCHITECTURE_V2_PLAN.md).

# Factors & Macro Data Ingestion Plan

Date: 2026-08-15 · Status: **IMPLEMENTED & RE-REVIEWED (v3)**

> v2 P4 (2026-11-17): the fetchers below now run as `sources/*.yaml`
> specs through the generic fetch engine (`alpha_engine.fetch`;
> `_get` / `_guarded_fetch` / `_write_parquet` became the engine's client
> and guarded write). Parsers and failure semantics are unchanged
> (byte-identical outputs on recorded payloads). See `docs/SOURCES.md`.

Review 1 (plan): approve-with-changes; all findings amended into v2 below.
Review 2 (implementation): approve-with-changes; all findings fixed:

- CRITICAL: fetch-raised failures (ff/jkp/benchmarks) now honor the failure
  semantics via `_guarded_fetch` (keep previous parquet, else write
  schema-only) — verified with a fault-injection check.
- `factors refresh` now runs `datasets sync` after any successful source.
- JKP max-n_factors dedupe pinned by an offline fixture (dup rows with
  n_factors 1 vs 3; staging must keep the 3-row).
- AQR raw/staging spec descriptions corrected for the `aqr_` prefix.
- AQR parser scans all sheets for the DATE header (cover sheets skipped);
  dead `AQR_SHEETS` removed; Treasury parser pads ragged rows;
  `jkp_` ids lowercased in the mart (matches MCP lowercase queries).

- **JKP identity (critical)**: `(name, date)` is not trusted unique; staging
  dedupes keeping max `n_factors` per `(name, date)`; `factor_id =
  'jkp_' || name`; real-data uniqueness asserted by dbt unique test.
- **Sanity bound (critical)**: frequency-aware — daily `|ret| ≤ 0.5`,
  monthly `|ret| ≤ 2.0`.
- **Month-end alignment**: JKP/AQR rows sit on calendar month-ends (often
  non-trading). Consumers use month-period joins (date_trunc month) or
  asof; never naive day-equality joins across frequencies. Reconciliation
  tests resample to month periods.
- **Units unified to decimals**: staging divides UST yields by 100 as well;
  only the raw layer keeps vendor pct. `metrics.py` guards against pct-unit
  rf (reject any rf > 0.05 per period).
- **RF semantics**: rf is per-period decimal; sortino downside computed on
  `(r − rf)` (target rf); rf reindexed to returns.index, ffill allowed,
  backfill forbidden (look-ahead).
- **`marts.risk_free_monthly`** added (compounded daily RF per month) for
  monthly-factor excess metrics.
- **AQR parser spec**: openpyxl `data_only=True`; header row autodetected;
  per-dataset US-column whitelist (GLOBAL/other-region columns excluded);
  real file inspected at implementation time to pin the mapping.
- **Momentum reconciliation** uses an explicit top-quintile − bottom-quintile
  spread from `marts.momentum_scores` (not the long-only curve).
- **stg_benchmarks keeps tickers verbatim** (no `.`→`-` mangling which would
  corrupt `DX-Y.NYB`).
- French parser strips whitespace headers and handles the unnamed date col;
  Treasury header detected by content, not fixed string.
- FRED: fetcher + fixture tests kept (works on other networks), but
  best-effort only — unreachable sources write schema-only parquet so dbt
  sources still exist; empty relations make all tests pass trivially.
- openpyxl added to BOTH pyproject.toml and requirements.txt.
- Same failure rule for all fetchers: on failure keep previous parquet if
  present, else write empty schema-only parquet (raw views always exist).

Covers: Tier 1 (Ken French, Treasury yields, FRED-optional) + Tier 2 (JKP,
AQR) + Tier 3 yfinance benchmarks, per DATA_SOURCES.md.
All endpoints below were probed live on 2026-08-15; see "Endpoint
verification log".

## 1. Goals

1. One spec-driven ingestion path per source family, following the
   DATASETS_DBT_PLAN.md architecture (raw spec → DuckDB view → dbt staging
   → marts; generated tests; JSON-LD catalog entries).
2. A single unified `marts.factors_daily` (long format) covering Fama-French
   5+momentum+reversals, AQR QMJ/BAB/HML-Devil, and JKP's 153 factors
   (monthly, flagged by frequency), plus `marts.risk_free_daily`.
3. Risk-free-rate-aware performance metrics (excess-return Sharpe/Sortino)
   with backward compatibility.
4. Benchmark instruments (index/vol/commodity/FX proxies) via the existing
   yfinance plumbing, stored separately from S&P500 constituents.
5. Offline-testable parsers (embedded vendor-format fixtures) and
   cross-source reconciliation tests on real data.

## 2. Sources (all verified)

| Source | Endpoint (verified) | Format / units | Cadence | History |
|---|---|---|---|---|
| French 3F daily | `mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_daily_CSV.zip` | CSV; pct; -99.99 sentinel; junk header/footer | ~monthly | 1926-07→ |
| French 5F daily | `.../F-F_Research_Data_5_Factors_2x3_daily_CSV.zip` | same | same | 1963-07→ |
| French Mom daily | `.../F-F_Momentum_Factor_daily_CSV.zip` | same | same | 1927-01→ |
| French ST_Rev daily | `.../F-F_ST_Reversal_Factor_daily_CSV.zip` | same | same | 1965-01→ish |
| French LT_Rev daily | `.../F-F_LT_Reversal_Factor_daily_CSV.zip` | same | same | 1931-01→ish |
| Treasury CMT | `home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv/{YYYY}/all?type=daily_treasury_yield_curve&field_tdr_date_value={YYYY}&page&_format=csv` | CSV wide; yields in pct; MM/DD/YYYY dates | daily | 1990→ (per-year loop; `/all/all` 403s) |
| FRED | `fred.stlouisfed.org/graph/fredgraph.csv?id=…` | CSV; "." missing | daily | varies |
| AQR QMJ monthly | `aqr.com/-/media/AQR/Documents/Insights/Data-Sets/Quality-Minus-Junk-Factors-Monthly.xlsx` | XLSX; decimal returns | monthly | 1956→ |
| AQR BAB monthly | `.../Betting-Against-Beta-Equity-Factors-Monthly.xlsx` | XLSX | monthly | 1926→(BAB paper) |
| AQR HML Devil monthly | `.../The-Devil-in-HMLs-Details-Factors-Monthly.xlsx` | XLSX | monthly | 1926→ |
| JKP US all factors | `jkpfactors-data.s3.amazonaws.com/public/%5Busa%5D_%5Ball_factors%5D_%5Bmonthly%5D_%5Bvw%5D.zip` | zipped CSV; LONG: location,name,freq,weighting,n_factors,date,ret (decimals) | annual-ish | 1926-12→ (per-factor start varies; `n_factors` = portfolios live) |
| Benchmarks | yfinance (existing `download_yahoo`) | parquet via `_normalize` | daily | varies |

Network finding: **FRED is blocked from this network** (TLS connects, reads
time out). Yields are fully covered by Treasury CMT; VIX by CBOE/yfinance.
→ FRED is **optional**: implemented behind a config list, failures are
logged and skipped, never fatal.

## 3. Storage layout & raw specs

New files (all under data root; spec location is data-root-relative per v3):

```
data/factors/ff_factors_daily.parquet     # wide, vendor pct units preserved
data/factors/ust_yields_daily.parquet     # wide, pct units
data/factors/fred_series.parquet          # long (only if reachable)
data/factors/aqr_factors_monthly.parquet  # long, decimals
data/factors/jkp_factors_monthly.parquet  # long, decimals
data/benchmarks/{TICKER}.parquet          # OHLCV schema (reuse ingest)
```

Raw specs (6): `ff_factors_daily`, `ust_yields_daily`, `fred_series`,
`aqr_factors_monthly`, `jkp_factors_monthly`, `benchmarks`.
Raw layer preserves vendor-native values (pct stays pct) for
reproducibility; staging converts to decimals.

### ff_factors_daily columns (merged wide table)
`date, mkt_rf, smb, hml, rmw, cma, rf, mom, st_rev, lt_rev` — all pct.
Merge logic: 3F file supplies mkt_rf/smb/hml/rf for the full 1926+ history;
5F supplies rmw/cma (1963+); Mom/ST/LT files supply their column. Where 3F
and 5F overlap, values are identical by construction; assert equality on
overlap (drop to warning with sample count on mismatch). Sentinel -99.99/-999
→ NULL. Missing early-history columns are NULL until each factor starts.

### jkp_factors_monthly columns (long)
`location, name, freq, weighting, n_factors, date, ret` — verbatim vendor
schema. 2.6 MB zip; all 153 US factors, monthly, vw.

### aqr_factors_monthly columns (long)
`factor_id, date, ret` where factor_id ∈ {qmj_us, bab_us, hml_devil_us}
(+ any GLOBAL columns the sheets carry, lowercased). Sheets vary per
dataset; parser: find header row containing a date-like first column,
lowercase header names, keep numeric factor columns, melt to long.

### ust_yields_daily columns (wide)
`date, y_1m, y_2m, y_3m, y_4m, y_6m, y_1y, y_2y, y_3y, y_5y, y_7y, y_10y,
y_20y, y_30y` (pct). Column set varies by year (1.5 Mo exists 2018-2022;
4 Mo from 2001... keep only the 14 listed; absent → NULL). Per-year loop
1990..current year; per-year HTTP failures are skipped with a warning.

### benchmarks
Reuse `ingest.download_yahoo` + `_normalize` unchanged; tickers from
`config.yaml` `benchmarks.tickers` (default: `^GSPC, ^VIX, ^IRX, ^TNX,
DX-Y.NYB, GC=F, CL=F, SPY, QQQ`). Written to `data/benchmarks/`.
Tickers kept verbatim (incl. `^`, `=`; dash-normalization does NOT apply
to benchmarks — they are not S&P500 members).

## 4. Ingest module: `src/alpha_engine/factors_ingest.py`

```
fetch_french(cfg) -> path    # 5 zips → merged wide parquet (idempotent full refresh)
fetch_ust(cfg) -> path       # per-year loop → wide parquet
fetch_fred(cfg) -> path|None # per-series CSVs → long parquet; None if all fail
fetch_aqr(cfg) -> path       # 3 xlsx → long parquet
fetch_jkp(cfg) -> path       # 1 zip → long parquet (verbatim vendor columns)
ingest_benchmarks(cfg) -> df # yfinance loop into data/benchmarks/
refresh_factors(cfg, skip=...) -> summary dict  # orchestrates all, tolerates
                              # per-source failure, returns {source: ok/err}
```

Parsers are pure functions on text/bytes (unit-testable offline):
- `parse_french_csv(text) -> DataFrame[date, <cols> decimals]`
- `parse_ust_csv(text) -> DataFrame[date, y_* pct]`
- `parse_fred_csv(text) -> DataFrame[series, date, value]`
- `parse_jkp_csv(text) -> DataFrame[verbatim schema]`
- `parse_aqr_sheet(buf, dataset_id) -> DataFrame[factor_id, date, ret]`

Robustness rules: timeout+retry (2 attempts, backoff), User-Agent
`alpha_engine/{version} research`, per-source try/except with logging,
partial success allowed (French family downloaded together — if any of the
5 zips fails, fail the source, keep previous parquet).

## 5. dbt layer

Staging views (generated tests from specs):
- `stg_ff_factors`: date, decimal columns (÷100), not_null on
  (date unique), finite check via not_negative not applicable → custom
  singular test `assert_factor_returns_finite` on marts instead.
- `stg_ust_yields`: date + y_* casts (stays pct — document convention:
  yields in pct, not decimals).
- `stg_fred_series`: series, date, value (nullable).
- `stg_aqr_factors`: factor_id, date, ret decimal.
- `stg_jkp_factors`: name→factor_id, date, ret, n_factors.
- `stg_benchmarks`: same shape as stg_prices (source view benchmarks).

Marts:
- `marts.risk_free_daily(date, rf decimal, source='french')` — from
  stg_ff_factors.rf. Unique date, not_null rf.
- `marts.factors_daily(date, factor_id, ret decimal, frequency, source)` —
  union:
  - ff: mkt_rf,smb,hml,rmw,cma,mom,st_rev,lt_rev (frequency='daily',
    source='french')
  - aqr: qmj_us,bab_us,hml_devil_us (frequency='monthly', source='aqr')
  - jkp: jkp_{name} for 153 factors (frequency='monthly', source='jkp')
  Unique (date, factor_id); not_null date/factor_id/ret; singular test:
  ret finite and |ret| < 1 (daily) / < 1 (monthly) — sanity bounds.
- benchmarks: no mart needed (staging view queryable directly);
  `marts_summary` unchanged.

## 6. Metrics integration (RF-aware)

- `metrics.py`: `sharpe(returns, rf=None)`, `sortino(returns, rf=None)`;
  rf may be a scalar or an aligned Series (excess = returns − rf).
  Default None keeps today's numbers identical (backward compat).
- `performance_report(equity, rf=None)`: adds `sharpe_excess`/`sortino_excess`
  when rf provided; existing keys unchanged.
- `vectorbt_runner.run_cross_sectional_momentum(..., rf: pd.Series|None)`:
  equity-curve join on dates (inner, then reindex+ffill), passes to report.
  MCP/CLI callers fetch rf from `marts.risk_free_daily` when present
  (helper `catalog.get_risk_free(start,end)` with read-only connection +
  graceful None on lock/missing).
- Momentum demo/CLI print both raw and excess Sharpe.

## 7. MCP + CLI

- MCP: new tool `get_factor_history(factors: str, start?, end?)` — reads
  `marts.factors_daily`, comma-separated factor_ids, returns JSON records
  (limit 5000). `engine_status` gains factors marts automatically via
  marts_summary.
- CLI: `alpha-engine factors refresh [--source ff|ust|fred|aqr|jkp|benchmarks ...]`
  → refresh_factors + `datasets sync`; `alpha-engine build` unchanged
  (dbt picks up new models); `demo --rf` flag uses risk-free mart.

## 8. Config additions (`config.yaml`)

```yaml
factors:
  french_base_url: https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp
  ust_base_url: https://home.treasury.gov/resource-center/data-chart-center/interest-rates
  fred_series: [DGS10, DGS2, T10Y2M, VIXCLS]   # optional; skipped on failure
  aqr:
    qmj: https://www.aqr.com/-/.../Quality-Minus-Junk-Factors-Monthly.xlsx
    bab: .../Betting-Against-Beta-Equity-Factors-Monthly.xlsx
    hml_devil: .../The-Devil-in-HMLs-Details-Factors-Monthly.xlsx
  jkp_url: https://jkpfactors-data.s3.amazonaws.com/public/%5Busa%5D_%5Ball_factors%5D_%5Bmonthly%5D_%5Bvw%5D.zip
benchmarks:
  tickers: [^GSPC, ^VIX, ^IRX, ^TNX, DX-Y.NYB, GC=F, CL=F, SPY, QQQ]
```

New dependency: `openpyxl` (AQR xlsx). JKP/French/Treasury: stdlib
zipfile/io + requests only.

## 9. Tests

1. `test_factors_parsers.py` (offline, embedded fixtures):
   - French: synthetic sample with junk header (5 lines), a -99.99 row,
     a footer note, percent values → correct decimals, sentinel→NaN.
   - UST: sample with MM/DD/YYYY dates, missing tenor column, blank cells.
   - FRED: "." missing handling.
   - JKP: verbatim long-format sample.
   - AQR: two-sheet-ish sample buffer with header offset.
2. `conftest.make_synthetic_store` extension: writes tiny factor parquets in
   the same vendor shapes; `test_dbt_build.py` adds: factors_daily unique
   (date,factor_id), rf in [0, 0.05], ff mkt_rf correlates >0.9 with
   synthetic universe EW returns (by construction in fixture), staging
   contracts match specs.
3. Real-data tests (`localdata`): after real ingest —
   corr(ff mkt_rf, EW S&P500 rets) > 0.85 (1963→now, monthly resample);
   corr(ff mom, our marts momentum top-decile spread) > 0.3 (weak but
   positive sanity); rf ∈ [0, 0.0004] daily mean 2010-2020; JKP value
   factor vs ff hml corr > 0.4 monthly.

## 10. Migration steps (ordered)

1. `pip install openpyxl` + requirements/pyproject.
2. `factors_ingest.py` parsers + fetchers; config additions.
3. Raw specs (6) + `_schema.json` OK (no schema change needed — location
   pattern already allows `[a-z0-9_/. *-]`; jkp URL contains `%5B` etc —
   store URL in config, spec location stays filesystem path).
4. Staging/mart specs (8) + dbt SQL (6 staging views, 2 marts, 1 singular
   test); `datasets sync` regenerates yaml; build-path contract check
   covers new relations automatically.
5. Real download (all sources) → `datasets sync` → `dbt build` → verify
   reconciliation numbers; fix any vendor-format surprises.
6. Metrics/MCP/CLI integration; README + DATA_SOURCES.md status update.
7. Full pytest; commit; implementation review.

## 11. Risks & mitigations

| Risk | Mitigation |
|---|---|
| FRED unreachable (confirmed on this network) | Optional source; Treasury covers yields; VIX via benchmarks `^VIX` |
| AQR xlsx layout changes (merged cells, header offsets) | Header-row autodetection + unit test fixture; pin datasets list in config |
| Treasury per-year endpoint churn | Per-year failure tolerated; partial data kept with warning |
| French zip CSV format drift (column order) | Parse by header names, not positions; fixture test |
| JKP zip URL is undocumented (JS-built) | Verified pattern + availability.json documented here; fallback: theme-level zips (also verified: `[usa]_[value]_[monthly]_[vw].zip`) |
| JKP license CC BY-NC | Documented in spec description + README (research use only) |
| Units mixups (pct vs decimal) | Raw keeps vendor units; ONLY staging divides returns by 100; yields intentionally stay pct (documented); tests assert magnitude bounds |
| factors_daily mixing daily+monthly rows | `frequency` column + unique(date, factor_id); docs note monthly rows are month-end |
| DuckDB lock during ingest | Fetchers write parquet only; view creation + dbt remain the sole DB writers in `sync`/`build` |
| Benchmarks tickers with `^`/`=` in filenames | Already legal on POSIX; spec location glob `benchmarks/*.parquet` |

## 12. Acceptance criteria

- `alpha-engine factors refresh` succeeds for ≥5 of 6 source groups
  (FRED exempt) and writes parquets.
- `alpha-engine build` green including new dbt tests; contract check green.
- `marts.factors_daily` row count ≈ 24.8k days × 8 daily factors +
  ~1,180 months × 156 monthly factors ≈ 200k+ rows; unique (date,factor_id).
- Reconciliation correlations pass thresholds (§9.3).
- Full pytest suite green; offline CI subset green.
- `alpha-engine demo` prints excess Sharpe alongside raw (RF from mart).

## Endpoint verification log (2026-08-15)

- French 3F daily zip: HTTP 200.
- AQR QMJ monthly xlsx: HTTP 200 (Content-Length ~100kB).
- JKP `[usa]_[all_factors]_[monthly]_[vw].zip`: HTTP 200, 2,663,050 bytes;
  inner CSV header `location,name,freq,weighting,n_factors,date,ret`,
  first row `usa,value,monthly,vw,1,1926-12-31,0.03769…`.
- JKP availability.json: HTTP 200; regions include `usa`; themes include
  `all_factors` and 13 themes.
- Treasury `{YYYY}/all?...&_format=csv`: HTTP 200 (2026 sample verified);
  `all/all` variant: 403 → per-year loop required.
- FRED fredgraph.csv: TLS connects, read timeout from this host (blocked).
- JKP theme zip (`[usa]_[value]_[monthly]_[vw].zip`): HTTP 200 (fallback).
