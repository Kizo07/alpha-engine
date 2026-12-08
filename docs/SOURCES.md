# Sources: declarative ingest (v2 P4)

Every external feed is one YAML spec under `sources/`, run by one fetch
engine (`src/alpha_engine/fetch/`). Parsers stay pure functions in their
modules; the engine owns HTTP/yfinance access, retries, the circuit
breaker, rate limits, budgets, the landing zone, guarded writes,
severity and status reporting.

```
sources/<id>.yaml ──> fetch.engine.run_source(id)
                        ├─ client: throttle · fail-fast retry · breaker · budget
                        │    └─ every raw answer -> data/landing/<id>/<date>/
                        ├─ body: declarative pipeline (http | yfinance)
                        │        or python builder (python | lse)
                        ├─ guarded write -> the dataset's parquet (datasets/)
                        └─ result -> data/landing/_status/<id>.json
                                     -> refresh contract `sources`, build gate
```

Entry points are unchanged: `alpha-engine factors refresh [--source X]`,
`alpha-engine ext refresh [--source X] [--symbols ...]`, `ext list`,
`refresh`, `build` (price leg + universe), the MCP `refresh_data` tool,
and the library functions (`refresh_factors`, `refresh_ext`,
`fetch_french`, `fetch_lse_stocks_daily`, `ingest_tickers`,
`fetch_sp500_constituents`, ...), which now run their spec. Flags, JSON
output and exit codes are the same.

## Add a source in three steps

1. **Dataset spec** -- `datasets/raw/<dataset>.yaml` (columns, location,
   freshness), as before.
2. **Parser** -- a pure function `parse_x(payload, **args) -> DataFrame`
   (or row dicts, or `None` for "nothing here") next to its peers, e.g. in
   `extdata/core.py`. Test it offline.
3. **Source spec** -- `sources/<id>.yaml`:

```yaml
id: cboe                     # = file name; CLI name
group: ext                   # factors | ext | prices (registry it joins)
order: 8                     # position in that registry (`ext list`)
description: CBOE vol complex daily closes
kind: http                   # http | yfinance | python | lse
cadence: weekly              # which job runs it (daily | weekly | manual)
severity: warn               # block | warn (default warn)
retry: {max_attempts: 4, alternate_stack: true}
rate_limit: {min_interval_s: 0.2}
budget_s: 3300
outputs:
  - dataset: cboe_vol_indices          # must exist under datasets/
    empty_columns: [series, date, value]   # schema-only file on first failure
pipeline:
  items:
    - {cfg: ext_data.cboe_vol.indices, default: [VIX, VIX3M], as: series}
  url: "https://cdn.cboe.com/api/global/us_indices/daily_prices/{series}_History.csv"
  parse: alpha_engine.extdata.core:parse_cboe_history_csv
  parse_args: {series: "{series}"}
  combine: concat_ignore_index
```

Then `alpha-engine ext list` shows it, `ext refresh --source cboe` runs
it, and the weekly job picks it up (it runs every non-`lse_*` ext source).
Add a scenario under `tests/fixtures/sources/<id>/` (payloads +
`expected/`) so `tests/test_source_parity.py` covers it.

## Spec reference

Validated by `alpha_engine.fetch.spec.SourceSpec` (Pydantic, frozen,
unknown keys rejected) plus `validate_source_specs()` (outputs name real
datasets, `module:function` refs import, orders unique per group). Any
scalar written `{cfg: dotted.key, default: x}` is read from `config.yaml`
at run time, so existing `ext_data.*` / `factors.*` keys keep working.

| key | meaning |
|---|---|
| `id`, `group`, `order`, `description` | identity; registry membership and order |
| `kind` | `http` / `yfinance`: declarative `pipeline`; `python`: `builder: module:function(ctx)`; `lse`: python builder + the LSE vendor preset (auth, strict reporting) |
| `outputs[]` | `dataset` (required), `name` (key a builder returns frames under), `path` (default: the dataset's `origin.location`; `{ticker}` = one file per item), `empty_columns` / `empty_float` / `empty_dtypes` (schema-only file), `self_written` (builder writes it), `parquet_index` |
| `cadence` | `daily` / `weekly` / `monthly` / `manual` (documentation + job membership) |
| `severity` | `block`: a failed/stale run stops the snapshot publish; `warn`: previous file carried forward, reported |
| `write` | `guarded` (default): a failed fetch keeps the previous file, the source still reports ok; `strict`: the error propagates (universe scrape, price leg) |
| `report` | `strict`: budget exhaustion, a dead endpoint or a failed body also make `ok` false (exit 1); used by the LSE sources |
| `on_budget` | budget ran out: `keep` the previous file (full-refresh sources) or `write` the partial merge (incremental) |
| `min_ok_fraction` | per-item sources (price leg): below this ok share the run counts as failed |
| `disabled` | `true` = never run (reported `disabled`, never blocks) |
| `disabled_endpoints` | endpoints never called and not counted as failures |
| `budget_s` | wall-clock budget; stops further calls, never a call in flight; an exhausted budget makes the run exit 1 (it used to be killed by the step timeout) |
| `timeout_s` | `[connect, read]` |
| `ua`, `headers` | UA policy: `default`, `ext`, `sec` (declared contact), `curl` (FRED tarpit), `browser`, or a literal string |
| `auth` | `{header, loader: module:function(cfg)}` -- secret header (LSE key from `LSE_API_KEY` / the key file); never landed or logged |
| `rate_limit` | `min_interval_s`, `calls_per_min` -> spacing `max(min, 60/cpm)` between attempts |
| `retry` | `max_attempts`, `retry_on` (429/5xx; network errors always), `kill_on` (410: endpoint dead for the run), `kill_all_on` (401/403: every endpoint), `break_client` (25) / `break_transient` (5) consecutive failures, `backoff_cap_s`, `retry_after_cap_s`, `not_found_ok` (404 = expected miss), `alternate_stack` (requests/urllib) |
| `landing` | `enabled`, `max_payload_mb` |
| `incremental` | documentation of the window (`key`, `date`, `lookback_days`) |
| `settings` | builder/pipeline parameters (`ctx.setting(k)`, `{s.k}` in templates) |

**Pipeline** (`http` / `yfinance`): `items` (generators, concatenated:
`list`, `cfg` (a list, or a dict -> `{key, value}`), `range`
(`inclusive` default true), `universe` (`--symbols` or the local
universe), `product`; each with `as`, `fields`, `required`), `url`,
`method`, `params`, `json_body`, `call` / `call_args` (yfinance:
`history`, `info`, `fast_info`, `earnings_dates`), `decode` (`text`,
`bytes`, `json`, `zip_text`, `frame`), `encoding`, `parse` /
`parse_args`, `assign`, `item_errors` (`skip` | `fail`), `combine`
(`concat`, `concat_ignore_index`, `records`, `single`, `list`),
`if_empty` (`raise` -> previous file kept | `empty`), `post` (ordered:
`drop_duplicates`, `sort_values`, `dropna`, `reset_index`, `select`,
`call: module:function`). Templates: `{field}`, `{cfg.a.b}`, `{s.key}`,
`{now.year}`, `{utcnow.year-7}`, filters `|upper`, `|lower`,
`|replace:a:b`, `|rstrip:/`, `|strftime:%Y%m`, `|fmt` (fill a config
template like `q5_{y}.csv`).

**Builders** (`python` / `lse`) get a `FetchContext`: `ctx.get/get_text/
get_bytes/get_json(url, params=, method=, json_body=, endpoint=)`,
`ctx.yf(ticker, call, **args)`, `ctx.setting(k)`, `ctx.out_path(name)`,
`ctx.tickers`, `ctx.run` (budget/breaker state: `ctx.run.stop(endpoint)`),
`ctx.item(ok)`, `ctx.info`. They return a frame, `{output_name: frame}`
or `None` (wrote everything themselves); the engine does the guarded
write. Raise `fetch.engine.fatal(e)` for a precondition failure that must
not touch any file (no key, no universe).

## Sources

| kind | sources |
|---|---|
| http (12) | ff, ust, fred, aqr, jkp, french_ind, globalq, cboe, cftc, macro_sentiment, fomc, universe |
| yfinance (2) | benchmarks, earnings |
| python (8) | thematic (AUM construction), pit_universe (history CSVs -> Wayback), edgar, form4, thirteenf (multi-stage EDGAR), finra_si (POST query), pageviews (name -> article -> views), prices (LSE -> yfinance -> Stooq) |
| lse (4) | lse_stocks_daily, lse_yields_daily, lse_fundamentals (rotation + side tables), lse_insider |

## Severity

| block | why |
|---|---|
| `prices` | every price read, panel and backtest |
| `universe` | the price leg's ticker list and every universe read |
| `pit_universe` | PIT membership (fail-loud backtests) |
| `ff` | factor models and the risk-free rate (`marts.risk_free_daily`) |

Everything else is `warn`. A block source fails the gate when its last
run in the window ended `stale` (fetch failed, previous file kept) or
`failed`; `partial` (some items or an endpoint failed) does not block.
The window starts at the refresh job's start (`AE_JOB_STARTED_AT`, set
by `scripts/_refresh_lib.sh`), else at the current snapshot's build
time: a weekly-job failure blocks that job's build, not every later
daily build. `build` then exits 1 with `block-severity source(s) failed,
current snapshot kept: ...` and `current` is untouched. Override:
`ALPHA_ENGINE_SOURCE_GATE=off` or `fetch.gate: false`.

## Landing zone

```
data/landing/<source>/objects/<sha256>              payload, stored once
data/landing/<source>/<YYYY-MM-DD>/manifest.jsonl   every answer, in order
data/landing/<source>/<YYYY-MM-DD>/<seq>-<slug>     hardlink to the object
data/landing/_status/<source>.json                  last run result
```

Identical payloads are stored once and only hard-linked again (a daily
re-download of an unchanged file costs no space). Errors (404, 410,
network) are recorded too, so a run can be replayed exactly. Caps
(`fetch.landing`): `max_payload_mb` (256), `keep_days` (30),
`max_source_mb` (2048, oldest days pruned first; today's never), then
orphaned objects are removed. Request headers (the LSE key) are never
written. `data/landing` is not copied into snapshots.

Replay a run offline: `ALPHA_ENGINE_FETCH_REPLAY=<data>/landing
alpha-engine ext refresh --source X --no-sync-views` serves every answer
from the newest landed day of that source (no network).

## Parity evidence

`tests/test_source_parity.py` runs every source (27 scenarios) on
recorded vendor payloads (`tests/fixtures/sources/`, derived from the
local store; fake network, frozen clock) and requires byte-identical
parquet to what the pre-P4 fetchers wrote from the same payloads
(`expected/`, recorded at e445d44 with `_record.py`), then replays the
run from its landing zone with the network cut and requires the same
bytes again.

## P5 source fixes (2026-11-17)

P4 found six ext datasets empty (schema-only files from 2026-08-25) in
the live store. Two causes stacked up: the weekly ext job never got
past `edgar` (it walked every SEC registrant, see below, and was killed
by the step timeout or broke its endpoint on 404s), so every later
source kept its schema-only file; and each source had its own vendor
change on top. Each fix was verified live on a small sample
(2026-11-17, scratch data root, ~55 requests in total) and the result
passed the dataset spec (columns, `not_null`, castable to the declared
dtypes). Their parity scenarios now follow the live formats and their
`expected/` is the fixed behaviour.

| source | cause | fix | verified sample |
|---|---|---|---|
| `cftc` | the URL pointed at the *disaggregated* report (`fut_disagg_txt_<y>.zip`), whose zip holds `f_year.txt` (parser read `.csv` only) and which has no (non)commercial long/short columns at all | legacy futures-only report `deacot<y>.zip` -> `annual.txt`; parser reads `.txt`/`.csv`, maps the spelled-out headers ("Noncommercial Positions-Long (All)") and the Socrata names onto the dataset columns, keeps the contract code as text | 2026 file: 16 312 rows, 2026-01-06..2026-11-10, no nulls |
| `finra_si` | API renamed its fields: a filter on `issueSymbolIdentifier` is HTTP 400 for every ticker; empty answers are HTTP 204 (no body) | filter on `symbolCode` (class shares with a dot), map `currentShortPositionQuantity`/`daysToCoverQuantity`/`averageDailyVolumeQuantity`, 204 = no rows; rows carry the universe ticker | AAPL, JPM: 5 settlements each (2026-08-31..10-30); BRK.B answers 204 (FINRA has no row under any spelling tried) |
| `pageviews` | start/end were `YYYYMM` (`201507`): the API answers 400 ("must be YYYYMMDD") to every request; the article was the ticker (`/AAPL`), a redirect page with ~0.1 % of the company article's views | python builder: universe company name -> article via the MediaWiki API (`action=query&redirects`, 50 titles per call; "X (The)" / "(Class A)" normalised), `YYYYMMDD` window ending at the last complete month | AAPL/JPM/KO: 22 months each, AAPL median 199k views/month (was 0 rows) |
| `edgar` | with no `--symbols` the walk covered every SEC ticker (~10k, alphabetical, mostly OTC foreign issuers without XBRL -> 404 x4 retries each); the universe was never reached in the budget; a filer answering `cik` as zero-padded text broke the parquet write (2026-09-07 log); cached tickers were never refreshed | universe tickers with the universe's CIKs (SEC ticker map only for `--symbols` outside it); `not_found_ok` for 404; `cik`/`fy` typed; a ticker is re-fetched once its newest `filed` is 80 days old (`refresh_after_days`), a failed re-fetch keeps its rows | AAPL/JPM/KO: 3 873 rows, 9-16 tags each, newest filing 2026-11-03 |
| `form4` | `primaryDocument` is the XSL view (`xslF345X06/form4.xml`) = HTML, every parse failed (logged at debug) -> "nothing fetched"; walk = every SEC ticker x 400 filings (~200k requests); `isOfficer` given as `true` read as false | raw XML path (XSL dir stripped); universe issuers, filings of the last 90 days (`lookback_days`), incremental by accession (`on_budget: write`); flags accept `1`/`true` | AAPL, JPM (21-day window): 4 filings, 5 transactions, no nulls |
| `thirteenf` | submissions use `reportDate` (not `periodOfReport`): `zip()` over an empty list yielded nothing for every filer; 3 of 5 seed CIKs were wrong or stale (1047680 = Wilsons International, 35227 = Fertighaus, 1364742 = BlackRock Finance, no 13F since 2024); `<value>` was always x1000 although most filers report dollars since 2023 | `reportDate`, newest *original* 13F-HR (amendments restate old quarters), info table found by listing (`infotable.xml`, `XML_Infotable.xml`, ...); unit per table (median implied price < $1 -> thousands); CIKs BlackRock 2012383, State Street 93751, T Rowe 80255, FMR 315066 (Vanguard 102909 files 13F-NT only since 2026) | T Rowe 4 704 + State Street 4 310 holdings for 2026-09-30, $0.99 tn / $3.44 tn; AAPL implied $333.02 in both (one reports thousands, one dollars) |

Expected weekly volume (S&P 500 universe, default config):

| source | requests | transfer | time | rows |
|---|---|---|---|---|
| `cftc` | 17 zips (2010..current year) | ~40 MB | < 1 min | ~280k |
| `finra_si` | 503 POSTs at 0.25 s | ~2 MB | ~3 min | ~36k (36 months) |
| `pageviews` | 11 title batches + 503 at 0.3 s | ~2 MB | ~3 min | ~65k (2015-07..last month) |
| `edgar` | first run 503 companyfacts (~300 KB gz each), then ~50-150/week (filers past 80 days) | 150 MB first, ~30 MB/week | 3-6 min first, ~1 min | ~650k |
| `form4` | 503 submissions + new filings; first run (90 days) ~5-8k docs, then ~0.5-1k/week | ~50 MB first | 20-40 min first (budget 3300 s; resumes next week), ~4 min | grows ~30k/year |
| `thirteenf` | 3 per institution (4) | BlackRock's table is tens of MB | ~1 min | ~25-40k |

Residual: FINRA has no rows for `BRK-B`/`BF-B` (204 for `BRK.B`,
`BRK/B`, `BRK B`); universe names without an article (rare) are logged
and skipped by `pageviews`; Vanguard 13F holdings would need its
advisers' CIKs.
