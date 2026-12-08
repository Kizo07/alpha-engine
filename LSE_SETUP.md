# LSE Vendor Data — Setup & Operations

**Optional.** London Strategic Edge (free key, bring your own) feeds four
extension pipelines; without a key they are skipped and prices come from the
free Yahoo leg. LSE data is subject to the vendor's terms and is never
committed to this repo.
`lse_stocks_daily` (1d candles, 496/503 S&P tickers, 2003→),
`lse_yields_daily` (7 gov-bond series), `lse_fundamentals`
(statements + snapshots + dividends/splits) and `lse_insider`
(insider transactions — NOT 13F holdings; `thirteenf` stays canonical).

## 1. API key (never committed)

The key is read at runtime, in order:

1. `LSE_API_KEY` environment variable (preferred; what cron uses), then
2. the file named by `LSE_API_KEY_FILE`, then
3. `data_keys.txt` next to the checkout (`<repo>/../data_keys.txt`).

Files are scanned for the first `lse_live_...` line and live outside the
repo on purpose.

```bash
export LSE_API_KEY="lse_live_..."
```

Verify it (the response shows your key's rate caps, e.g. 200 calls/min):

```bash
curl -s -H "x-api-key: $LSE_API_KEY" -A "alpha_engine/0.1 probe" \
  https://api.londonstrategicedge.com/vault/usage
```

## 2. First backfill

Full history pull (~1,000 calls for stocks, ~2,000 for fundamentals;
well inside the 200/min cap — about 30–45 minutes total):

```bash
.venv/bin/alpha-engine ext refresh --source lse_yields_daily
.venv/bin/alpha-engine ext refresh --source lse_stocks_daily
.venv/bin/alpha-engine ext refresh --source lse_fundamentals
.venv/bin/alpha-engine ext refresh --source lse_insider
```

Expected landing zone: `data/lse/` (2.4M+ stock bars, 7.3M report rows).
Seven tickers (BNY, ECHO, FDXF, FLEX, HONA, MRSH, VMRK) do not exist in
LSE and stay on the yfinance leg automatically.

## 3. Price leg switch (backtests run on LSE)

`config.yaml → ingest.price_source: lse` (default) routes `refresh`,
`build` and the MCP `refresh_data` tool through
`src/alpha_engine/ingest_lse.py`, which writes the standard per-ticker
prices shape with `adj_close` recomputed from LSE cash dividends
(vendor candles arrive split-adjusted). Missing tickers fall back to
yahoo/Stooq per file. The first run backs the yfinance store up once to
`data/prices_yfinance_backup_<date>/`. Revert any time with
`price_source: yahoo`.

## 4. Daily cron

```bash
scripts/lse_refresh.sh   # ext refresh (4 lse_*) -> build --skip-ingest
```

Shares `/tmp/alpha_engine_refresh.lock` with `daily_refresh.sh` (DuckDB
allows one writer). Schedule ≈18:00 local, after market close. The key
must be in the cron environment (`LSE_API_KEY`, else the sibling file).

`lse_refresh.sh` only refreshes the landing zone (`data/lse/`); merging
it into the prices store is the ingest phase, which runs in
`scripts/daily_refresh.sh` (factors + full `build`). That script is on
its own timer, `alpha-engine-daily.timer` at 19:00 local (units in
`deploy/systemd/`) — without it, `data/prices/` and the marts freeze
while the LSE runs stay green.

## 5. MCP exposure (quantflow and friends)

`src/alpha_engine/mcp_server.py` serves, over the existing server:

- `get_lse_history` / `get_lse_yields` / `get_lse_fundamentals` — rows
- `render_report` (`single_name`/`backtest`/`factor`/`portfolio` +
  `png_dir`) — full tearsheets with print PNGs
- `chart_price` (line/candles), `chart_bars`, `chart_fundamentals`,
  `chart_fan` — single themed PNGs (QuantFlow theme + provenance
  stamp) for report ingestion via base64 → `save_asset`

Register as a stdio server:

```json
{ "command": "<repo>/.venv/bin/python",
  "args": ["-m", "alpha_engine.mcp_server"] }
```

Restart the consumer afterwards — MCP tools load at session start.

## 6. API quirks (verified live, encoded in `sources_lse.py`)

- Send a `User-Agent` header — bare requests get 403/1010.
- `start` is INCLUSIVE: paging skips the boundary row (exclusive cursor).
- `end` is EXCLUSIVE: day slices are `[day, day+1)`.
- `start` accepts `YYYY-MM-DD` or `YYYY-MM-DDTHH:MM:SS` — space-form and
  microsecond datetimes 400.
- UK gilts are `UKxx` (`UK10Y`), not `GBxx`.
- Snapshot endpoints (`stock_fundamentals`, `company_profiles`) carry no
  date cursor: one 5,000-row page max — topped up per ticker.
- No index-membership, holdings (13F) or earnings-calendar endpoints
  exist; no tick data is pulled (daily+ series only).
- Free-plan shape (key-specific, check `/usage`): 200 calls/min,
  5,000 rows/page, 5 exports/hr, 50 GiB/month + 15 GiB/week shared
  with WebSocket, ~2 concurrency.
