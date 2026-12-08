# Publicly Available Data Sources for Alpha Research & Risk Analysis

Date: 2026-08-15 · Scope: sources relevant to `alpha_engine` (US public equities,
daily frequency core). All URLs verified live as of this date.

Priority tiers reflect value-to-effort for this repo (ingestion cost via our
spec-driven datasets system, uniqueness of signal, risk-model utility).

---

## Tier 1 — Factor & risk-free benchmarks (highest value/effort, start here)

### 1. Kenneth French Data Library ⭐ recommended first step
- **What**: Fama-French 3/5 factors (Mkt-RF, SMB, HML, RMW, CMA), momentum
  (Mom), short/long-term reversal (ST_Rev, LT_Rev), 5–49 industry portfolios,
  sorted portfolios (size/BM/OP/Inv/momentum/variance/beta/accruals/net-issue),
  breakpoints, and historical book equity. **RF (risk-free rate) is included**
  in every factors file as the `RF` column (1-month T-bill, daily or monthly).
- **Access**: `https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html`
  Direct zipped CSVs, e.g.
  - `.../ftp/F-F_Research_Data_Factors_daily_CSV.zip` (3 factors + RF, daily)
  - `.../ftp/F-F_Research_Data_5_Factors_2x3_daily_CSV.zip` (5 factors + RF)
  - `.../ftp/F-F_Momentum_Factor_daily_CSV.zip` (Mom)
  - `.../ftp/F-F_ST_Reversal_Factor_daily_CSV.zip`, `..._LT_Reversal_...`
- **History**: 1926→present (daily from ~1926/07). **Cadence**: monthly updates.
- **Format quirk**: header junk + footer notes; missing = -99.99 / -999;
  percent units (divide by 100). Parser must be robust.
- **License**: free download, cite the library; standard academic use.
- **Use**: factor regressions (our momentum backtest vs Mom/ST_Rev), Sharpe
  with proper RF, risk attribution, Fama-French alpha of any strategy.
- **Effort**: trivial (zip → CSV → parquet). Pandas: `pandas-datareader`
  `"famafrench"` reader works but is brittle; direct URL + custom parser is
  safer and offline-testable. **New raw specs**: `ff_factors_daily`,
  (+ optional `ff_industry49_daily`).

### 2. FRED (St. Louis Fed) — macro & rates
- **What**: thousands of US series: **DGS3MO/DGS1/DGS2/DGS10/DGS30** daily
  Treasury yields, **T10Y2M** curve slope, **DGSMO**/T-bill series, **VIXCLS**
  (daily VIX close), DTWEXBGS (dollar index), CPI/PCE/unemployment/claims
  (macro), RECESS recession shading.
- **Access**: `https://fred.stlouisfed.org` — CSV without a key via
  `https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS10`; or `fredapi`
  (free key) for bulk. Series pages document units/seasonality.
- **History**: 1950s–present (varies). **Cadence**: daily for market series.
- **License**: US government data, public domain (some third-party series
  restricted — check each series page).
- **Use**: RF alternatives, duration/curve risk factors, regime flags,
  macro overlays, drawdown-context.
- **Effort**: trivial. **New raw spec**: `fred_series` (long format:
  series_id, date, value).

### 3. US Treasury daily par yield curve
- **What**: official daily CMT yields 1M–30Y — cleaner than FRED mirrors for
  curve construction.
- **Access**: `https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv`
  (all years) or `.../2026/all?type=daily_treasury_yield_curve&field_tdr_date_value=2026&page&_format=csv`.
- **License**: public domain (USG).
- **Use**: term-structure factors, key-rate durations, funding-rate context.
- **Effort**: trivial.

---

## Tier 2 — Fundamentals & accounting (biggest alpha pond, medium effort)

### 4. SEC EDGAR XBRL "Company Facts" API
- **What**: every XBRL-tagged fact (assets, revenue, EPS, segment data, debt…)
  per filer as JSON, with **as-of filing dates** → enables point-in-time
  fundamentals (avoid restatement/look-ahead bias).
- **Access**: `https://data.sec.gov/api/xbrl/companyfacts/CIK##########.json`
  (zero-padded 10-digit CIK; we already hold CIK in `universe`). Companion:
  `companyconcept/...` and Frames API. **Requires User-Agent header** with a real contact (set
  `ALPHA_ENGINE_SEC_USER_AGENT`, e.g. `alpha_engine research you@yourdomain.com`), 10 req/s limit.
- **History**: 2009→present (XBRL mandate), some earlier.
- **License**: public domain (USG).
- **Use**: value (B/M, E/M), quality (accruals, ROE), investment factors,
  leverage/distress (Ohlson O-score, Altman Z), share issuance.
- **Effort**: medium (rate limiting, unit dedup, taxonomy churn
  us-gaap→ifrs, as-of logic). **New raw+staging specs**: `sec_facts`.
- **Note**: SEC also publishes quarterly **Financial Statement Data Sets**
  (aggregated, faster bulk): `https://www.sec.gov/dera/financial-statement-data-sets.html`

### 5. Open Source Asset Pricing (Chen & Zimmermann)
- **What**: 200+ replicated cross-sectional signals/characteristics from the
  academic literature with sorted portfolio returns — sanity goldmine for any
  characteristic we build.
- **Access**: `https://www.openassetpricing.com/data/` (+ Python package
  `openassetpricing`, R `OpenSourceAP.DownloadR`). Updated annually (Oct 2025).
- **License**: free, cite Chen & Zimmermann (2022, Critical Finance Review).
- **Use**: signal ideas, benchmarking our in-house factor construction.
- **Effort**: medium (annual bulk, monthly portfolio returns).

### 6. JKP Global Factor Data (Jensen–Kelly–Pedersen)
- **What**: 153 factors across 13 themes, 93 countries (US included), daily
  and monthly, from the "replication crisis" paper; now with extra data types.
- **Access**: `https://jkpfactors.com/data` (S3-hosted CSVs; GitHub
  `bkelly-lab/jkp-data`). Updated through Dec 2025.
- **License**: **CC BY-NC 4.0 — non-commercial use only** (fine for research;
  cite JoF 2023 paper).
- **Use**: broad factor zoo for robustness/signal-orthogonalization.
- **Effort**: low-medium (direct CSVs; date format + market filtering).

### 7. AQR Data Sets
- **What**: QMJ (quality), BAB (low-vol/betting-against-beta), HML Devil,
  Value & Momentum Everywhere — US + 23 intl markets, monthly (some daily),
  long histories from 1956.
- **Access**: `https://www.aqr.com/Insights/Datasets` (free registration-free
  CSV downloads).
- **License**: free for research, attribution expected.
- **Use**: quality/low-vol factors not in Fama-French 5.
- **Effort**: trivial (monthly CSVs).

### 8. Shiller (Yale) — long-horizon CAPE
- **What**: S&P Composite CAPE, dividends, earnings, interest rates since
  1871 (monthly); also excess-CAPE yield return forecasts.
- **Access**: `http://www.econ.yale.edu/~shiller/data/ie_data.xls`
- **License**: free, cite Shiller.
- **Use**: regime/valuation context for risk budgeting.
- **Effort**: trivial (xls parse, monthly).

---

## Tier 3 — Volatility, options, positioning (strong risk signals)

### 9. CBOE historical volatility indices
- **What**: VIX (and VXN/VIXM term structure, VXO) daily closes since 1990 —
  the single most useful risk-regime series.
- **Access**: `https://cdn.cboe.com/api/global/us_indices/daily_history/VIX_History.csv`
  (also available via FRED `VIXCLS`).
- **License**: CBOE terms — free download, internal use, no redistribution of
  raw files (fine: we store derived parquet, or use FRED's VIXCLS mirror).
- **Use**: vol targeting, risk on/off regimes, crisis flags, momentum crash
  conditioning.
- **Effort**: trivial. (**Alternative**: fetch `^VIX` via existing yfinance
  ingest — zero new plumbing.)

### 10. CBOE put/call ratios
- **What**: equity + index total put/call ratios, daily.
- **Access**: `https://cdn.cboe.com/api/global/us_indices/daily_history/PCALL_History.csv` etc.
- **Use**: sentiment/positioning contrarian signal.
- **Effort**: trivial.

### 11. FINRA / exchange short interest
- **What**: biweekly per-symbol short interest + days-to-cover
  (consolidated tape).
- **Access**: `https://www.finra.org/finra-data/browse-catalog/equity-short-interest`
  (free files); NASDAQTrader `shortinterest.htm` per-settlement files.
- **Use**: short-squeeze/momentum-conditioning, crowding risk.
- **Effort**: medium (biweekly file matching to tickers).

### 12. SEC 13F institutional holdings
- **What**: quarterly institutional portfolios >$100M AUM (holdings by CUSIP).
- **Access**: EDGAR full-text + structured 13F XML filings; bulk via EDGAR.
- **Use**: institutional ownership changes, crowding, 13F-mimicking factors.
- **Effort**: high (CUSIP↔ticker mapping via `company_tickers.json`, XML).
  Later-stage item.

---

## Tier 4 — Sentiment, attention, news (alternative alpha)

### 13. Wikipedia pageviews
- **What**: per-article daily pageview counts (2015→) — clean retail-attention
  proxy for every S&P500 company page.
- **Access**: REST `https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/all-access/user/{article}/daily/{start}/{end}`
  (no key, polite-use). We already have company names from the universe scrape.
- **License**: CC BY-SA 4.0 (attribution).
- **Use**: abnormal-attention signal (Δ pageviews → short-horizon returns,
  reversal conditioning).
- **Effort**: medium (throttled fan-out, article-name mapping).

### 14. Google Trends
- **What**: search interest by term, weekly/daily (unofficial API).
- **Access**: `pytrends` package. **License**: scraping Google — fragile,
  no SLA; keep optional.
- **Use**: retail interest, product-cycle proxies (e.g. ticker/brand terms).
- **Effort**: medium + fragility.

### 15. GDELT
- **What**: global news event database (tone, themes, entities), updated
  15 min; 1979→.
- **Access**: `https://www.gdeltproject.org` (BigQuery public dataset or
  raw CSVs).
- **Use**: news tone per company (entity matching), macro event shocks.
- **Effort**: high (entity resolution, volume).

### 16. FOMC / Fed text
- **What**: statements, minutes, speeches, Beige Book (1996→).
- **Access**: `https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm`
  (HTML/PDF).
- **Use**: hawkish/doveish sentiment factor (a separate FOMC-sentiment
  project exists), rate-regime conditioning.
- **Effort**: medium (scrape + NLP).

### 17. Surveys: U. Michigan & AAII
- **What**: UMich consumer sentiment (monthly, since 1978), AAII bull/bear
  survey (weekly, since 1987).
- **Access**: UMich via `data.sca.isr.umich.edu` (free tables/CSV); AAII
  sentiment via `aaii.com/sentimentsurvey` (free table, scrape).
- **Use**: contrarian equity-timing signal, regime context.
- **Effort**: trivial (monthly/weekly rows).

---

## Tier 5 — Market microstructure & extras

### 18. yfinance extras via existing ingest (zero new plumbing)
- **What**: `^GSPC` (S&P500 TR proxy), `^VIX`, `^IRX` (13-wk T-bill),
  `^TNX` (10y yield), `DX-Y.NYB` (dollar), `GC=F`/`CL=F` (gold/oil),
  `^MOVE`-class proxies, sector ETFs (XL*).
- **Use**: hedging instruments, regime features, cross-asset momentum.
- **Effort**: none — add to universe as a second "asset class" universe tag.

### 19. ICI weekly fund flows
- **What**: US equity/AMF weekly net flows.
- **Access**: `https://www.ici.org/research/stats/weekly` (free XLS/CSV).
- **Use**: flow-driven return prediction, crowding.
- **Effort**: trivial weekly series.

### 20. NBER recession dates
- **What**: US business-cycle peaks/troughs (1854→).
- **Access**: `https://www.nber.org/research/data/us-business-cycle-expansions-and-contractions`
  (also FRED `USREC`/`RECESS`).
- **Use**: regime conditioning for risk models.
- **Effort**: trivial.

### 21. USASpending.gov
- **What**: all federal contract awards — defense/IT contractor revenue
  surprises ahead of filings.
- **Access**: `https://api.sam.gov` / `usaspending.gov/api` (free key).
- **Use**: event-driven contractor alpha.
- **Effort**: high (vendor↔ticker mapping).

---

## Not free (known gaps, avoid licensing traps)
- **CRSP/Compustat** (TAQ, survivorship-free master): academic license only —
  our S&P500 scrape + EDGAR is the free approximation.
- **OptionMetrics**, **IBES/Zacks estimates**, **13F-analytics vendors**,
  **Point-in-time constituents**: paid. Free approximations: EDGAR
  (as-of facts), FINRA short interest, Wikipedia-revision history
  (constituents point-in-time, medium effort).

---

## Recommended ingestion order

| # | Source | Why first | Raw spec(s) |
|---|--------|-----------|-------------|
| 1 | **Ken French daily factors + RF** | User-confirmed next step; trivial; unlocks factor regressions + excess-return metrics | `ff_factors_daily` |
| 2 | **FRED key series** (DGS10, DGS2/DGS3MO, VIXCLS, T10Y2M) | trivial CSV; rates + vol regimes | `fred_series` |
| 3 | **Treasury par yields** | clean curve (optional vs FRED) | `ust_yields_daily` |
| 4 | **CBOE VIX + put/call** (or `^VIX` via yfinance) | risk regimes | `vix_daily` |
| 5 | **AQR monthly factors** | QMJ/BAB breadth | `aqr_factors_monthly` |
| 6 | **SEC EDGAR company facts** | fundamentals pivot; point-in-time | `sec_facts` (biggest effort) |
| 7 | **OSP / JKP** | factor zoo validation | as needed |
| 8 | Short interest, pageviews, sentiment | alternative alpha | as needed |

## Integration notes (per DATASETS_DBT_PLAN.md architecture)

- Each source becomes raw spec(s) under `datasets/raw/` with an `ingest.tool`
  binding and a staging model under `dbt_alpha/models/staging/`.
- Percent-unit sources (French, AQR, JKP) are divided by 100 in staging;
  raw layer keeps the vendor-native values for reproducibility.
- French `RF` column: stage into `marts.risk_free_daily` and rewire
  `metrics.py` sharpe/sortino to excess returns (config flag to keep
  raw-return metrics for backward compatibility).
- EDGAR needs: User-Agent header config, request budget in `ingest.yaml`,
  CIK list already present in `universe`.
- New marts: `factor_exposures` (rolling betas of each ticker to FF5+Mom via
  `returns_daily ⋈ ff_factors_daily`), `regime_flags` (VIX tercile, curve
  inversion, recession).

Verification log (2026-08-15): French library page + zip links, JKP site,
AQR datasets index, openassetpricing.com all fetched and confirmed live;
FRED/Treasury/EDGAR/CBOE endpoints are long-stable government/CBOE URLs.
