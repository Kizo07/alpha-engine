# Thematic Factors Spec: AI + Oil alongside FF5 (v1.0)

## Factors (daily excess returns, point-in-time, market-implied)

| name | vein | construction |
|---|---|---|
| `ai_theme` | AI Theme (AI-Factor) | AUM-weighted basket of AI-theme ETFs (BOTZ, IRBO, ROBO, AIQ, THNQ, WTAI, ARKQ), semis excluded. `F_t = Σ w_e,t·(r_e,t − rf_t)`, `w` from lagged AUM |
| `ai_infra` | AI Infra (AI-Factor) | Single-ETF excess: primary SOXX (alt SMH). `F_t = r_SOXX,t − rf_t` |
| `oil_px` | Oil Price (new, same veins) | AUM-weighted basket of oil-price ETFs (USO, BNO, DBO). Excludes levered (UCO) exactly as SOXL is excluded |
| `oil_eq` | Oil Equity/Supply (new, SOXX-analogue) | Single-ETF excess: primary XLE (alt XOP) — the equity supply-chain channel |

Excluded: QQQ/XLK-style broad proxies, levered ETFs, AI-selected funds (AIEQ).

## Construction rules (mirrored from AI-Factor `construct_factors.py`)
1. Universe in `data/factors/etf_universe.csv`: `ticker,bucket(theme|infra|oil_px|oil_eq|excluded),inception_date,inclusion_start_date,first_return_date`. ETF contributes only from `first_return_date`; factor NaN before any constituent valid (`min_count=1`), never 0.
2. Weights: AUM ffill'd to daily, lagged one day (`groupby.shift(1)`, no lookahead); ETFs lacking AUM dropped that day. AUM = yfinance snapshot backfilled (same documented compromise as AI-Factor).
3. rf: `marts.risk_free_daily` (daily decimal) — the engine's source of truth, not a second FRED pull.
4. Units: raw parquet stores PERCENT (house FF convention); staging converts to decimal.

## alpha_engine wiring
- New module `src/alpha_engine/factors_thematic.py`: `load_universe()`, `thematic_weights(aum)`, `construct_theme_basket()`, `construct_single_excess()` — pure functions, NaN-preserving.
- Ingest `factors_ingest.fetch_thematic()`: yfinance ETF closes + AUM snapshots → `data/factors/thematic_factors_daily.parquet` cols `date,ai_theme,ai_infra,oil_px,oil_eq` (percent) + `*_n` active counts.
- Raw spec `datasets/raw/thematic_factors_daily.yaml` mirroring `ff_factors_daily.yaml` (`tool: alpha_engine.factors_ingest.fetch_thematic`, `cadence: daily`, `warn_after: [8, day]`), staging `stg_thematic`, marts long.
- Freshness threshold for thematic: 8d (AUM lag). Informational only, per house semantics.
- Tests: `tests/test_thematic_construction.py` (lag/no-lookahead, NaN-before-inception, weights sum to 1, single-excess math) + offline parser fixtures in `test_factors_parsers.py` style.
- Branch: `feat/thematic-factors`. Phase 2 (firm-level betas `E=β·σ(F)`) explicitly out of scope.
