"""External-data extension layer: free/public sources beyond the core
price + factor stack. Each source is a ``sources/<name>.yaml`` spec run
by the fetch engine (``alpha_engine.fetch``): guarded writes (never
destroy existing parquet on failure), parquet outputs under data/,
per-source tolerance, landing zone, block/warn severity.

Registry source names (CLI: alpha-engine ext refresh --source X):
    pit_universe      point-in-time S&P500 membership (Wayback/Wikipedia)
    edgar             SEC XBRL companyfacts (+dei shares outstanding)
    form4             Form 4 insider transactions
    thirteenf         institutional holdings (configured filers)
    earnings          earnings dates (yfinance)
    french_ind        Ken French industry portfolios (daily)
    globalq           Hou-Xue-Zhang q-factor/mispricing factors
    cboe              CBOE vol complex histories (VIX/VIX3M/VVIX/SKEW/OVX)
    finra_si          FINRA consolidated short interest
    cftc              CFTC commitments of traders (disaggregated)
    macro_sentiment   EPU / GPR / Shiller CAPE
    fomc              FOMC meeting calendar + document links
    pageviews         Wikipedia pageviews per ticker (attention)
    lse_stocks_daily  LSE daily 1d stock candles (incremental)
    lse_yields_daily  LSE daily government-bond yield series
    lse_fundamentals  LSE financial reports + snapshots + divs/splits
    lse_insider       LSE insider transactions (NOT 13F holdings)
"""

from __future__ import annotations

from ..fetch.spec import group_names


def refresh_ext(cfg: dict | None = None,
                sources: list[str] | None = None,
                tickers: list[str] | None = None) -> dict:
    """Run extension sources (group ``ext``) with per-source tolerance;
    ``{name: {"ok", "path"|"error"}}``. Unknown names raise ValueError.

    tickers limits universe-keyed sources (edgar/form4/earnings/finra_si/
    pageviews/lse_*) to a subset; default is the full local universe.
    """
    from ..fetch import run_sources

    res = run_sources("ext", cfg, sources=sources, tickers=tickers,
                      unknown="raise")
    return {k: v.legacy() for k, v in res.items()}


#: registry order of ``alpha-engine ext list`` (spec ``order``)
EXT_SOURCE_NAMES = group_names("ext")
