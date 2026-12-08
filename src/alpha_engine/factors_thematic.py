"""Thematic factor construction: AI-theme / AI-infra / oil-price / oil-equity.

Pure, NaN-preserving functions mirrored from the AI-Factor reference
(``AI-Factor/src/pipelines/construct_factors.py``), restated on the engine's
wide-panel convention (rows = dates, columns = tickers, values = float;
missing data stays NaN; every function preserves shape unless documented).

Construction (daily excess returns, point-in-time, market-implied):

- ``ai_theme`` — AUM-weighted basket of AI-theme ETFs (semis excluded):
  ``F_t = Σ w_e,t · (r_e,t − rf_t)`` with weights from AUM forward-filled to
  daily and lagged one day (``groupby.shift(1)``, no lookahead). ETFs lacking
  AUM that day are dropped from both numerator and denominator.
- ``ai_infra`` / ``oil_eq`` — single-ETF excess: ``F_t = r_ETF,t − rf_t``.
- ``oil_px`` — AUM-weighted basket of oil-price ETFs (levered excluded).

Universe discipline: an ETF contributes only from its ``first_return_date``
(the first date a return is computable); the factor is NaN before any
constituent is valid (``min_count=1``), never a fake 0.0.

``rf`` must already be a *daily decimal* series aligned to the return panel's
index (engine source of truth: ``marts.risk_free_daily``); this module never
pulls FRED or resamples rf itself.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

BUCKETS = ("theme", "infra", "oil_px", "oil_eq", "excluded")
UNIVERSE_COLUMNS = ["ticker", "bucket", "inception_date",
                    "inclusion_start_date", "first_return_date"]

#: factor name -> universe bucket feeding it
FACTOR_BUCKETS = {
    "ai_theme": "theme",
    "ai_infra": "infra",
    "oil_px": "oil_px",
    "oil_eq": "oil_eq",
}

#: single-ETF excess factors: bucket -> primary ETF (alt)
SINGLE_ETF = {
    "ai_infra": ("SOXX", "SMH"),
    "oil_eq": ("XLE", "XOP"),
}


def load_universe(path: str | Path | None = None) -> pd.DataFrame:
    """Load the ETF universe table (see THEMATIC_FACTORS_SPEC.md).

    Columns: ``ticker, bucket(theme|infra|oil_px|oil_eq|excluded),
    inception_date, inclusion_start_date, first_return_date`` — date columns
    parsed to timezone-naive normalized Timestamps. Ticker index is unique
    and sorted; rows with an unknown bucket raise ``ValueError``.

    ``path`` defaults to ``<repo>/data/factors/etf_universe.csv``.
    """
    if path is None:
        path = Path(__file__).resolve().parents[2] / "data" / "factors" / "etf_universe.csv"
    uni = pd.read_csv(path)
    missing = [c for c in UNIVERSE_COLUMNS if c not in uni.columns]
    if missing:
        raise ValueError(f"universe file missing columns: {missing}")
    for col in ("inception_date", "inclusion_start_date", "first_return_date"):
        uni[col] = pd.to_datetime(uni[col], errors="raise").dt.tz_localize(None).dt.normalize()
    bad = sorted(set(uni.loc[~uni["bucket"].isin(BUCKETS), "bucket"].astype(str)))
    if bad:
        raise ValueError(f"unknown bucket(s) in universe: {bad}")
    if uni["ticker"].duplicated().any():
        dupes = uni.loc[uni["ticker"].duplicated(), "ticker"].tolist()
        raise ValueError(f"duplicate tickers in universe: {dupes}")
    if (uni["first_return_date"] < uni["inception_date"]).any():
        raise ValueError("first_return_date before inception_date")
    return uni.set_index("ticker").sort_index()


def _mask_inception(panel: pd.DataFrame, universe: pd.DataFrame) -> pd.DataFrame:
    """Point-in-time mask: an ETF is active from its first_return_date on.

    Returns a boolean DataFrame aligned to ``panel`` (True = tradable);
    tickers absent from the universe are never active.
    """
    members = universe.reindex(panel.columns)
    dates = panel.index
    starts = members["first_return_date"]
    before = pd.DataFrame(True, index=dates, columns=panel.columns)
    for t in panel.columns:
        s = starts.get(t, pd.NaT)
        if pd.isna(s):
            before[t] = False  # not in universe: never tradable
        else:
            before[t] = dates >= s
    return before


def thematic_weights(aum: pd.DataFrame, universe: pd.DataFrame,
                     ) -> pd.DataFrame:
    """Daily AUM weights ``w_e,t = AUM_e,t-1 / Σ_j AUM_j,t-1``.

    ``aum``: wide panel (dates x tickers) of AUM in any consistent unit.
    Universe members are active only from their ``first_return_date``;
    pre-inception AUM is masked out before filling (a snapshot AUM value
    must not create a weight for an ETF that did not exist yet). AUM is
    then forward-filled to daily *per ticker* and lagged one trading day
    via ``shift(1)`` so day-t weights use only information through t-1 (no
    lookahead). ETFs with no lagged AUM (NaN after ffill + shift, e.g.
    before their first observation) are dropped from both numerator and
    denominator that day — but once observed, AUM ffills indefinitely
    (snapshot-backfill compromise, mirroring AI-Factor). Weights on rows
    with at least one valid ETF sum to 1; all-NaN rows stay all-NaN.
    """
    aum = aum.where(_mask_inception(aum, universe))
    lagged = aum.ffill().shift(1)
    valid = lagged.notna()
    totals = lagged.where(valid).sum(axis=1, min_count=1)
    weights = lagged.div(totals, axis=0)
    weights = weights.where(valid)
    return weights


def construct_theme_basket(returns: pd.DataFrame, aum: pd.DataFrame,
                           rf: pd.Series, universe: pd.DataFrame,
                           bucket: str = "theme",
                           ) -> pd.DataFrame:
    """AUM-weighted basket of excess returns: ``F_t = Σ w_e,t·(r_e,t − rf_t)``.

    ``returns``: wide panel of daily decimal returns (dates x tickers);
    ``aum``: matching wide panel of AUM; ``rf``: daily decimal Series
    reindexed to ``returns.index``. Only universe members in ``bucket``,
    active from their ``first_return_date``, with lagged AUM that day,
    contribute. NaN returns propagate via ``min_count=1``: if every active
    constituent's return is missing the factor is NaN, never 0.

    Returns a DataFrame with columns ``factor`` (basket excess return) and
    ``n_active`` (number of contributing constituents), indexed by date.
    """
    if bucket not in BUCKETS:
        raise ValueError(f"unknown bucket: {bucket}")
    tickers = [t for t in returns.columns
               if universe["bucket"].get(t) == bucket]
    if not tickers:
        return pd.DataFrame({"factor": np.nan, "n_active": 0},
                            index=returns.index)
    rets = returns[tickers]
    aum_b = aum.reindex(index=returns.index, columns=tickers)
    mask = _mask_inception(rets, universe)
    rets = rets.where(mask)
    w = thematic_weights(aum_b, universe)
    w = w.reindex(index=returns.index, columns=tickers)
    rf_d = pd.Series(rf, index=rf.index if isinstance(rf, pd.Series) else None
                     ).reindex(returns.index)
    excess = rets.sub(rf_d, axis=0)
    wvalid = w.notna() & mask
    contrib = w.where(wvalid) * excess
    factor = contrib.sum(axis=1, min_count=1)
    # a date with weights but zero finite contributions -> NaN (not 0.0)
    n_finite = contrib.notna().sum(axis=1)
    factor = factor.where(n_finite > 0)
    n_active = wvalid.sum(axis=1)
    return pd.DataFrame({"factor": factor, "n_active": n_active},
                        index=returns.index)


def construct_single_excess(returns: pd.DataFrame, rf: pd.Series,
                            universe: pd.DataFrame, ticker: str,
                            alt: str | None = None,
                            ) -> pd.Series:
    """Single-ETF excess return: ``F_t = r_ticker,t − rf_t``.

    Falls back to ``alt`` on dates where the primary ticker has no valid
    return (before inception / missing). Contributions start only at the
    ETF's ``first_return_date`` per the universe table; NaN before any
    valid return (never 0). Returns a daily-decimal Series on
    ``returns.index``.
    """
    if ticker not in universe.index:
        raise KeyError(f"{ticker} not in universe")
    out = pd.Series(np.nan, index=returns.index, dtype=float)
    used = [t for t in (ticker, alt) if t and t in returns.columns
            and t in universe.index]
    for t in used:
        mask = _mask_inception(returns[[t]], universe)[t]
        r = returns[t].where(mask)
        out = out.fillna(r)
    rf_d = pd.Series(rf).reindex(returns.index)
    return out - rf_d
