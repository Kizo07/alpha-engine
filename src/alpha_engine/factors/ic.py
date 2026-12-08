"""Information-coefficient analytics for cross-sectional factors.

An IC is the per-date cross-sectional correlation between a signal panel
and *forward* returns over a horizon. All functions take panels
(dates x tickers) and return date-indexed Series or summary dicts.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .prep import forward_returns

MIN_NAMES = 5  # minimum cross-section for a meaningful IC


def _rankdata(a: np.ndarray) -> np.ndarray:
    """Average-rank with NaN preserved; non-finite values (±inf) excluded.

    Vectorized through pandas' C row-ranker. NOTE: fixes a latent bug in
    the historical loop, which scattered ranks by argsort order but then
    overwrote sorted-space indices for tie runs — corrupting unrelated
    names whenever a cross-section contained ties away from identity
    order. Outputs are exact w.r.t. the intended semantics."""
    safe = np.where(np.isfinite(a), a, np.nan)
    return pd.DataFrame(safe).rank(axis=1, method="average",
                                   na_option="keep").to_numpy()


def _cross_corr(sig_vals: np.ndarray, ret_vals: np.ndarray,
                method: str) -> np.ndarray:
    """Per-date correlation between two value matrices; NaN where thin."""
    n_dates = sig_vals.shape[0]
    use_rank = method == "spearman"
    svals = _rankdata(sig_vals) if use_rank else sig_vals
    rvals = _rankdata(ret_vals) if use_rank else ret_vals
    okm = np.isfinite(svals) & np.isfinite(rvals)
    n = okm.sum(axis=1)
    sm = np.where(okm, svals, np.nan)
    rm = np.where(okm, rvals, np.nan)
    out = np.full(n_dates, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN slices
        smean = np.nanmean(sm, axis=1)
        rmean = np.nanmean(rm, axis=1)
        sd = np.nanstd(sm, axis=1)
        rd = np.nanstd(rm, axis=1)
        cov = np.nanmean(
            (sm - smean[:, None]) * (rm - rmean[:, None]), axis=1)
    good = (n >= MIN_NAMES) & (sd > 0) & (rd > 0)
    out[good] = cov[good] / (sd[good] * rd[good])
    return out


def information_coefficient(signal: pd.DataFrame, fwd_returns: pd.DataFrame,
                            method: str = "spearman") -> pd.Series:
    """IC series: cross-sectional corr(signal[t], fwd_returns[t]) per date.

    `fwd_returns` must already be forward-shifted (see prep.forward_returns);
    this module never shifts on its own so callers control alignment.
    """
    if method not in ("spearman", "pearson"):
        raise ValueError(f"unknown IC method: {method}")
    idx = signal.index.intersection(fwd_returns.index)
    cols = signal.columns.intersection(fwd_returns.columns)
    s = signal.reindex(index=idx, columns=cols).to_numpy(dtype=float)
    r = fwd_returns.reindex(index=idx, columns=cols).to_numpy(dtype=float)
    ic = _cross_corr(s, r, method)
    return pd.Series(ic, index=idx, name="ic").dropna()


def _as_finite_array(ic) -> np.ndarray:
    x = np.asarray(pd.to_numeric(pd.Series(np.asarray(ic, dtype=float)),
                                 errors="coerce"), dtype=float)
    return x[np.isfinite(x)]


def ic_summary(ic: pd.Series, periods_per_year: int = 12) -> dict:
    """Mean IC, ICIR (annualized), t-stat, hit rate, coverage stats.

    `periods_per_year`: sampling frequency of the IC series (12 monthly,
    252 daily); used only to annualize the information ratio.
    """
    x = _as_finite_array(ic)
    n = x.size
    if n < 2:
        return {"n": n, "ic_mean": np.nan, "ic_std": np.nan,
                "icir": np.nan, "tstat": np.nan, "hit_rate": np.nan}
    std = float(x.std(ddof=1))
    mean = float(x.mean())
    return {
        "n": int(n),
        "ic_mean": mean,
        "ic_std": std,
        "icir": mean / std * np.sqrt(periods_per_year) if std > 0 else np.nan,
        "tstat": mean / (std / np.sqrt(n)) if std > 0 else np.nan,
        "hit_rate": float((x > 0).mean()),
    }


def ic_decay(signal: pd.DataFrame, prices: pd.DataFrame,
             horizons: list[int] | None = None,
             method: str = "spearman",
             periods_per_year: int = 12) -> pd.DataFrame:
    """IC summary by forward horizon (the 'alpha decay' curve).

    Default horizons span 1 day to 1 year (trading days).
    """
    horizons = horizons or [1, 5, 10, 21, 63, 126, 252]
    fwd_out = forward_returns(prices, horizons)
    fwd = fwd_out if len(horizons) > 1 else {horizons[0]: fwd_out}
    # Spearman == Pearson on ranks: rank the signal panel once, not per
    # horizon (forward returns differ by horizon and must be re-ranked).
    sig_use, meth = signal, method
    if method == "spearman":
        sig_use = pd.DataFrame(
            _rankdata(signal.to_numpy(dtype=float)),
            index=signal.index, columns=signal.columns)
        meth = "pearson"
    rows = {}
    for h in horizons:
        ic = information_coefficient(sig_use, pd.DataFrame(fwd[h]),
                                     method=meth)
        rows[h] = ic_summary(ic, periods_per_year)
    return pd.DataFrame(rows).T.rename_axis("horizon")


def ic_seasonality(ic: pd.Series) -> pd.Series:
    """Mean IC by calendar month (1-12)."""
    vals = np.asarray(ic, dtype=float)
    ok = np.isfinite(vals)
    if not ok.any():
        out = pd.Series(dtype=float, name="mean_ic")
        out.index.name = "month"
        return out
    mcode = np.asarray(pd.DatetimeIndex(ic.index),
                       dtype="datetime64[M]").astype(np.int64)
    months = (mcode % 12 + 1)[ok]
    x = vals[ok]
    data = {int(m): float(x[months == m].mean()) for m in np.unique(months)}
    out = pd.Series(data, name="mean_ic")
    out.index.name = "month"
    return out


def ic_series_report(signal: pd.DataFrame, fwd_returns: pd.DataFrame,
                     periods_per_year: int = 12) -> dict:
    """IC series plus its summary and seasonality in one call."""
    ic = information_coefficient(signal, fwd_returns)
    return {
        "ic": ic,
        "summary": ic_summary(ic, periods_per_year),
        "seasonality": ic_seasonality(ic),
    }
