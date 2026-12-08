"""Quantile-basket factor backtesting.

At each rebalance date the cross-section of a signal is ranked into q bins;
bins are held until the next rebalance and evaluated on daily returns,
plus a self-financing long-short spread (top minus bottom bin).
Timing convention: labels formed at date t earn returns from the next
session on (no look-ahead).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..backtest.metrics import cagr, max_drawdown, sharpe
from .ic import ic_decay, ic_seasonality, ic_summary, information_coefficient
from .prep import forward_returns, rebalance_schedule


def assign_quantiles(signal: pd.DataFrame, q: int = 5) -> pd.DataFrame:
    """Bin labels 1..q per date (1 = lowest signal); NaN where signal is NaN."""
    if q < 2:
        raise ValueError("q must be >= 2")
    pct = signal.rank(axis=1, pct=True)
    lab = np.ceil(pct * q)
    return lab.clip(1, q)


def _basket_returns(rets: np.ndarray, labels: np.ndarray) -> dict[int, np.ndarray]:
    """Equal-weight mean daily return per bin from aligned value matrices."""
    out: dict[int, np.ndarray] = {}
    finite_bins = labels[np.isfinite(labels)]
    if finite_bins.size == 0:
        raise ValueError("no valid labels")
    bins = np.unique(finite_bins)
    for b in bins:
        mask = labels == b
        count = (mask & np.isfinite(rets)).sum(axis=1)
        ssum = np.where(mask & np.isfinite(rets), rets, 0.0).sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[int(b)] = np.where(count > 0, ssum / count, np.nan)
    return out


def _one_way_turnover(old: set, new: set) -> float:
    """One-way turnover of an equal-weight basket: fraction of names sold."""
    if not old or not new:
        return float("nan")
    return len(old - new) / len(old)


def _bin_wealth(series: pd.Series) -> pd.Series:
    return (1 + series.fillna(0.0)).cumprod()


def quantile_backtest(signal: pd.DataFrame, prices: pd.DataFrame, q: int = 5,
                      rebalance: str = "ME", fees: float = 0.0,
                      start: str | None = None,
                      end: str | None = None) -> dict:
    """Run a quantile-basket backtest of `signal` against `prices`.

    Returns {"labels", "returns", "wealth", "metrics", "turnover",
    "coverage"}; metrics cover bins 1..q plus 'LS' (top minus bottom).
    `fees` charges one-way turnover at each rebalance (per side).
    """
    if start or end:
        mask = pd.Series(True, index=prices.index)
        if start:
            mask &= prices.index >= start
        if end:
            mask &= prices.index <= end
        prices = pd.DataFrame(prices.loc[np.asarray(mask, dtype=bool)])
    cols = signal.columns.intersection(prices.columns)
    didx0 = pd.DatetimeIndex(prices.index)
    signal = pd.DataFrame(signal.reindex(index=didx0, columns=cols))
    prices = pd.DataFrame(
        prices.reindex(index=didx0, columns=cols)).ffill()

    didx = pd.DatetimeIndex(prices.index)
    rb_all = rebalance_schedule(didx, freq=rebalance)
    # rank ONLY on rebalance dates; bins are held between rebalances
    sig_rb = signal.reindex(index=rb_all, columns=cols)
    labels_at_rb = pd.DataFrame(assign_quantiles(sig_rb, q=q))
    keep = np.asarray(labels_at_rb.notna().any(axis=1))
    labels_at_rb = pd.DataFrame(labels_at_rb.loc[rb_all[keep]])
    rb_dates = rb_all[keep]
    if len(rb_dates) < 3:
        raise ValueError("not enough rebalance dates with valid signal")

    # hold labels until next rebalance; positions formed at t earn from t+1
    all_labels = pd.DataFrame(labels_at_rb.reindex(didx).ffill())
    eff_labels = all_labels.shift(1)

    rets = prices.pct_change()
    bin_rets = _basket_returns(
        rets.to_numpy(dtype=float), eff_labels.to_numpy(dtype=float))
    returns_df = pd.DataFrame(bin_rets, index=prices.index)
    returns_df["LS"] = returns_df[q] - returns_df[1]

    # turnover + coverage at each rebalance date
    to_rows: dict = {}
    cov_rows: dict = {}
    prev: dict[int, set] = {b: set() for b in range(1, q + 1)}
    have_prev = False
    for d in rb_dates:
        row = labels_at_rb.loc[d].dropna()
        cov_rows[d] = int(len(row))
        members = {b: set(row.index[row == float(b)]) for b in range(1, q + 1)}
        if have_prev:
            to_rows[d] = {b: _one_way_turnover(prev[b], members[b])
                          for b in range(1, q + 1)}
        prev, have_prev = members, True
    turnover = pd.DataFrame(to_rows).T.rename_axis("date")
    coverage = pd.Series(cov_rows, name="coverage").rename_axis("date")

    wealth = returns_df.apply(_bin_wealth)

    fee_drag: dict[int, pd.Series] = {}
    if fees > 0:
        for b in range(1, q + 1):
            drag = pd.Series(0.0, index=returns_df.index)
            hits = returns_df.index.isin(turnover.index)
            drag[hits] = fees * turnover[b].reindex(
                returns_df.index[hits]).fillna(0.0).to_numpy()
            fee_drag[b] = drag

    metrics: dict[str, dict] = {}
    rvals = returns_df.to_numpy(dtype=float)
    for j, col in enumerate(returns_df.columns):
        sr = pd.Series(rvals[:, j], index=returns_df.index)
        wf = _bin_wealth(sr)
        m = {
            "cagr": cagr(wf),
            "vol": float(np.nanstd(rvals[:, j]) * np.sqrt(252)),
            "sharpe": sharpe(sr),
            "max_drawdown": max_drawdown(wf),
            "total_return": float(wf.iloc[-1] - 1),
            "n_days": int(np.isfinite(rvals[:, j]).sum()),
        }
        if fees > 0 and col in fee_drag:
            net = sr - fee_drag[col]
            m["cagr_net"] = cagr(_bin_wealth(net))
            m["sharpe_net"] = sharpe(net)
        metrics[str(col)] = m

    avg_turnover: dict[str, float] = {}
    for b in range(1, q + 1):
        if b in turnover.columns:
            avg_turnover[str(b)] = float(
                np.nanmean(np.asarray(turnover[b], dtype=float)))
        else:
            avg_turnover[str(b)] = float("nan")

    return {
        "labels": all_labels,
        "returns": returns_df.round(8),
        "wealth": wealth,
        "metrics": metrics,
        "avg_turnover": avg_turnover,
        "turnover": turnover,
        "coverage": coverage,
        "q": q,
        "rebalance": rebalance,
        "fees": fees,
    }


def factor_report(signal: pd.DataFrame, prices: pd.DataFrame, q: int = 5,
                  horizons: list[int] | None = None,
                  rebalance: str = "ME",
                  method: str = "spearman",
                  periods_per_year: int | None = None) -> dict:
    """Full single-factor evaluation: IC analytics + quantile backtest.

    Combines IC stats (mean/ICIR/t-stat/hit-rate), IC decay across
    horizons, seasonality, per-bin performance, long-short metrics,
    turnover, and coverage into one tearsheet dictionary.
    """
    ppy = periods_per_year or {"W": 52}.get(rebalance.upper(), 12)
    hzs = horizons or [21]
    fwd_out = forward_returns(prices, hzs)
    fmain = pd.DataFrame(fwd_out if len(hzs) == 1 else fwd_out[hzs[0]])
    ic = information_coefficient(signal, fmain, method=method)
    qb = quantile_backtest(signal, prices, q=q, rebalance=rebalance)
    decay = ic_decay(signal, prices, horizons=horizons, method=method,
                     periods_per_year=ppy)
    return {
        "ic_summary": ic_summary(ic, periods_per_year=ppy),
        "ic": ic,
        "ic_seasonality": ic_seasonality(ic),
        "ic_decay": decay,
        "quantiles": qb,
        "long_short_metrics": qb["metrics"]["LS"],
    }
