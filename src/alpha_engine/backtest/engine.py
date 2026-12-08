"""The backtest engine: momentum, weight schedules and signal strategies on
the shared numba kernels (``backtest.kernels``).

Owner-approved semantics (F17, tests/golden/F17_BACKTEST_DIVERGENCE.md)
for the cross-sectional runners: equal weight at each rebalance,
positions drift between rebalances, fees on traded notional at the
rebalance, metrics over the full requested window. ``run_sma_cross`` is
the single-asset signal strategy (long/flat SMA crossover, next-open
fills in whole units, commission on entry and exit).

``backtest.vectorbt_runner`` / ``backtest.backtesting_runner`` remain as
import aliases for callers of the pre-v2 module names.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..indicators import rebalance_dates
from .metrics import performance_report, turnover

INIT_CASH = 1_000_000


def run_cross_sectional_momentum(
    prices: pd.DataFrame,
    lookback_days: int = 126,
    top_n: int = 20,
    rebalance: str = "ME",
    fees: float = 0.0005,
    start: str | None = None,
    end: str | None = None,
    rf: pd.Series | None = None,
    membership: pd.DataFrame | None = None,
) -> dict:
    """Cross-sectional momentum: each rebalance date, buy the top_n
    tickers by trailing `lookback_days` return, equal weight, long only;
    positions drift until the next rebalance and `fees` is charged on the
    traded notional at each rebalance. `rf` (per-period decimal Series)
    adds excess-return metrics to the report.

    `membership` (bool dates x tickers, True = index member that date)
    masks the price matrix AFTER forward-fill, so a name that leaves
    the index cannot be selected; a held name earns nothing while masked
    and is sold at the next rebalance. `membership=None` is the snapshot
    basis. Per-rebalance member counts are reported as `member_counts`.

    Returns {"metrics", "equity" (portfolio value from 1,000,000,
    rounded to cents), "weights" (target weights per date)}."""
    from .kernels import _require_numba, momentum_path, prepare_panel

    if prices.empty:
        raise ValueError("empty price matrix")
    if start:
        prices = prices[prices.index >= start]
    if end:
        prices = prices[prices.index <= end]
    prices = prices.dropna(axis=1, how="all").ffill()
    member_counts: dict[str, int] = {}
    aligned = None
    dates = rebalance_dates(prices.index, freq=rebalance)
    if membership is not None:
        aligned = membership.reindex(index=prices.index,
                                     columns=prices.columns)
        aligned = aligned.fillna(False).astype(bool)
        for d in dates:
            if d in aligned.index:
                member_counts[str(pd.Timestamp(d).date())] = \
                    int(aligned.loc[d].sum())
    if len(dates) == 0:
        raise ValueError("no rebalance dates in range")

    _require_numba()
    P, rets, valid = prepare_panel(prices, aligned)
    rb = np.asarray(prices.index.get_indexer(dates), dtype=np.int64)
    k = max(1, min(int(top_n), P.shape[1]))
    eq = np.empty(P.shape[0], np.float64)
    sel = np.empty((rb.shape[0], k), np.int64)
    momentum_path(P, rets, valid, rb, int(lookback_days), k, float(fees),
                  eq, sel)

    # Exported target weights: 1/n from each traded rebalance until the
    # next one (the schedule the equity path trades).
    W = np.zeros_like(P)
    T = P.shape[0]
    for i in range(rb.shape[0]):
        picks = sel[i][sel[i] >= 0]
        if picks.size == 0:
            continue
        end_loc = rb[i + 1] if i + 1 < rb.shape[0] else T
        W[rb[i]:end_loc, :] = 0.0
        W[rb[i]:end_loc, picks] = 1.0 / picks.size
    weights = pd.DataFrame(W, index=prices.index, columns=prices.columns)
    if aligned is not None:
        # A name that leaves the index mid-period must not read as held
        # in the weights artifact (its frozen value stays in the equity
        # until the next rebalance sells it).
        weights = weights.where(aligned, 0.0)

    equity = pd.Series(eq * INIT_CASH, index=prices.index)
    report = performance_report(equity, rf=rf)
    # benchmark over the membership-masked panel (a name counts only
    # while it is a member), as before the engine change
    close = prices if aligned is None else prices.where(aligned)
    bench_rets = close.pct_change().fillna(0.0).sum(axis=1) / close.shape[1]
    bench_equity = (1 + bench_rets).cumprod()
    bench_report = performance_report(bench_equity)
    report.update({
        "lookback_days": lookback_days,
        "top_n": top_n,
        "rebalance": rebalance,
        "fees": fees,
        "member_counts": member_counts,
        "n_tickers": int(close.shape[1]),
        "final_value": float(equity.iloc[-1]),
        "turnover": turnover(weights),
        "equal_weight_benchmark": {
            k: bench_report[k] for k in
            ("total_return", "cagr", "sharpe", "max_drawdown")
        },
    })
    return {
        "metrics": report,
        "equity": equity.rename("equity").round(2),
        "weights": weights,
    }


def run_weighted(
    prices: pd.DataFrame,
    weights: pd.DataFrame,
    fees: float = 0.0005,
) -> dict:
    """Backtest an explicit target-weight schedule (e.g. from an optimizer).

    `weights` rows are targets: the book trades to a row at the close of
    every date where the row differs from the previous one (the first
    non-zero row included), drifts in between, and pays `fees` on the
    traded notional. Weight left unallocated is cash. Same conventions as
    `run_cross_sectional_momentum`, so feeding it that function's
    exported weights (snapshot basis) reproduces its equity curve.

    Returns {"metrics" (+ fees, turnover = mean daily |dw| of the
    schedule), "equity" (growth of 1.0)}."""
    from .kernels import _require_numba, weighted_path

    aligned = prices.reindex(index=weights.index, columns=weights.columns).ffill()
    Wdf = weights.fillna(0.0)
    W = np.ascontiguousarray(Wdf.to_numpy(dtype=np.float64))
    P = aligned.to_numpy(dtype=np.float64)
    rets = np.zeros_like(P)
    with np.errstate(divide="ignore", invalid="ignore"):
        rets[1:] = P[1:] / P[:-1] - 1.0
    rets[~np.isfinite(rets)] = 0.0
    is_rb = np.zeros(W.shape[0], dtype=np.bool_)
    if W.shape[0]:
        is_rb[0] = bool(np.any(W[0] != 0.0))
        is_rb[1:] = np.any(W[1:] != W[:-1], axis=1)
    _require_numba()
    eq = np.empty(W.shape[0], np.float64)
    weighted_path(rets, W, is_rb, float(fees), eq)
    equity = pd.Series(eq, index=weights.index)
    to = turnover(Wdf)
    report = performance_report(equity)
    report.update({"fees": fees, "turnover": to})
    return {"metrics": report, "equity": equity.rename("equity")}


def run_sma_cross(
    ohlc: pd.DataFrame,
    fast: int = 20,
    slow: int = 50,
    cash: float = 1_000_000,
    commission: float = 0.0005,
) -> dict:
    """Single-asset SMA crossover (long/flat) on the numba engine.

    `ohlc` has open/high/low/close/volume columns (rows with any missing
    value are dropped). On each close where the `fast` SMA is above the
    `slow` SMA and the book is flat, buy at the next open with all equity
    in whole units; when fast < slow while long, sell at the next open.
    `commission` (fraction of notional) is paid on entry and exit. Same
    conventions (and numbers) as the backtesting.py ``Backtest(...,
    commission=...)`` run it replaces.

    Returns {"metrics" (+ final_value, trades = closed trades, win_rate in
    percent of closed trades), "equity" (cash value, rounded to cents)}."""
    from .kernels import _require_numba, sma_cross_path

    data = ohlc.rename(columns={
        "open": "Open", "high": "High", "low": "Low",
        "close": "Close", "volume": "Volume",
    })[["Open", "High", "Low", "Close", "Volume"]].dropna()
    if not data.index.is_monotonic_increasing:
        data = data.sort_index()
    close = data["Close"].astype(float)
    fast_ma = close.rolling(fast).mean().to_numpy(dtype=np.float64)
    slow_ma = close.rolling(slow).mean().to_numpy(dtype=np.float64)
    # first bar with both SMAs defined (+1: the decision bar needs a
    # previous bar); an SMA longer than the data leaves no signal at all
    warm = max(int(np.isnan(fast_ma).argmin()), int(np.isnan(slow_ma).argmin()))
    _require_numba()
    eq = np.empty(len(data), np.float64)
    stats = np.zeros(2, np.int64)
    sma_cross_path(np.ascontiguousarray(data["Open"].to_numpy(np.float64)),
                   np.ascontiguousarray(close.to_numpy(np.float64)),
                   fast_ma, slow_ma, 1 + warm, float(cash),
                   float(commission), 1.0 - np.finfo(float).eps, eq, stats)
    equity = pd.Series(eq, index=data.index, name="equity")
    n_trades = int(stats[0])
    report = performance_report(equity)
    report.update({
        "final_value": float(equity.iloc[-1]),
        "trades": n_trades,
        "win_rate": (float(stats[1]) / n_trades * 100) if n_trades
        else float("nan"),
    })
    return {"metrics": report, "equity": equity.round(2)}
