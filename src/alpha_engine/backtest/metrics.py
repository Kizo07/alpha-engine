from __future__ import annotations

import numpy as np
import pandas as pd


def _align_rf(rf, index: pd.DatetimeIndex) -> pd.Series:
    """rf is a per-period DECIMAL rate: scalar or Series aligned by date.
    Series rf is reindexed onto the returns index with ffill (forward-only;
    backfilling would leak future rates). Raises if rf looks like percent."""
    if isinstance(rf, pd.Series):
        aligned = rf.reindex(index).ffill().fillna(0.0)
    else:
        aligned = pd.Series(float(rf), index=index)  # type: ignore[misc]
    if (aligned > 0.05).any():
        raise ValueError(
            "rf > 0.05 per period - pass decimals (0.0001), not percent")
    return aligned


def sharpe(returns: pd.Series, ann: int = 252, rf=None) -> float:
    """Sharpe of raw returns; with rf (per-period decimal, scalar or Series)
    computes the excess-return Sharpe."""
    r = returns.dropna()
    if len(r) < 2 or r.std() == 0:
        return float("nan")
    if rf is not None:
        r = r - _align_rf(rf, r.index)
    return float(r.mean() / r.std() * np.sqrt(ann))


def sortino(returns: pd.Series, ann: int = 252, rf=None) -> float:
    """Sortino; with rf the downside is measured on excess returns vs the
    rf target (excess < 0), per the standard definition."""
    r = returns.dropna()
    if rf is not None:
        r = r - _align_rf(rf, r.index)
    downside = r[r < 0].std()
    if len(r) < 2 or not downside or np.isnan(downside):
        return float("nan")
    return float(r.mean() / downside * np.sqrt(ann))


def max_drawdown(equity: pd.Series) -> float:
    if equity.empty:
        return float("nan")
    return float((equity / equity.cummax() - 1).min())


def cagr(equity: pd.Series, ann: int = 252) -> float:
    if len(equity) < 2:
        return float("nan")
    years = len(equity) / ann
    total = float(equity.iloc[-1] / equity.iloc[0])
    if total <= 0:
        return float("nan")
    return total ** (1 / years) - 1


def calmar(equity: pd.Series, ann: int = 252) -> float:
    mdd = max_drawdown(equity)
    c = cagr(equity, ann)
    if np.isnan(mdd) or np.isnan(c) or mdd == 0:
        return float("nan")
    return float(c / abs(mdd))


def turnover(weights: pd.DataFrame) -> float:
    changes = weights.diff().abs().sum(axis=1)
    return float(changes.mean())


def performance_report(equity: pd.Series, rf=None) -> dict:
    """When rf (per-period decimal, scalar or Series) is given, extra
    sharpe_excess / sortino_excess keys are added; existing keys unchanged."""
    returns = equity.pct_change()
    r = returns.dropna()
    report = {
        "start": str(equity.index[0].date()),
        "end": str(equity.index[-1].date()),
        "total_return": float(equity.iloc[-1] / equity.iloc[0] - 1),
        "cagr": cagr(equity),
        "sharpe": sharpe(returns),
        "sortino": sortino(returns),
        "calmar": calmar(equity),
        "max_drawdown": max_drawdown(equity),
        "volatility": float(returns.std() * np.sqrt(252)),
        "win_rate": float((r > 0).mean()) if len(r) else float("nan"),
        "best_day": float(r.max()) if len(r) else float("nan"),
        "worst_day": float(r.min()) if len(r) else float("nan"),
        "n_days": len(equity),
    }
    if rf is not None:
        report["sharpe_excess"] = sharpe(returns, rf=rf)
        report["sortino_excess"] = sortino(returns, rf=rf)
    return report
