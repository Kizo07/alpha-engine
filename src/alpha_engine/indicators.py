from __future__ import annotations

import numpy as np
import pandas as pd


def momentum_score(prices: pd.DataFrame, lookback: int = 126,
                   skip_recent: int = 0) -> pd.DataFrame:
    past = prices.shift(skip_recent) if skip_recent else prices
    return past / past.shift(lookback) - 1.0


def rolling_volatility(prices: pd.DataFrame, window: int = 21,
                       ann: int = 252) -> pd.DataFrame:
    return prices.pct_change().rolling(window).std() * np.sqrt(ann)


def daily_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return prices.pct_change()


def rank_cross_sectional(df: pd.DataFrame, ascending: bool = False) -> pd.DataFrame:
    return df.rank(axis=1, ascending=ascending, pct=True)


def rebalance_dates(index: pd.DatetimeIndex, freq: str = "ME",
                    offset: int = 0) -> pd.DatetimeIndex:
    """Pick the last (or nth-from-last when offset>0) trading day of each period.

    Weekend dates in a legacy (pre-0.2) polluted index are never picked:
    each period contributes its last weekday date, and a period holding
    only weekend dates contributes nothing.
    """
    s = pd.Series(0, index=index)
    out = []
    for _, g in s.groupby(pd.Grouper(freq=freq)):
        cand = g.index[g.index.weekday < 5]
        if len(cand) == 0:
            continue
        pos = max(len(cand) - 1 - offset, 0)
        out.append(cand[pos])
    return pd.DatetimeIndex(out)


def sma(prices: pd.DataFrame, window: int = 50) -> pd.DataFrame:
    return prices.rolling(window).mean()


def ema(prices: pd.DataFrame, window: int = 50) -> pd.DataFrame:
    return prices.ewm(span=window, adjust=False).mean()


def rsi(prices: pd.DataFrame, window: int = 14) -> pd.DataFrame:
    """Wilder's RSI. RSI=100 when there are no losses in the window."""
    delta = prices.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / window, adjust=False,
                        min_periods=window).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, adjust=False,
                        min_periods=window).mean()
    rs = avg_gain / avg_loss
    return 100.0 - 100.0 / (1.0 + rs)


def zscore(df: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional z-score per row."""
    return df.sub(df.mean(axis=1), axis=0).div(df.std(axis=1), axis=0)
