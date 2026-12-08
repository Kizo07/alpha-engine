import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alpha_engine.backtest.engine import run_cross_sectional_momentum
from alpha_engine.catalog import adj_close_matrix, latest_quotes, price_history
from alpha_engine.indicators import rebalance_dates
from alpha_engine.ingest import _normalize


def synthetic_prices(n_tickers=10, n_days=600, seed=11):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-02", periods=n_days)
    rets = rng.normal(0.0004, 0.015, size=(n_days, n_tickers))
    rets[0] = 0
    prices = 100 * np.exp(np.cumsum(rets, axis=0))
    return pd.DataFrame(prices, index=dates,
                        columns=[f"T{i:03d}" for i in range(n_tickers)])


def test_momentum_weights_persist_between_rebalances():
    prices = synthetic_prices()
    res = run_cross_sectional_momentum(prices, lookback_days=63, top_n=3,
                                       rebalance="ME", fees=0.0005)
    w = res["weights"]
    nz = int((w.sum(axis=1) > 0).sum())
    n_rebalances = len(rebalance_dates(prices.index, freq="ME"))
    assert nz > n_rebalances * 2
    assert np.isfinite(res["metrics"]["turnover"])
    assert res["metrics"]["turnover"] >= 0


def test_rebalance_dates_offset_semantics():
    idx = pd.bdate_range("2024-01-01", periods=90)
    last = rebalance_dates(idx, freq="ME")
    assert all(d in idx for d in last)
    off1 = rebalance_dates(idx, freq="ME", offset=1)
    assert len(off1) == len(last)
    for a, b in zip(off1, last):
        assert a <= b
        assert idx.get_loc(a) == idx.get_loc(b) - 1


@pytest.mark.localdata
def test_catalog_parameterized_queries_safe():
    evil = "AAPL') OR ('1'='1"
    assert adj_close_matrix([evil]).empty
    assert latest_quotes([evil]).empty
    assert price_history(evil).empty
    assert price_history("'; DROP TABLE prices;--").empty


def test_normalize_maps_stock_splits():
    raw = pd.DataFrame({
        "Open": [10.0], "High": [11.0], "Low": [9.0], "Close": [10.5],
        "Adj Close": [10.0], "Volume": [1000],
        "Dividends": [0.0], "Stock Splits": [4.0],
    }, index=pd.DatetimeIndex([pd.Timestamp("2024-01-02")], name="Date"))
    out = _normalize(raw)
    assert out["splits"].iloc[0] == 4.0
    assert out["dividends"].iloc[0] == 0.0
    assert list(out.columns) == [
        "open", "high", "low", "close", "adj_close", "volume",
        "dividends", "splits"]
