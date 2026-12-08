import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alpha_engine.backtest.metrics import calmar, performance_report
from alpha_engine.indicators import ema, rsi, sma, zscore


def test_sma_constant_series():
    df = pd.DataFrame(5.0, index=pd.bdate_range("2024-01-01", periods=30),
                      columns=["A"])
    out = sma(df, window=10)
    assert out["A"].iloc[9] == 5.0
    assert out["A"].iloc[:9].isna().all()


def test_ema_reacts_faster_than_sma_on_jump():
    rng = np.random.default_rng(3)
    prices = pd.DataFrame(
        100 + rng.normal(0, 0.5, 100).cumsum(),
        index=pd.bdate_range("2024-01-01", periods=100), columns=["A"])
    prices.iloc[-1] = prices.iloc[-2] + 10.0
    e = ema(prices, window=20)["A"].iloc[-1]
    s = sma(prices, window=20)["A"].iloc[-1]
    assert e > s


def test_rsi_all_gains_is_100():
    prices = pd.DataFrame(np.arange(1, 41, dtype=float),
                          index=pd.bdate_range("2024-01-01", periods=40),
                          columns=["A"])
    out = rsi(prices, window=14)["A"]
    assert out.iloc[:14].isna().all()
    assert out.iloc[14] == 100.0


def test_rsi_all_losses_is_0():
    prices = pd.DataFrame(np.arange(40, 0, -1.0),
                          index=pd.bdate_range("2024-01-01", periods=40),
                          columns=["A"])
    out = rsi(prices, window=14)["A"]
    assert out.iloc[14] == 0.0


def test_zscore_cross_sectional():
    df = pd.DataFrame({"A": [1.0, 2.0], "B": [3.0, 4.0], "C": [5.0, 6.0]})
    z = zscore(df)
    assert np.allclose(z.mean(axis=1), 0.0, atol=1e-12)
    assert np.allclose(z.std(axis=1), 1.0, atol=1e-12)


def test_report_has_extended_metrics():
    rng = np.random.default_rng(5)
    rets = pd.Series(rng.normal(0.0005, 0.01, 300),
                     index=pd.bdate_range("2024-01-01", periods=300))
    eq = 100 * (1 + rets).cumprod()
    rep = performance_report(eq)
    for key in ("calmar", "win_rate", "best_day", "worst_day"):
        assert key in rep and np.isfinite(rep[key])
    assert 0.0 <= rep["win_rate"] <= 1.0
    assert rep["best_day"] >= rep["worst_day"]
    assert np.isfinite(calmar(eq))
