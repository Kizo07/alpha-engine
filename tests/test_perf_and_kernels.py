import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alpha_engine.backtest.kernels import run_sweep
from alpha_engine.optimize import (optimize_black_litterman,
                                   optimize_mvo)
from alpha_engine.perf import hardware_profile, tune_duckdb_connection


@pytest.fixture(scope="module")
def five_assets():
    rng = np.random.default_rng(19)
    idx = pd.bdate_range("2022-01-03", periods=500)
    cols = ["AAPL", "MSFT", "XOM", "JPM", "TLT"]
    mu = np.array([0.0008, 0.0007, 0.0020, 0.0005, 0.0002])
    rets = rng.normal(mu[:, None] if False else mu[None, :], 0.010, (500, 5))
    rets += 0.05 * rng.normal(0, 0.009, (500, 1))
    prices = 100 * pd.DataFrame(np.cumprod(1 + rets, axis=0),
                                index=idx, columns=cols)
    return prices


def test_mvo_sector_cap_binds(five_assets):
    uncapped = optimize_mvo(five_assets, "max_sharpe")
    capped = optimize_mvo(five_assets, "max_sharpe",
                          sector_map={"Fossil": ["XOM"]},
                          sector_caps={"Fossil": 0.20})
    assert capped["weights"].get("XOM", 0.0) <= 0.21
    assert uncapped["weights"].get("XOM", 0.0) >= \
        capped["weights"].get("XOM", 0.0) - 1e-6


def test_black_litterman_respects_views(five_assets):
    bl = optimize_black_litterman(
        five_assets, views={"AAPL": 0.25, "TLT": 0.02},
        view_confidences={"AAPL": 0.8, "TLT": 0.4})
    assert bl["weights"]["AAPL"] > 0
    bl2 = optimize_black_litterman(five_assets, views={"AAPL": 0.25})
    assert bl2["weights"]
    with pytest.raises(ValueError):
        optimize_black_litterman(five_assets, views={"ZZZ": 1.0})


# ---------------- kernels ----------------

def _hand_drift_reference(prices, lb, k, fees):
    """Equal weight top-k at each month end, drift between, fees on traded
    notional (tests/golden/F17_BACKTEST_DIVERGENCE.md "Hand B")."""
    from alpha_engine.indicators import rebalance_dates
    mom = prices / prices.shift(lb) - 1
    rbs = set(rebalance_dates(prices.index, "ME"))
    rets = prices.pct_change().fillna(0.0)
    hold = pd.Series(0.0, index=prices.columns)
    eq = [1.0]
    for t in range(1, len(prices)):
        d_prev = prices.index[t - 1]
        if d_prev in rbs:
            sc = mom.loc[d_prev].dropna()
            if not sc.empty:
                new = pd.Series(0.0, index=prices.columns)
                sel = sc.nlargest(k).index
                new[sel] = 1.0 / len(sel)
                eq[-1] *= 1 - fees * float((new - hold).abs().sum())
                hold = new
        r = rets.iloc[t]
        eq.append(eq[-1] * (1 + float((hold * r).sum())))
        g = hold * (1 + r)
        hold = g / g.sum() if g.sum() > 0 else g
    return pd.Series(eq, index=prices.index)


def test_momentum_engines_agree():
    """F17: runner, sweep kernel and run_weighted implement one strategy
    (equal-weight top-N, drift, fee on traded notional, full-window
    metrics) and match an independent pandas reference."""
    from alpha_engine.backtest.metrics import performance_report
    from alpha_engine.backtest.engine import (
        run_cross_sectional_momentum, run_weighted)
    rng = np.random.default_rng(23)
    T, N = 700, 30
    idx = pd.bdate_range("2019-01-02", periods=T)
    cols = [f"S{i:03d}" for i in range(N)]
    mu = rng.uniform(-0.0005, 0.0025, N)
    prices = 100 * pd.DataFrame(
        np.cumprod(1 + rng.normal(mu[None, :], 0.012, (T, N)), axis=0),
        index=idx, columns=cols)
    lb, k, fees = 63, 5, 0.001
    ref = performance_report(_hand_drift_reference(prices, lb, k, fees))
    run = run_cross_sectional_momentum(prices, lookback_days=lb, top_n=k,
                                       fees=fees)
    m = run["metrics"]
    sw = run_sweep(prices, [lb], [k], fees=fees)
    assert sw["device"] == "cpu"
    row = sw["results"].loc[(lb, k)]
    rw = run_weighted(prices, run["weights"], fees=fees)["metrics"]
    for key, kkey in (("cagr", "cagr"), ("sharpe", "sharpe"),
                      ("max_drawdown", "max_drawdown"),
                      ("volatility", "vol")):
        assert abs(m[key] - ref[key]) < 1e-9, key
        assert abs(float(row[kkey]) - m[key]) < 1e-9, key
        assert abs(rw[key] - m[key]) < 1e-9, key
    # membership mask: a masked name is never selected
    member = pd.DataFrame(True, index=idx, columns=cols)
    best = (prices.iloc[-1] / prices.iloc[0]).idxmax()
    member[best] = False
    masked = run_cross_sectional_momentum(prices, lookback_days=lb,
                                          top_n=k, fees=fees,
                                          membership=member)
    assert float(masked["weights"][best].abs().sum()) == 0.0
    sw_m = run_sweep(prices, [lb], [k], fees=fees, membership=member)
    assert abs(float(sw_m["results"].loc[(lb, k), "cagr"])
               - masked["metrics"]["cagr"]) < 1e-9


def test_sweep_grid_and_gpu_fallback():
    rng = np.random.default_rng(24)
    T, N = 800, 30
    idx = pd.bdate_range("2020-01-02", periods=T)
    cols = [f"S{i:03d}" for i in range(N)]
    rets = rng.normal(0.0004, 0.01, (T, N))
    prices = 100 * pd.DataFrame(np.cumprod(1 + rets, axis=0),
                                index=idx, columns=cols)
    res = run_sweep(prices, lookbacks=[63, 126], topns=[5, 10],
                    use_gpu=True if _cuda_usable() else False)
    assert res["results"].notna().all().all()
    assert res["device"] in ("cpu", "cuda")


def _cuda_usable() -> bool:
    try:
        from numba import cuda
        return cuda.is_available()
    except Exception:
        return False


# ---------------- perf.py ----------------

def test_hardware_profile():
    prof = hardware_profile()
    assert prof["cpu_cores_logical"] >= 1
    assert 0.5 <= prof["duckdb_memory_gb"] <= 32
    assert prof["ram_total_gb"] > 0


def test_tune_duckdb_connection():
    import duckdb
    con = duckdb.connect(":memory:")
    tune_duckdb_connection(con)
    n_threads = con.execute(
        "SELECT current_setting('threads')").fetchone()[0]
    assert int(n_threads) >= 1
    con.close()


def test_float32_matrix_halves_memory():
    from alpha_engine.perf import float32_matrix
    df = pd.DataFrame(np.random.rand(100, 20))
    out = float32_matrix(df)
    assert str(out.dtypes.iloc[0]) == "float32"
    assert df.shape == out.shape
