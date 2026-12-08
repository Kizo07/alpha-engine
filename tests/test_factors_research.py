import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alpha_engine.factors.ic import (ic_decay, ic_seasonality, ic_summary,
                                     information_coefficient)
from alpha_engine.factors.quantiles import (assign_quantiles,
                                            factor_report,
                                            quantile_backtest)


@pytest.fixture(scope="module")
def predictive_market():
    """Prices where a latent factor predicts next-day returns."""
    rng = np.random.default_rng(3)
    idx = pd.bdate_range("2021-01-04", periods=1000)
    cols = [f"S{i:02d}" for i in range(30)]
    latent = rng.normal(0, 1, (1000, 30))
    drift = np.vstack([np.zeros((1, 30)), 0.008 * latent[:-1]])
    rets = drift + rng.normal(0, 0.010, (1000, 30))
    prices = 100 * pd.DataFrame(1 + rets, index=idx, columns=cols).cumprod()
    signal = pd.DataFrame(latent, index=idx, columns=cols)
    return signal, prices


def test_assign_quantile_labels(predictive_market):
    sig, _ = predictive_market
    lab = assign_quantiles(sig, 5)
    vals = lab.dropna().to_numpy()
    assert set(np.unique(vals)) == {1, 2, 3, 4, 5}
    with pytest.raises(ValueError):
        assign_quantiles(sig, 1)


def test_ic_detects_predictive_signal(predictive_market):
    from alpha_engine.factors.prep import forward_returns
    sig, prices = predictive_market
    fwd = forward_returns(prices, 1)
    ic = information_coefficient(sig, pd.DataFrame(fwd), method="pearson")
    summ = ic_summary(ic, periods_per_year=252)
    assert summ["hit_rate"] > 0.85 and summ["icir"] > 3

    rnd = pd.DataFrame(np.random.default_rng(1).normal(
        size=sig.shape), index=sig.index, columns=sig.columns)
    icr = information_coefficient(rnd, pd.DataFrame(fwd))
    assert abs(float(icr.mean())) < 0.15


def test_ic_decay_monotone_for_persistent_signal(predictive_market):
    sig, prices = predictive_market
    dec = ic_decay(sig, prices, horizons=[1, 21])
    assert float(dec.loc[1, "ic_mean"]) > float(dec.loc[21, "ic_mean"])


def test_ic_seasonality_month_keys():
    ic = pd.Series([0.5, -0.3], index=pd.to_datetime(["2023-01-31", "2023-12-31"]))
    seas = ic_seasonality(ic)
    assert abs(seas[1] - 0.5) < 1e-12 and abs(seas[12] + 0.3) < 1e-12


def test_quantile_backtest_monotonicity_and_fees(predictive_market):
    sig, prices = predictive_market
    qb = quantile_backtest(sig, prices, q=5, rebalance="ME", fees=0.001)
    m = qb["metrics"]
    assert m["5"]["cagr"] > m["1"]["cagr"]
    assert m["LS"]["cagr"] > 0
    # fee drag strictly reduces the top-bin CAGR
    qb_free = quantile_backtest(sig, prices, q=5, fees=0.0)
    assert m["5"]["cagr_net"] < qb_free["metrics"]["5"]["cagr"]
    assert len(qb["coverage"]) > 20
    assert all(np.isfinite(v) for v in qb["avg_turnover"].values())
    assert qb["returns"]["LS"].shape[0] == prices.shape[0]


def test_quantile_backtest_no_lookahead(predictive_market):
    """Flipping the signal from date P onward must not touch any return
    before the first rebalance that uses perturbed data; returns must
    change only after that rebalance's labels take effect (t+1 rule)."""
    sig, prices = predictive_market
    sub_prices = prices.iloc[:300]
    base = quantile_backtest(sig.reindex(sub_prices.index), sub_prices, q=3)
    pert = sig.reindex(sub_prices.index).copy()
    flip_pos = 200
    pert.iloc[flip_pos:] *= -1.0
    after = quantile_backtest(pert, sub_prices, q=3)

    rb_dates = base["coverage"].index  # rebalances with valid signal
    first_perturbed_rb = next(d for d in rb_dates if d >= sub_prices.index[flip_pos])
    cutoff = sub_prices.index.get_loc(first_perturbed_rb)
    r_base = base["returns"][1].fillna(0).to_numpy()
    r_aft = after["returns"][1].fillna(0).to_numpy()
    # returns through the perturbed rebalance date itself still use old labels
    assert np.array_equal(r_base[:cutoff + 1], r_aft[:cutoff + 1])
    # ... and differ once those flipped labels take effect (t+1 rule)
    assert not np.allclose(r_base[cutoff + 1:], r_aft[cutoff + 1:])


def test_factor_report_shape(predictive_market):
    sig, prices = predictive_market
    fr = factor_report(sig, prices, q=5, horizons=[21])
    assert {"ic_summary", "ic", "ic_seasonality", "ic_decay",
            "quantiles", "long_short_metrics"} == set(fr.keys())
    assert fr["ic_summary"]["n"] > 500
