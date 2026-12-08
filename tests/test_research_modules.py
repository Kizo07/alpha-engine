import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alpha_engine.attribution import brinson_attribution, factor_attribution
from alpha_engine.factors.ml import combine_scores, walk_forward_scores
from alpha_engine.portfolio import Portfolio
from alpha_engine.risk_model import (estimate_factor_returns,
                                     factor_covariance, portfolio_risk,
                                     specific_risk)


@pytest.fixture(scope="module")
def market():
    rng = np.random.default_rng(17)
    idx = pd.bdate_range("2023-01-02", periods=300)
    cols = ["AAPL", "MSFT", "XOM", "JPM"]
    rets = rng.normal(0.0004, 0.01, (300, 4))
    prices = 100 * pd.DataFrame(1 + rets, index=idx, columns=cols).cumprod()
    return prices, rets


# ---------------- ml.py ----------------

def test_walk_forward_learns_true_feature():
    rng = np.random.default_rng(5)
    T, N = 900, 25
    idx = pd.bdate_range("2021-01-04", periods=T)
    cols = [f"S{i:02d}" for i in range(N)]
    f1 = rng.normal(0, 1, (T, N))
    f2 = rng.normal(0, 1, (T, N))
    drift = np.vstack([np.zeros((1, N)), 0.006 * f1[:-1]])
    rets = drift + rng.normal(0, 0.010, (T, N))
    prices = 100 * pd.DataFrame(1 + rets, index=idx, columns=cols).cumprod()
    feats = {"MOM": pd.DataFrame(f1, index=idx, columns=cols),
             "NOISE": pd.DataFrame(f2, index=idx, columns=cols)}
    res = walk_forward_scores(feats, prices, horizon=5, model="ridge",
                              min_train_dates=504)
    sc = res["scores"]
    assert int(sc.notna().any(axis=1).sum()) > 10
    coef = res["coef"].iloc[-1]
    assert abs(coef.get("MOM", 0.0)) > abs(coef.get("NOISE", 0.0))


def test_combine_scores_mean_rank():
    idx = pd.bdate_range("2024-01-01", periods=3)
    a = pd.DataFrame([[1.0, 2.0], [2.0, 1.0], [np.nan, 3.0]], index=idx,
                     columns=["X", "Y"])
    b = a * -1
    blend = combine_scores({"a": a, "b": b})
    assert blend.notna().any().any()


# ---------------- risk_model.py ----------------

def test_risk_model_recovery():
    rng = np.random.default_rng(13)
    T, N = 500, 40
    idx = pd.bdate_range("2022-01-03", periods=T)
    cols = [f"S{i:02d}" for i in range(N)]
    mkt = rng.normal(0.0003, 0.009, T)
    sret = rng.normal(0.0002, 0.005, T)
    beta = rng.uniform(0.6, 1.4, N)
    size = rng.normal(0, 1, N)
    sector = pd.Series(rng.choice(["Tech", "Energy", "Health"], N), index=cols)
    sec_eff = {"Tech": 0.0004, "Energy": -0.0002, "Health": 0.0001}
    idio = rng.normal(0, 0.008, (T, N))
    R = (mkt[:, None] * beta[None, :] + sret[:, None] * size[None, :]
         + np.array([[sec_eff[s]] for s in sector]).T + idio)
    returns = pd.DataFrame(R, index=idx, columns=cols)
    exposures = {
        "BETA": pd.DataFrame(np.tile(beta, (T, 1)), index=idx, columns=cols),
        "SIZE": pd.DataFrame(np.tile(size, (T, 1)), index=idx, columns=cols)}
    rm = estimate_factor_returns(returns, exposures, sector_of=sector)
    fr = rm["factor_returns"]
    assert np.corrcoef(fr["BETA"].to_numpy()[10:], mkt[10:])[0, 1] > 0.95
    cov = factor_covariance(fr, method="ewma")
    assert np.allclose(cov.to_numpy(), cov.to_numpy().T)
    assert np.linalg.eigvalsh(cov.to_numpy()).min() > -1e-12
    sv = specific_risk(rm["residuals"])
    tiv = 0.008 * np.sqrt(252)
    assert abs(float(sv.median()) - tiv) / tiv < 0.15
    pr = portfolio_risk(pd.Series(1 / N, index=cols),
                        pd.DataFrame({"BETA": beta, "SIZE": size}, index=cols),
                        cov, sv)
    assert pr["total_vol"] <= pr["common_vol"] + pr["specific_vol"] + 1e-9


# ---------------- attribution.py ----------------

def test_brinson_and_factor_attribution(market):
    prices, _ = market
    sector_of = pd.Series({"AAPL": "Tech", "MSFT": "Tech",
                           "XOM": "Energy", "JPM": "Fin"})
    months = prices.index.to_series().resample("ME").last()
    port_w = pd.DataFrame({"AAPL": 0.5, "MSFT": 0.5}, index=months)
    bench_w = pd.DataFrame(0.25, index=months, columns=prices.columns)
    br = brinson_attribution(port_w, bench_w, sector_of, prices)
    p = br["periods"]
    assert len(p) >= 8 and {"allocation", "selection", "interaction",
                            "active_total"}.issubset(p.columns)
    # Brinson identity: active_total == allocation + selection + interaction
    recon = (p["allocation"] + p["selection"] + p["interaction"]).abs()
    assert bool((recon - p["active_total"].abs()).le(1e-9).all())

    rng = np.random.default_rng(31)
    fd = prices.index[::5]
    mkt = pd.Series(rng.normal(0.0005, 0.008, len(fd)), index=fd)
    hml = pd.Series(rng.normal(0.0, 0.006, len(fd)), index=fd)
    noise = rng.normal(0, 0.002, len(fd))
    pret = pd.Series(1.2 * mkt.to_numpy() + 0.5 * hml.to_numpy() + noise,
                     index=fd)
    fa = factor_attribution(pret, pd.DataFrame({"mkt": mkt, "hml": hml}))
    assert abs(fa["factors"]["mkt"]["beta"] - 1.2) < 0.1
    assert abs(fa["factors"]["hml"]["beta"] - 0.5) < 0.08
    assert fa["r2"] > 0.9


# ---------------- portfolio.py ----------------

def test_portfolio_returns_turnover_and_persistence(tmp_path, market):
    prices, rets = market
    months = prices.index.to_series().resample("ME").last()
    long_rows = [{"date": d, "ticker": t, "weight": 0.5}
                 for d in months for t in ("AAPL", "MSFT")]
    pf = Portfolio.from_long(pd.DataFrame(long_rows), name="tech50")
    r = pf.daily_returns(prices)
    pos = int(prices.index.searchsorted(months.iloc[0])) + 1
    manual = 0.5 * rets[pos, 0] + 0.5 * rets[pos, 1]
    assert abs(r.iloc[pos] - manual) < 1e-12
    to = pf.turnover_series()
    assert to.notna().sum() == len(months) - 1
    summ = pf.summary(prices)
    assert "avg_one_way_turnover" in summ["metrics"]

    path = tmp_path / "tech50.parquet"
    pf.set_param("Benchmark", "SP500")
    pf.save(path)
    pf2 = Portfolio.load(path)
    assert pf2.name == "tech50" and pf2.params.get("Benchmark") == "SP500"
    assert np.allclose(pf2.weights.to_numpy(), pf.weights.to_numpy())
