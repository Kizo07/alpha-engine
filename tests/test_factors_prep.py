import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alpha_engine.factors.prep import (beta_vs_universe, forward_returns,
                                       group_neutralize, idio_vol,
                                       rank_norm, regress_neutralize,
                                       rebalance_schedule, universe_mask,
                                       window_to_days, winsorize,
                                       zscore_norm)


@pytest.fixture
def panel():
    rng = np.random.default_rng(7)
    idx = pd.bdate_range("2022-01-03", periods=500)
    rets = pd.DataFrame(rng.normal(0.0004, 0.01, (500, 5)),
                        index=idx, columns=list("ABCDE"))
    return rets


def test_window_to_days():
    assert window_to_days("1m") == 21
    assert window_to_days("2w") == 10
    assert window_to_days("1q") == 63
    assert window_to_days("1y") == 252
    assert window_to_days(30) == 30
    with pytest.raises(ValueError):
        window_to_days("1x")


def test_forward_returns_alignment(panel):
    prices = 100 * (1 + panel).cumprod()
    fr = pd.DataFrame(forward_returns(prices, 5))
    expected = prices.shift(-5) / prices - 1
    pd.testing.assert_frame_equal(fr, expected)
    # last h rows are NaN by construction (no future data)
    assert fr.iloc[-5:].isna().all().all()


def test_winsorize_bounds(panel):
    w = winsorize(panel, limit=1.0)
    dev = w.sub(panel.mean(axis=1), axis=0).abs()
    sd = panel.std(axis=1)
    assert bool(dev.le(sd * 1.0 + 1e-9, axis=0).all().all())


def test_zscore_and_rank(panel):
    z = zscore_norm(panel)
    assert np.allclose(z.mean(axis=1).dropna(), 0.0, atol=1e-12)
    r = rank_norm(panel)
    assert ((r >= 0) & (r <= 1)).all().all()


def test_group_neutralize_series_groups(panel):
    grp = pd.Series({"A": "T1", "B": "T2", "C": "T1", "D": "T2", "E": "T1"})
    z = zscore_norm(panel)
    gn = group_neutralize(z, grp)
    for g in ("T1", "T2"):
        cols = [c for c in panel.columns if grp[c] == g]
        assert np.allclose(gn[cols].mean(axis=1).dropna(), 0.0, atol=1e-12)


def test_beta_and_idio_vol(panel):
    rng = np.random.default_rng(11)
    idx = panel.index
    mkt = rng.normal(0.0004, 0.01, len(idx))
    rets = pd.DataFrame(0.0002 + mkt[:, None] +
                        rng.normal(0, 0.001, (len(idx), 5)),
                        index=idx, columns=panel.columns)
    b = beta_vs_universe(rets, market=pd.Series(mkt, index=idx))
    assert abs(b.iloc[-1].mean() - 1.0) < 0.05
    iv = idio_vol(rets, market=pd.Series(mkt, index=idx))
    true_iv = 0.001 * np.sqrt(252)
    assert abs(iv.iloc[-1].mean() - true_iv) < 0.6 * true_iv


def test_regress_neutralize_orthogonal_residuals(panel):
    rng = np.random.default_rng(3)
    control = pd.DataFrame(rng.normal(size=(500, 5)), index=panel.index,
                           columns=panel.columns)
    y = rank_norm(panel)
    out = regress_neutralize(y, {"ctrl": control})
    resid = out["residual"].to_numpy()
    ctrl = control.to_numpy()
    cors = []
    for t in range(100, 500):
        ok = np.isfinite(resid[t]) & np.isfinite(ctrl[t])
        if ok.sum() > 4:
            cors.append(np.corrcoef(resid[t][ok], ctrl[t][ok])[0, 1])
    assert float(np.nanmean(np.abs(cors))) < 0.05
    assert out["tstat"]["ctrl"].iloc[100:].notna().all()
    assert {"residual", "coef", "tstat"} == set(out.keys())


def test_universe_mask_and_rebalance_schedule(panel):
    mask = pd.DataFrame(True, index=panel.index, columns=panel.columns)
    mask.iloc[100:, 0] = False  # name A leaves the universe mid-sample
    (masked,) = universe_mask(mask, panel)
    assert masked["A"].iloc[150] != masked["A"].iloc[150]  # NaN
    rb = rebalance_schedule(panel.index, freq="ME")
    months = panel.index.to_period("M")
    assert len(rb) == months.nunique()
