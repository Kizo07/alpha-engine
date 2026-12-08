import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alpha_engine.factors.expressions import (FactorRegistry,
                                              evaluate_expression)


@pytest.fixture(scope="module")
def env():
    rng = np.random.default_rng(9)
    idx = pd.bdate_range("2022-01-03", periods=300)
    prices = pd.DataFrame(rng.normal(100, 1, (300, 4)).cumsum(axis=0) + 100,
                          index=idx, columns=list("ABCD"))
    return {"CLOSE": prices}, prices, idx


def test_arithmetic_and_scalars(env):
    e, _, _ = env
    out = evaluate_expression("log(CLOSE) - log(CLOSE)", e)
    assert out.notna().all().all() and np.allclose(out.to_numpy(), 0.0)
    nv = evaluate_expression(
        "nvl(NOPE, CLOSE)",
        {**e, "NOPE": pd.DataFrame(np.nan, index=e["CLOSE"].index,
                                   columns=e["CLOSE"].columns)})
    assert nv.equals(e["CLOSE"])


def test_timeseries_functions_match_pandas(env):
    e, prices, _ = env
    ma = evaluate_expression("@mavg(CLOSE, 20d)", e)
    assert np.allclose(ma.iloc[30].to_numpy(),
                       prices.rolling(20).mean().iloc[30].to_numpy())
    g = evaluate_expression("@mgrowth(CLOSE, 21)", e)
    assert np.allclose(g.iloc[40].to_numpy(),
                       (prices / prices.shift(21) - 1).iloc[40].to_numpy(),
                       equal_nan=True)
    mom = evaluate_expression("CLOSE / @mavg(CLOSE, 1m) - 1", e)
    z = evaluate_expression("@mzscore(CLOSE / @mavg(CLOSE, 1m) - 1, 3m)", e)
    mu = mom.rolling(63).mean()
    sd = mom.rolling(63).std()
    assert np.allclose(z.iloc[-1].to_numpy(),
                       ((mom - mu) / sd).iloc[-1].to_numpy(), equal_nan=True)


def test_slope_kernels_on_known_shapes():
    idx = pd.bdate_range("2022-01-03", periods=200)
    ones = lambda arr: pd.DataFrame(arr[:, None] * np.ones((1, 3)),
                                    index=idx, columns=list("XYZ"))
    ramp = evaluate_expression("@mslope(__R, 1q)", {"__R": ones(np.arange(200.0))})
    assert np.allclose(ramp.dropna().to_numpy(), 1.0, atol=1e-8)
    quad = evaluate_expression("@m2slope(__Q, 60d)", {"__Q": ones(np.arange(200.0) ** 2)})
    vals = quad.dropna().to_numpy()
    assert vals.size > 0 and np.allclose(vals, 1.0, atol=1e-6)


def test_ifelse_and_shift_method(env):
    e, prices, _ = env
    ie = evaluate_expression("ifelse(CLOSE > CLOSE.shift(1), 1.0, -1.0)", e)
    diff = prices.diff()
    want = np.where(np.asarray(diff > 0), 1.0, -1.0)  # NaN -> False -> -1
    assert np.allclose(ie.to_numpy(), want)


def test_registry_roundtrip(tmp_path, env):
    e, prices, _ = env
    regp = tmp_path / "custom_factors.yaml"
    reg = FactorRegistry(regp)
    reg.define("CloseToHigh=CLOSE/@mhigh(CLOSE, 1y)")
    reg.define("TrendSlope", "@mslope(CLOSE, 6m)")
    reg.save()
    reg2 = FactorRegistry.load(regp)
    assert set(reg2.factors) == {"CLOSETOHIGH", "TRENDSLOPE"}
    ref = prices / prices.rolling(252, min_periods=252).max()
    got = reg2.evaluate("closetohigh", e)
    assert np.allclose(got.iloc[-1].to_numpy(), ref.iloc[-1].to_numpy(),
                       equal_nan=True)


@pytest.mark.parametrize("bad", [
    "CLOSE.__class__", "__import__('os')", "@mfrob(CLOSE,1m)", "f(CLOSE)",
    "CLOSE; import os", "CLOSE.shift.__globals__",
])
def test_dsl_rejects_unsafe_syntax(env, bad):
    with pytest.raises(Exception):
        evaluate_expression(bad, env)


@pytest.mark.parametrize("expr", [
    "CLOSE.shift(-1)",
    "CLOSE.diff(-2)",
    "CLOSE.pct_change(-5)",
    "CLOSE.shift(periods=-1)",
    "CLOSE.shift(- 1)",
    "CLOSE.diff(periods=-3)",
    "CLOSE.pct_change(periods=-2)",
    "CLOSE.shift(-2).shift(1)",
    "CLOSE / CLOSE.shift(-1)",
])
def test_future_shift_rejected(env, expr):
    e, _, _ = env
    with pytest.raises(ValueError, match="future shift not allowed"):
        evaluate_expression(expr, e)


@pytest.mark.parametrize("expr", [
    "CLOSE.shift(0)",
    "CLOSE.shift(1)",
    "CLOSE.shift(+1)",
    "CLOSE.diff()",
    "CLOSE.pct_change()",
    "CLOSE.diff(2)",
    "CLOSE.pct_change(5)",
    "CLOSE.shift(periods=1)",
    "CLOSE.shift(periods=0)",
])
def test_causal_period_passes(env, expr):
    e, _, _ = env
    out = evaluate_expression(expr, e)
    assert isinstance(out, pd.DataFrame)
    assert out.shape == e["CLOSE"].shape


@pytest.mark.parametrize("expr", [
    "CLOSE.shift(X)",
    "CLOSE.shift(1 + 1)",
    "CLOSE.shift(abs(1))",
    "CLOSE.shift(1.5)",
])
def test_nonliteral_period_rejected(env, expr):
    e, _, _ = env
    with pytest.raises(ValueError, match="future shift not allowed"):
        evaluate_expression(expr, e)


def test_causal_period_is_actually_honoured(env):
    # L4a: kwargs must reach pandas, not be silently dropped (pre-fix bug
    # returned shift() default). Values, not just type/shape.
    e, prices, _ = env
    out = evaluate_expression("CLOSE.shift(periods=5)", e)
    pd.testing.assert_frame_equal(out, prices.shift(5))
    out2 = evaluate_expression("CLOSE.diff(periods=3)", e)
    pd.testing.assert_frame_equal(out2, prices.diff(3))


@pytest.mark.parametrize("expr", [
    'CLOSE.shift(freq="-2D")',
    'CLOSE.shift(freq="2D")',
    'CLOSE.shift(periods=1, freq="-2D")',
    'CLOSE.shift(1, "-2D")',
    "CLOSE.diff(periods=1, axis=1)",
    "CLOSE.shift(periods=1, axis=0)",
    "CLOSE.pct_change(periods=1, fill_method=None)",
    "CLOSE.shift(fill_value=0)",
])
def test_nonperiod_kwargs_rejected(env, expr):
    # H1/L6: freq/axis/fill_value must fail closed, never reach pandas.
    e, _, _ = env
    with pytest.raises(ValueError, match="future shift not allowed"):
        evaluate_expression(expr, e)


def test_registry_define_rejects_freq_bypass(tmp_path):
    reg = FactorRegistry(tmp_path / "reg.yaml")
    with pytest.raises(ValueError, match="future shift not allowed"):
        reg.define("BadFreq", 'CLOSE.shift(freq="-2D")')
    assert "BADFREQ" not in reg.factors


def test_registry_load_rejects_stored_future_shift(tmp_path):
    # L5: poisoned registry surfaces at load, file left untouched.
    import yaml
    p = tmp_path / "reg.yaml"
    p.write_text(yaml.safe_dump(
        {"factors": {"BAD": "CLOSE.shift(-1)", "GOOD": "CLOSE.shift(1)"}}))
    before = p.read_text()
    with pytest.raises(ValueError, match="stored factor BAD"):
        FactorRegistry.load(p)
    assert p.read_text() == before


def test_registry_define_rejects_future_shift(tmp_path):
    reg = FactorRegistry(tmp_path / "reg.yaml")
    with pytest.raises(ValueError, match="future shift not allowed"):
        reg.define("Bad=CLOSE.shift(-1)")
    with pytest.raises(ValueError, match="future shift not allowed"):
        reg.define("Bad2", "CLOSE.shift(periods=-2)")
    reg.define("Good=CLOSE.shift(1)")
    assert "GOOD" in reg.factors


def test_truncation_property_random_panels():
    rng = np.random.default_rng(42)
    idx = pd.bdate_range("2020-01-02", periods=200)
    panel = pd.DataFrame(
        rng.normal(100, 5, (200, 6)).cumsum(axis=0) + 200,
        index=idx, columns=list("ABCDEF"))
    exprs = [
        "CLOSE.shift(5)",
        "CLOSE.diff(3)",
        "CLOSE.pct_change(10)",
        "CLOSE / CLOSE.shift(10) - 1",
        "@mavg(CLOSE, 20d)",
        "@mgrowth(CLOSE, 21d)",
        "ifelse(CLOSE > CLOSE.shift(1), 1.0, -1.0)",
    ]
    cut_positions = [80, 120, 160, 199]
    for expr in exprs:
        full = evaluate_expression(expr, {"CLOSE": panel})
        for t in cut_positions:
            trunc_env = {"CLOSE": panel.iloc[: t + 1]}
            truncated = evaluate_expression(expr, trunc_env)
            # outputs at/below t must be identical (no look-ahead)
            pd.testing.assert_frame_equal(
                full.iloc[: t + 1], truncated, check_exact=True,
            )
