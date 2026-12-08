"""Tests for viz.py chart builders + HTML report assembly."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest


@pytest.fixture()
def equity() -> pd.Series:
    rng = np.random.default_rng(11)
    rets = rng.normal(0.0004, 0.01, 750)
    idx = pd.bdate_range("2023-01-02", periods=750)
    return pd.Series((1 + rets).cumprod(), index=idx, name="equity")


def test_equity_drawdown_figure(equity):
    from alpha_engine.viz import equity_drawdown
    fig = equity_drawdown(equity, benchmark=equity * 0.9)
    assert isinstance(fig, go.Figure)
    kinds = {t.type for t in fig.data}
    assert {"scatter"} <= kinds
    # two rows: strategy + benchmark in row 1, drawdown in row 2
    assert len(fig.data) == 3
    dd_trace = [t for t in fig.data if t.name == "Drawdown"][0]
    assert dd_trace.y.min() < 0 or (dd_trace.y == 0).all()


def test_equity_log_scale_auto():
    from alpha_engine.viz import equity_drawdown
    idx = pd.bdate_range("2023-01-02", periods=750)
    big = pd.Series(np.full(750, 1.01).cumprod(), index=idx)
    fig = equity_drawdown(big)  # ~2000x compounding triggers log axis
    assert fig.layout.yaxis.type == "log"


def test_ic_series_and_decay():
    from alpha_engine.viz import ic_decay, ic_series
    idx = pd.date_range("2024-01-31", periods=24, freq="ME")
    ic = pd.Series(np.random.default_rng(3).normal(0.03, 0.15, 24), index=idx)
    f1 = ic_series(ic)
    assert isinstance(f1, go.Figure) and len(f1.data) == 2  # bars + rolling
    decay = pd.DataFrame(
        {"ic_mean": [0.01, 0.02, 0.03], "tstat": [1.0, 2.0, 3.0],
         "icir": [0.1, 0.2, 0.3], "hit_rate": [0.52, 0.55, 0.58]},
        index=[5, 21, 63])
    f2 = ic_decay(decay)
    assert isinstance(f2, go.Figure)
    assert list(f2.data[0].x) == ["5", "21", "63"]


def test_quantile_wealth_and_coverage():
    from alpha_engine.viz import coverage, quantile_wealth
    idx = pd.bdate_range("2024-01-02", periods=100)
    w = pd.DataFrame({str(b): np.linspace(1, 1 + b / 10, 100)
                      for b in range(1, 6)}, index=idx)
    w["LS"] = w["5"] - w["1"] + 1.0
    fig = quantile_wealth(w)
    names = {t.name for t in fig.data}
    assert names == {"Q1", "Q2", "Q3", "Q4", "Q5", "L-S"}
    cov = pd.Series([400, 420, np.nan, 430],
                    index=pd.to_datetime(["2024-01-31", "2024-02-29",
                                          "2024-03-29", "2024-04-30"]))
    fcov = coverage(cov)
    assert isinstance(fcov, go.Figure) and len(fcov.data) == 1


def test_metrics_table():
    from alpha_engine.viz import metrics_table
    fig = metrics_table({
        "sharpe": 1.23, "cagr": 0.14, "n_days": 700,
        "equal_weight_benchmark": {"sharpe": 0.8},
    })
    assert isinstance(fig, go.Figure) and fig.data[0].type == "table"
    assert list(fig.data[0].header.values) == ["metric", "value"]
    assert "equal_weight_benchmark.sharpe" in list(fig.data[0].cells.values[0])


@pytest.mark.localdata
def test_assemble_and_build_report(tmp_path):
    from alpha_engine.viz import assemble_report, build_report
    idx = pd.bdate_range("2024-01-02", periods=200)
    eq = pd.Series(np.linspace(1, 1.3, 200), index=idx)
    figs = [("performance", equity_drawdown_local(eq))]
    path = assemble_report(figs, tmp_path / "r.html", "Trial Report",
                           meta={"a": 1})
    html = path.read_text(encoding="utf-8")
    assert "<h1>Trial Report</h1>" in html and "plotly" in html.lower()
    assert path.stat().st_size > 20_000  # CDN script tag still small-ish

    # full pipeline against the local store
    out = build_report("factor", signal_name="mom_126d", q=5, horizon=21,
                       start="2024-01-01")
    p = tmp_path / "factor_probe.html"
    out2 = build_report("factor", out_path=p, signal_name="reversal_5d",
                        horizon=5, start="2024-06-01")
    assert p.exists() and out2["charts"] == ["quantiles", "ic_series",
                                             "ic_decay", "coverage"]
    assert set(out["meta"]) >= {"signal", "q", "horizon", "ls_sharpe"}


def equity_drawdown_local(equity):
    from alpha_engine.viz import equity_drawdown
    return equity_drawdown(equity)


@pytest.mark.localdata
def test_build_backtest_report_smoke(tmp_path):
    from alpha_engine.viz import build_report
    out = build_report("backtest", lookback_days=63, top_n=5,
                       start="2024-01-01")
    assert out["size_kb"] > 10 and out["charts"][0] == "performance"
