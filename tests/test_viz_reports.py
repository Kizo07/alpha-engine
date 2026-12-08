"""Tests for the complete-report charting gaps: attribution, risk,
composition, rolling risk, fundamentals, tables, and the single-name /
portfolio report kinds (all synthetic data, no local store)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest


def _brinson_frames():
    idx = pd.to_datetime(["2025-03-31", "2025-06-30", "2025-09-30"])
    periods = pd.DataFrame(
        {"allocation": [0.002, -0.001, 0.003],
         "selection": [0.004, 0.002, -0.002],
         "interaction": [0.0005, -0.0005, 0.001],
         "active_total": [0.0065, 0.0005, 0.002]},
        index=idx)
    cumulative = pd.Series([0.0065, 0.007, 0.009], index=idx)
    return periods, cumulative


def test_brinson_effects_panels():
    from alpha_engine.viz import brinson_effects
    periods, cumulative = _brinson_frames()
    fig = brinson_effects(periods, cumulative)
    assert isinstance(fig, go.Figure)
    bars = [t for t in fig.data if t.type == "bar"]
    assert {t.name for t in bars} == {"Allocation", "Selection",
                                      "Interaction"}
    assert any(t.name == "Cumulative active" for t in fig.data)
    # without cumulative: single panel, bars only
    fig2 = brinson_effects(periods)
    assert len([t for t in fig2.data if t.type == "bar"]) == 3


def test_brinson_effects_needs_effect_columns():
    from alpha_engine.viz import brinson_effects
    with pytest.raises(ValueError, match="allocation"):
        brinson_effects(pd.DataFrame({"a": [1.0]}))


def test_brinson_effects_accepts_json_round_trip():
    from alpha_engine.viz import brinson_effects
    periods, cumulative = _brinson_frames()
    records = periods.reset_index().rename(
        columns={"index": "date"}).to_dict(orient="records")
    cum = {str(d.date()): float(v) for d, v in cumulative.items()}
    # mimics the brinson_attribution MCP tool payload
    fig = brinson_effects(records, cum)
    assert any(t.name == "Cumulative active" for t in fig.data)


def test_risk_decomposition_vols_and_exposures():
    from alpha_engine.viz import risk_decomposition
    fig = risk_decomposition({
        "total_vol": 0.18, "common_vol": 0.15, "specific_vol": 0.10,
        "factor_exposures": {"MOMENTUM": 0.4, "VOLATILITY": -0.2,
                             "SIZE": 0.1},
    })
    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 2  # vol bars + exposure bars
    assert list(fig.data[0].x) == ["Total", "Common", "Specific"]
    assert set(fig.data[1].y) == {"MOMENTUM", "VOLATILITY", "SIZE"}


def test_weights_donut_other_bucket():
    from alpha_engine.viz import weights_donut
    w = {f"N{i:02d}": 1.0 for i in range(12)}
    fig = weights_donut(w, top_n=10)
    labels = list(fig.data[0].labels)
    assert len(labels) == 11 and "Other" in labels
    assert float(np.sum(fig.data[0].values)) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="empty"):
        weights_donut({})


def test_sector_allocation_with_and_without_benchmark():
    from alpha_engine.viz import sector_allocation
    port = {"Tech": 0.5, "Energy": 0.3, "Banks": 0.2}
    solo = sector_allocation(port)
    assert len(solo.data) == 1
    both = sector_allocation(port, {"Tech": 0.4, "Energy": 0.1,
                                    "Banks": 0.2})
    assert {t.name for t in both.data} == {"Portfolio", "Benchmark"}


def test_rolling_risk_panels_and_short_guard():
    from alpha_engine.viz import rolling_risk
    idx = pd.bdate_range("2024-01-02", periods=200)
    rets = pd.Series(np.random.default_rng(7).normal(0.0005, 0.01, 200),
                     index=idx)
    fig = rolling_risk(rets, window=63)
    assert len(fig.data) == 2
    assert {t.name for t in fig.data} == {"Vol", "Sharpe"}
    with pytest.raises(ValueError, match="at least"):
        rolling_risk(rets.iloc[:10], window=63)


def test_financials_trend_bars_and_lines():
    from alpha_engine.viz import financials_trend
    df = pd.DataFrame(
        {"revenue": [100.0, 110.0, 121.0], "eps": [2.0, 2.3, 2.1]},
        index=["2023", "2024", "2025"])
    fig = financials_trend(df, bar_cols=["revenue"])
    kinds = {t.type for t in fig.data}
    assert kinds == {"bar", "scatter"}
    # lines-only frame still works
    fig2 = financials_trend(df[["eps"]])
    assert {t.type for t in fig2.data} == {"scatter"}


def test_dataframe_table():
    from alpha_engine.viz import dataframe_table
    df = pd.DataFrame({"weight": [0.5, 0.3], "sector": ["Tech", "Banks"]},
                      index=["AAA", "BBB"])
    fig = dataframe_table(df, title="Holdings")
    assert fig.data[0].type == "table"
    assert list(fig.data[0].header.values) == ["", "weight", "sector"]
    with pytest.raises(ValueError, match="empty"):
        dataframe_table(pd.DataFrame())


def test_portfolio_report_figs_graceful_panels():
    from alpha_engine.viz import portfolio_report_figs
    periods, cumulative = _brinson_frames()
    figs, meta = portfolio_report_figs(
        {"AAA": 0.5, "BBB": 0.3, "CCC": 0.2},
        bench_weights={"AAA": 0.3, "BBB": 0.3, "DDD": 0.4},
        sector_of={"AAA": "Tech", "BBB": "Tech", "CCC": "Energy",
                   "DDD": "Banks"},
        brinson={"periods": periods, "cumulative": cumulative},
        risk={"total_vol": 0.18, "common_vol": 0.15,
              "specific_vol": 0.10,
              "factor_exposures": {"MOMENTUM": 0.4}})
    assert [n for n, _ in figs] == ["weights", "sectors", "attribution",
                                    "risk"]
    assert meta["n_names"] == 3 and meta["top_name"] == "AAA"
    assert meta["herfindahl"] == pytest.approx(0.38)
    # weights-only still builds
    figs2, _ = portfolio_report_figs({"AAA": 1.0, "BBB": 1.0})
    assert [n for n, _ in figs2] == ["weights"]
    with pytest.raises(ValueError, match="empty"):
        portfolio_report_figs({})


def test_single_name_report_figs_with_mock_store(monkeypatch):
    from alpha_engine import viz
    idx = pd.bdate_range("2024-01-02", periods=120)
    rng = np.random.default_rng(9)
    px = pd.Series(100 * (1 + rng.normal(0.001, 0.02, 120)).cumprod(),
                   index=idx)
    frame = pd.DataFrame({"ticker": "AAA", "date": idx,
                          "close": px.values, "adj_close": px.values,
                          "volume": np.full(120, 1_000_000)})
    import alpha_engine.catalog as catalog
    monkeypatch.setattr(catalog, "price_history",
                        lambda *a, **k: frame)
    figs, meta = viz.single_name_report_figs(
        "aaa", comps={"AAA": 20.0, "BBB": 25.0}, comps_metric="P/E",
        scenario=pd.DataFrame({"bear": [90.0, 95.0], "base": [100.0, 110.0],
                               "bull": [110.0, 130.0]}),
        events=[(idx[10], "earnings")], levels={"support": 90.0})
    assert [n for n, _ in figs] == ["price & momentum",
                                    "return distribution", "peer comps",
                                    "scenario fan", "catalysts",
                                    "key levels"]
    assert meta["symbol"] == "AAA" and meta["n_days"] == 120


def test_assemble_report_intro_and_toc(tmp_path):
    from alpha_engine.viz import assemble_report, weights_donut
    figs = [("weights", weights_donut({"A": 0.6, "B": 0.4})),
            ("sectors", weights_donut({"A": 0.5, "B": 0.5}))]
    path = assemble_report(figs, tmp_path / "r.html", "Review",
                           intro="Lead-in <with> escaping & check.")
    html = path.read_text(encoding="utf-8")
    assert "Lead-in &lt;with&gt; escaping &amp; check." in html
    assert "<ul class='toc'>" in html
    assert "<a href='#weights'>1. weights</a>" in html
    # figure headers keep their exact legacy format
    assert "<h2 id='weights'>weights</h2>" in html


def test_build_portfolio_report_end_to_end(tmp_path):
    from alpha_engine.viz import build_report
    out = build_report("portfolio", out_path=tmp_path / "p.html",
                       weights={"AAA": 0.5, "BBB": 0.5},
                       intro="Quarterly review.")
    assert out["charts"] == ["weights"]
    assert (tmp_path / "p.html").exists()


def test_report_cli_new_kinds(tmp_path):
    from alpha_engine.cli import _parse_weights_arg, main
    assert _parse_weights_arg("AAPL:0.5, junk, MSFT:abc") == {"AAPL": 0.5}
    out = tmp_path / "cli.html"
    rc = main(["report", "portfolio", "--weights", "AAA:0.5,BBB:0.5",
               "--out", str(out)])
    assert rc == 0 and out.exists()
    # missing required args fail cleanly instead of raising TypeError
    assert main(["report", "portfolio", "--out", str(out)]) == 1
    assert main(["report", "single_name", "--out", str(out)]) == 1
