"""QuantFlow identity, PNG export, and flagship exhibit builders."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def _px_series(n=120, seed=7):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2024-01-02", periods=n)
    return pd.Series((1 + rng.normal(0.001, 0.02, n)).cumprod() * 100,
                     index=idx)


def test_save_figure_writes_png(tmp_path):
    pytest.importorskip("kaleido")
    from alpha_engine.viz import equity_drawdown, save_figure
    out = save_figure(equity_drawdown(_px_series()), tmp_path / "eq.png",
                      width=700, height=400, scale=1)
    assert out.is_file() and out.stat().st_size > 5_000


def test_quantflow_identity_no_stock_defaults():
    from alpha_engine import viz
    px = _px_series()
    figs = [
        viz.equity_drawdown(px, benchmark=px * 0.9, theme="quantflow-dark"),
        viz.ic_series(pd.Series(np.linspace(-0.1, 0.1, 24),
                                index=pd.date_range("2024-01-31", periods=24,
                                                    freq="ME")),
                      theme="quantflow-dark"),
        viz.quantile_wealth(pd.DataFrame(
            {str(b): np.linspace(1, 1 + b / 10, 50) for b in range(1, 6)}),
            theme="quantflow-dark"),
        viz.price_technicals(px, theme="quantflow-dark"),
        viz.waterfall_bridge(["A", "B", "C"], [10, 5, 15],
                             theme="quantflow-dark"),
        viz.metrics_table({"sharpe": 1.2}, theme="quantflow-dark"),
    ]
    banned = ("#636efa", "#ef553b", "#00cc96", "#ab63fa")
    for fig in figs:
        assert fig.layout.paper_bgcolor == "#0a0d12"
        blob = fig.to_json().lower()
        for bad in banned:
            assert bad not in blob, f"stock plotly color {bad} leaked"
    light = viz.equity_drawdown(px, theme="quantflow-light")
    assert light.layout.paper_bgcolor == "#e5ddcc"


def test_new_exhibit_builders_smoke():
    from alpha_engine import viz
    px = _px_series()
    fan = viz.scenario_fan(pd.DataFrame({
        "bear": np.linspace(300, 280, 6), "base": np.linspace(300, 400, 6),
        "bull": np.linspace(300, 520, 6)}))
    assert {t.name for t in fan.data} == {"Bull", "Bear", "Base"}
    attr = viz.attribution_bars({"a": 0.03, "b": -0.01})
    assert len(attr.data[0].x) == 2
    comps = viz.comps_bars({"X": 20.0, "Y": 30.0}, "Fwd P/E", highlight=["Y"])
    assert list(comps.data[0].x) == ["X", "Y"]  # sorted ascending
    ev = viz.event_timeline([("2024-03-01", "Earnings")], px)
    assert len(ev.layout.shapes) == 1
    ev2 = viz.event_timeline(pd.DataFrame(
        {"date": ["2024-03-01"], "label": ["E"]}))
    assert len(ev2.layout.shapes) == 1
    with pytest.raises(ValueError, match="start and a total"):
        viz.waterfall_bridge(["only"], [1])


def test_stamp_caption_and_formatters():
    from alpha_engine import viz
    fig = viz.stamp(viz.coverage(pd.Series([10, 20])), asof="2026-09-02",
                    source="unit")
    assert fig.layout.meta["asof"] == "2026-09-02"
    assert viz.caption("2026-09-02", "unit") == (
        "As of 2026-09-02 · Source: unit")
    assert viz.fmt_pct(0.234) == "23.4%"
    assert viz.fmt_bps(0.0062) == "62 bps"
    assert viz.fmt_mult(23.46) == "23.5x"
    assert viz.fmt_pct(float("nan")) == "-"
    md = viz.metrics_markdown({"b": 2, "a": {"c": 0.5}}, "Cap.")
    assert md.splitlines()[0] == "| Metric | Value |"
    assert "| a.c | 0.5 |" in md and md.rstrip().endswith(": Cap.")


def test_assemble_uses_figure_names(tmp_path):
    from alpha_engine.viz import assemble_report, equity_drawdown
    path = assemble_report([("My Section", equity_drawdown(_px_series()))],
                           tmp_path / "r.html", "T")
    html = path.read_text(encoding="utf-8")
    assert "<h2 id='my-section'>My Section</h2>" in html
