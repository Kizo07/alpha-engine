"""Phase-1 chart-diversity builders: contract tests across all themes.

Every builder must accept theme=None + the four named themes, return a
go.Figure whose paper/plot backgrounds match the palette, and raise
ValueError on empty/bad input. No matplotlib anywhere.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

from alpha_engine import viz
from alpha_engine.viz import (
    LEDGER_DARK,
    LEDGER_LIGHT,
    QUANTFLOW_DARK,
    QUANTFLOW_LIGHT,
)

THEMES = {
    None: viz.THEME["paper_bg"],
    "quantflow-dark": QUANTFLOW_DARK["paper_bg"],
    "quantflow-light": QUANTFLOW_LIGHT["paper_bg"],
    "ledger-dark": LEDGER_DARK["paper_bg"],
    "ledger-light": LEDGER_LIGHT["paper_bg"],
}

rng = np.random.default_rng(7)


def _paper(fig):
    return fig.layout.paper_bgcolor


@pytest.fixture()
def xy():
    x = np.linspace(0, 10, 40) + rng.normal(0, 0.3, 40)
    y = 2.0 * x + rng.normal(0, 1.5, 40)
    return x, y, [f"S{i}" for i in range(40)]


@pytest.fixture()
def corr():
    cols = ["A", "B", "C", "D"]
    arr = rng.uniform(-1, 1, (4, 4))
    arr = (arr + arr.T) / 2
    np.fill_diagonal(arr, 1.0)
    return pd.DataFrame(arr, index=cols, columns=cols)


@pytest.fixture()
def monthly():
    idx = pd.date_range("2020-01-31", periods=36, freq="ME")
    return pd.Series(rng.normal(0.008, 0.04, 36), index=idx)


def test_scatter_xy_themes_and_trend(xy):
    x, y, lab = xy
    for theme, paper in THEMES.items():
        fig = viz.scatter_xy(x, y, labels=lab, title="t", theme=theme)
        assert isinstance(fig, go.Figure)
        assert _paper(fig) == paper
    fig = viz.scatter_xy(x, y, trend=True)
    assert any("OLS" in (t.name or "") for t in fig.data)
    fig2 = viz.scatter_xy(x, y, trend=False)
    assert not any("OLS" in (t.name or "") for t in fig2.data)


def test_scatter_xy_bubbles_and_nonnfinite(xy):
    x, y, lab = xy
    fig = viz.scatter_xy(x, y, labels=lab, size=np.abs(y), theme="ledger-dark")
    assert _paper(fig) == LEDGER_DARK["paper_bg"]
    xb = np.append(x, [np.nan, np.inf])
    yb = np.append(y, [1.0, 2.0])
    fig = viz.scatter_xy(xb, yb)
    assert len(fig.data[0].x) == len(x)
    with pytest.raises(ValueError):
        viz.scatter_xy([np.nan], [np.inf])


def test_corr_heatmap(corr):
    for theme, paper in THEMES.items():
        fig = viz.corr_heatmap(corr, title="t", theme=theme)
        assert isinstance(fig, go.Figure)
        assert _paper(fig) == paper
        assert fig.data[0].type == "heatmap"
    with pytest.raises(ValueError):
        viz.corr_heatmap(pd.DataFrame(np.ones((2, 3))))
    with pytest.raises(ValueError):
        viz.corr_heatmap(pd.DataFrame())


def test_seasonality_grid(monthly):
    for theme, paper in THEMES.items():
        fig = viz.seasonality_grid(monthly, title="t", theme=theme)
        assert _paper(fig) == paper
    fig = viz.seasonality_grid(monthly, theme="ledger-light")
    assert _paper(fig) == LEDGER_LIGHT["paper_bg"]
    assert len(fig.data[0].y) == 3  # 2020..2022
    # Year rows are integers on a linear axis (numeric strings mistype the
    # axis on static export: unfilled cells + labels dropped to the x-axis).
    # Explicit tickvals keep half-year ghost ticks (2021.5) off the axis.
    assert all(isinstance(v, int) for v in fig.data[0].y)
    assert list(fig.layout.yaxis.tickvals) == [2020, 2021, 2022]
    assert len(fig.layout.annotations) == 36  # 3y x 12m, all labeled
    wide = pd.DataFrame({"Jan": [0.01], "Feb": [-0.02]}, index=[2024])
    assert viz.seasonality_grid(wide).data[0].type == "heatmap"
    with pytest.raises(ValueError):
        viz.seasonality_grid(pd.Series([0.1, 0.2]))


def test_distribution_box_modes():
    groups = {"bull": rng.normal(0.01, 0.03, 200),
              "bear": rng.normal(-0.012, 0.05, 200)}
    for theme, paper in THEMES.items():
        for mode in ("box", "violin"):
            fig = viz.distribution_box(groups, mode=mode, theme=theme)
            assert _paper(fig) == paper
    assert viz.distribution_box(groups, mode="box").data[0].type == "box"
    assert viz.distribution_box(groups, mode="violin").data[0].type == "violin"
    with pytest.raises(ValueError):
        viz.distribution_box(groups, mode="hist")
    with pytest.raises(ValueError):
        viz.distribution_box({"empty": []})


def test_treemap_weights():
    w = {"AAPL": 0.35, "MSFT": 0.30, "NVDA": 0.20, "Other": 0.15}
    g = {"AAPL": "Mag7", "MSFT": "Mag7", "NVDA": "Mag7"}
    for theme, paper in THEMES.items():
        fig = viz.treemap_weights(w, groups=g, theme=theme)
        assert _paper(fig) == paper
        assert fig.data[0].type == "treemap"
    with pytest.raises(ValueError):
        viz.treemap_weights({})


def test_mix_area():
    idx = pd.date_range("2023-01-01", periods=12, freq="ME")
    mix = pd.DataFrame({"Azure": np.linspace(0.3, 0.45, 12),
                        "Office": np.linspace(0.4, 0.35, 12),
                        "Rest": np.linspace(0.3, 0.2, 12)}, index=idx)
    for theme, paper in THEMES.items():
        fig = viz.mix_area(mix, theme=theme)
        assert _paper(fig) == paper
    fig = viz.mix_area(mix, as_pct=False, theme="ledger-dark")
    assert fig.layout.yaxis.title.text == "level"
    # groupnorm percent already scales 0-100: suffix, never "%" format
    assert viz.mix_area(mix).layout.yaxis.ticksuffix == "%"
    with pytest.raises(ValueError):
        viz.mix_area(pd.DataFrame())


def test_radar_profile_cap():
    prof = {"MSFT": [0.8, 0.6, 0.9, 0.4, 0.7],
            "NVDA": [0.9, 0.9, 0.5, 0.8, 0.6]}
    cats = ["value", "growth", "quality", "momentum", "lowvol"]
    for theme, paper in THEMES.items():
        fig = viz.radar_profile(prof, categories=cats, theme=theme)
        assert _paper(fig) == paper
    big = {f"P{i}": [0.5] * 5 for i in range(5)}
    with pytest.raises(ValueError, match="max_profiles"):
        viz.radar_profile(big, categories=cats)
    with pytest.raises(ValueError, match="mismatch"):
        viz.radar_profile(prof, categories=["a", "b"])
    # polar disc must sit on the theme plot background (white-disc bug)
    for theme, paper in THEMES.items():
        fig = viz.radar_profile(prof, categories=cats, theme=theme)
        pal = viz._pal(theme)
        assert fig.layout.polar.bgcolor == pal["plot_bg"]


def test_coef_intervals():
    coefs = {"HML": 0.12, "MOM": -0.05, "SMB": 0.03}
    lo = {"HML": 0.02, "MOM": -0.11, "SMB": -0.04}
    hi = {"HML": 0.22, "MOM": 0.01, "SMB": 0.10}
    for theme, paper in THEMES.items():
        fig = viz.coef_intervals(coefs, lo, hi, theme=theme)
        assert _paper(fig) == paper
        assert fig.data[0].error_x is not None
    plain = viz.coef_intervals(coefs, theme="ledger-light")
    assert plain.data[0].error_x.array is None
    # Long y labels must not clip: automargin grows the left margin
    assert viz.coef_intervals(
        {"MOM (momentum)": 0.1}, theme="ledger-light"
    ).layout.yaxis.automargin is True
    with pytest.raises(ValueError):
        viz.coef_intervals({})


def test_price_technicals_candle():
    idx = pd.date_range("2024-01-01", periods=60, freq="B")
    close = 100 + np.cumsum(rng.normal(0, 1, 60))
    ohlc = pd.DataFrame({"open": close - rng.uniform(0, 1, 60),
                         "high": close + rng.uniform(0, 1.5, 60),
                         "low": close - rng.uniform(0, 1.5, 60),
                         "close": close}, index=idx)
    for theme in ("quantflow-dark", "ledger-dark", "ledger-light", None):
        fig = viz.price_technicals(pd.Series(close, index=idx), ohlc=ohlc,
                                   theme=theme)
        assert fig.data[0].type == "candlestick"
        # single-panel by design (finance traces duplicate across
        # subplots on current plotly.js): no second x-axis, MAs + BB kept
        assert "xaxis2" not in fig.layout
        kinds = [t.name for t in fig.data]
        assert kinds[:3] == ["OHLC", "MA20", "MA50"] and "BB+" in kinds
    with pytest.raises(ValueError, match="needs close"):
        viz.price_technicals(pd.Series(close, index=idx),
                             ohlc=ohlc.drop(columns=["close"]))


def test_export_smoke(tmp_path):
    from PIL import Image

    def nonblank(path, floor=10.0):
        # calibrated 2026-09-11: true blanks (treemap/candle bugs) score
        # 0-6.5, the darkest legitimate chart (radar) scores ~15
        a = __import__("numpy").asarray(
            Image.open(path).convert("RGB")).reshape(-1, 3)
        assert float(a.std()) > floor, f"{path} rendered blank"

    fig = viz.coef_intervals({"A": 0.1, "B": -0.2}, theme="ledger-dark")
    out = viz.save_figure(fig, tmp_path / "coef.png", width=1200, height=550)
    assert out.exists() and out.stat().st_size > 10_000
    fig2 = viz.seasonality_grid(
        pd.Series(rng.normal(0, 0.03, 24),
                  index=pd.date_range("2024-01-31", periods=24, freq="ME")),
        theme="ledger-light")
    out2 = viz.save_figure(fig2, tmp_path / "seas.png", width=1200, height=550)
    assert out2.exists() and out2.stat().st_size > 10_000
    # domain traces blanked by "x unified" hovermode before the _styled
    # fix — the pixel gate below pins the regression shut
    out3 = viz.save_figure(
        viz.treemap_weights({"A": 0.5, "B": 0.3, "C": 0.2},
                            groups={"A": "G", "B": "G"},
                            theme="ledger-dark"),
        tmp_path / "tree.png", width=1200, height=550)
    nonblank(out3)
    out4 = viz.save_figure(
        viz.weights_donut({"A": 0.5, "B": 0.3, "C": 0.2},
                          theme="ledger-dark"),
        tmp_path / "donut.png", width=1200, height=550)
    nonblank(out4)
    out5 = viz.save_figure(
        viz.radar_profile({"P": [0.5, 0.6, 0.7]},
                          categories=["a", "b", "c"], theme="ledger-dark"),
        tmp_path / "radar.png", width=1200, height=550)
    nonblank(out5)
    # traceability stamp: variety gate reads these chunks
    info5 = Image.open(out5).info
    assert info5.get("QuantFlow-Traces") == "scatterpolar", info5
    info3 = Image.open(out3).info
    assert info3.get("QuantFlow-Traces") == "treemap", info3
    assert info3.get("QuantFlow-Paper") == "#060a12", info3
    out6 = viz.save_figure(
        viz.coef_intervals({"A": 0.1}, {"A": 0.0}, {"A": 0.2},
                           theme="ledger-dark"),
        tmp_path / "coef_eb.png", width=1000, height=650)
    assert Image.open(out6).info.get("QuantFlow-Traces") == "coef"
    out7 = viz.save_figure(
        viz.mix_area(pd.DataFrame({"a": [0.5, 0.6], "b": [0.5, 0.4]}),
                     theme="ledger-dark"),
        tmp_path / "area.png", width=1000, height=650)
    assert Image.open(out7).info.get("QuantFlow-Traces") == "area"


def test_event_timeline_lane_gap_fits_labels():
    # Same-lane events closer than the label-width gap must split lanes —
    # the MSFT v2 pile-up (36-day gaps, 300px+ labels colliding).
    ev = [("2026-01-28", "M365 Copilot fifteen million seats call label"),
          ("2026-02-07", "OpenAI valuation mark second long label here"),
          ("2026-08-17", "Far later event closes the span")]
    fig = viz.event_timeline(ev, theme="ledger-light")
    ys = [a.y for a in fig.layout.annotations]
    assert ys[0] != ys[1], ys
    # Dollar signs sanitize to USD (pairs render as MathJax otherwise)
    fig2 = viz.event_timeline([("2026-01-01", "A $1B mark"),
                               ("2026-12-31", "B $2B mark")],
                              theme="ledger-light")
    assert "$" not in fig2.layout.annotations[0].text
