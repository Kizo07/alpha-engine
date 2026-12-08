"""Round-2 charting improvements: print labels, derived fills, name-based
themes, caption burn-in, heights, fan endpoints, timeline lanes, waterfall
subtotals, LS color, returns_dist/price_levels, in-repo palette gate."""
import copy

import pytest

from alpha_engine import viz
from alpha_engine.viz import (
    LEDGER_DARK,
    LEDGER_LIGHT,
    QUANTFLOW_DARK,
    QUANTFLOW_LIGHT,
    _rgba,
    _seq_colors,
    attribution_bars,
    comps_bars,
    coverage,
    equity_drawdown,
    event_timeline,
    ic_decay,
    ic_series,
    metrics_table,
    price_levels,
    price_technicals,
    quantile_wealth,
    returns_dist,
    save_figure,
    scenario_fan,
    waterfall_bridge,
)

DARK = "quantflow-dark"
LIGHT = "quantflow-light"


def _series(n=120, seed=0):
    import numpy as np
    import pandas as pd

    idx = pd.date_range("2025-01-01", periods=n, freq="B")
    return pd.Series(
        100 * np.cumprod(1 + np.random.default_rng(seed).normal(0.001, 0.02, n)),
        index=idx, name="PX")


def test_rgba_helper():
    assert _rgba("#c9a227", 0.25) == "rgba(201,162,39,0.25)"


def test_bar_labels_present_for_print():
    import pandas as pd

    assert attribution_bars({"a": 1.5, "b": -0.5}, theme=DARK).data[0].text
    assert comps_bars({"A": 20.0, "B": 25.0}, theme=DARK).data[0].text
    df = pd.DataFrame({"ic_mean": [0.02, -0.01], "tstat": [2.0, -1.0],
                       "icir": [0.5, -0.3], "hit_rate": [0.55, 0.45]},
                      index=[5, 21])
    assert ic_decay(df, theme=DARK).data[0].text


def test_attribution_bars_signed_only_for_deltas():
    """signed=False leaves unsigned quantities unprefixed (2026-09:
    '+9' weights, '+26.2' counts in shipped exhibits); the signed
    default keeps explicit +/- for true deltas."""
    unsigned = attribution_bars({"AAPL": 9.0, "MSFT": 26.2}, theme=DARK,
                                signed=False)
    assert list(unsigned.data[0].text) == ["9", "26.2"]
    signed = attribution_bars({"a": 0.03, "b": -0.01}, theme=DARK)
    assert list(signed.data[0].text) == ["-0.01", "+0.03"]


def test_fills_derive_from_palette():
    import pandas as pd

    cov = coverage(pd.Series([400.0, 410.0],
                             index=pd.date_range("2025-01-01", periods=2)),
                   theme=LIGHT)
    assert cov.data[0].fillcolor == _rgba(QUANTFLOW_LIGHT["primary"], 0.18)
    dd = equity_drawdown(_series(), theme=LIGHT)
    assert dd.data[-1].fillcolor == _rgba(QUANTFLOW_LIGHT["negative"], 0.25)


def test_template_matches_palette_copies_not_just_identity():
    import plotly.graph_objects as go

    fig = attribution_bars({"a": 1.0}, theme=copy.deepcopy(QUANTFLOW_DARK))
    assert not isinstance(fig.layout.template, str)
    assert QUANTFLOW_DARK["primary"] in list(fig.layout.template.layout.colorway)
    fig = attribution_bars({"a": 1.0}, theme=None)
    # legacy path keeps the stock template (plotly resolves the string to
    # a Template object) with the legacy background, not the identity
    assert isinstance(fig.layout.template, go.layout.Template)
    assert fig.layout.paper_bgcolor == viz.THEME["paper_bg"]


def test_light_colorway_has_no_dark_blues():
    cw = list(viz.quantflow_template(False).layout.colorway)
    assert "#58a6ff" not in cw and "#79c0ff" not in cw
    assert QUANTFLOW_LIGHT["primary"] in cw


def test_ledger_themes_resolve_with_ledger_accents():
    for name, pal, paper in (
        ("ledger-dark", LEDGER_DARK, "#060a12"),
        ("ledger-light", LEDGER_LIGHT, "#eef3f6"),
    ):
        assert viz._pal(name) == pal
        fig = attribution_bars({"a": 1.0}, theme=name)
        assert not isinstance(fig.layout.template, str)
        cw = list(fig.layout.template.layout.colorway)
        assert pal["primary"] in cw and pal["secondary"] in cw
        assert fig.layout.paper_bgcolor == paper
    # palette copies match by value, not identity
    fig = attribution_bars({"a": 1.0}, theme=copy.deepcopy(LEDGER_DARK))
    assert not isinstance(fig.layout.template, str)
    assert LEDGER_DARK["primary"] in list(fig.layout.template.layout.colorway)
    # light ledger melts into the page: plot == paper (no white box)
    assert LEDGER_LIGHT["plot_bg"] == LEDGER_LIGHT["paper_bg"] == "#eef3f6"
    light_fig = attribution_bars({"a": 1.0}, theme="ledger-light")
    assert light_fig.layout.plot_bgcolor == "#eef3f6"


def test_studio_white_theme_resolves_with_studio_paper():
    """studio-white: the studio brand tokens (navy/steel on white) for
    charts on white studio pages — white paper, mist plot panel."""
    from alpha_engine.viz import QUANTFLOW_THEMES, STUDIO_WHITE

    assert viz._pal("studio-white") == STUDIO_WHITE
    assert "studio-white" in QUANTFLOW_THEMES
    fig = attribution_bars({"a": 1.0}, theme="studio-white")
    assert not isinstance(fig.layout.template, str)
    cw = list(fig.layout.template.layout.colorway)
    assert STUDIO_WHITE["primary"] in cw and STUDIO_WHITE["secondary"] in cw
    assert fig.layout.paper_bgcolor == "#ffffff"
    # mist plot panel on the white page (anchored on the brand navy/steel)
    assert STUDIO_WHITE["plot_bg"] == "#f2f5f8"
    assert STUDIO_WHITE["paper_bg"] == "#ffffff"
    assert fig.layout.plot_bgcolor == "#f2f5f8"
    # studio brand identity (mirrors report-forge studio/brand.yml)
    for key, value in (("primary", "#1a2e4a"), ("secondary", "#3d6b9e"),
                       ("positive", "#2e7d32"), ("negative", "#b3402a"),
                       ("muted", "#5b6b7f"), ("font", "#22303f"),
                       ("grid", "#d8dfe7"), ("border", "#d8dfe7")):
        assert STUDIO_WHITE[key] == value, key
    assert STUDIO_WHITE["quantile_seq"][1] == STUDIO_WHITE["primary"]
    assert STUDIO_WHITE["quantile_seq"][3] == STUDIO_WHITE["secondary"]
    # legacy bool path unchanged
    assert viz._pal("quantflow-dark") == QUANTFLOW_DARK


def test_seq_colors_stay_in_identity_past_five_bins():
    cols = _seq_colors(QUANTFLOW_DARK, 8)
    assert len(cols) == 8 and len(set(cols)) == 8


def test_save_figure_caption_burned_in(tmp_path):
    out = save_figure(attribution_bars({"a": 1.0}, theme=DARK),
                      tmp_path / "cap.png",
                      caption_text="As of 2026-09-02 · Source: store")
    assert out.is_file()
    fig = attribution_bars({"a": 1.0}, theme=DARK)
    save_figure(fig, tmp_path / "cap2.png", caption_text="As of X")
    assert any(a.text == "As of X" for a in fig.layout.annotations)


def test_bar_heights_scale_with_count():
    short = attribution_bars({"a": 1.0, "b": 2.0}, theme=DARK)
    tall = attribution_bars({f"k{i}": float(i) for i in range(10)},
                            theme=DARK)
    assert tall.layout.height > short.layout.height


def test_scenario_fan_endpoints_and_bands():
    import pandas as pd

    proj = pd.DataFrame({"bear": [100.0, 95.0], "base": [100.0, 110.0],
                         "bull": [100.0, 125.0]})
    fig = scenario_fan(proj, theme=DARK)
    texts = [a.text for a in fig.layout.annotations]
    assert any(t.startswith("Bear") for t in texts)
    assert any(t.startswith("Base") for t in texts)
    assert any(t.startswith("Bull") for t in texts)
    fills = [t.fillcolor for t in fig.data if t.fill]
    assert len(fills) == 2 and len(set(fills)) == 2


def test_timeline_lanes_and_empty():
    import pandas as pd

    base = pd.Timestamp("2026-01-01")
    events = [(base + pd.Timedelta(days=i * 3), f"E{i}") for i in range(8)]
    fig = event_timeline(events, theme=DARK)
    ys = {round(a.y, 3) for a in fig.layout.annotations}
    assert len(ys) > 1
    assert event_timeline([], theme=DARK).data is not None


def test_waterfall_subtotals():
    fig = waterfall_bridge(["S", "a", "Sub", "b", "T"], [100, 10, 110, 5, 115],
                           totals=[2, 4], theme=DARK)
    assert list(fig.data[0].measure) == ["absolute", "relative", "total",
                                         "relative", "total"]
    with pytest.raises(ValueError):
        waterfall_bridge(["S", "T"], [100, 115], totals=[0], theme=DARK)


def test_ls_line_uses_primary():
    import pandas as pd

    w = pd.DataFrame({"1": [1.0, 1.1], "2": [1.0, 0.9], "LS": [1.0, 1.2]},
                     index=pd.date_range("2025-01-01", periods=2))
    fig = quantile_wealth(w, theme=DARK)
    assert fig.data[-1].line.color == QUANTFLOW_DARK["primary"]


def test_new_builders_smoke():
    px = _series()
    assert returns_dist(px.pct_change().dropna(), theme=DARK).data
    assert price_levels(px, {"support": 90.0, "resist": 130.0},
                        theme=DARK).data


def _find_timestamps(o):
    import pandas as pd

    if isinstance(o, pd.Timestamp):
        return True
    if isinstance(o, dict):
        return any(_find_timestamps(v) for v in o.values())
    if isinstance(o, (list, tuple)):
        return any(_find_timestamps(v) for v in o)
    return False


def test_no_scalar_timestamps_for_kaleido():
    """Scalar pd.Timestamps crash kaleido v1 (orjson) under the
    report-forge interpreter — builders must leave none in fig dicts."""
    import numpy as np
    import pandas as pd

    px = _series()
    idx = pd.date_range("2025-01-01", periods=12, freq="ME")
    proj = pd.DataFrame({"bear": np.linspace(100, 95, 12),
                         "base": np.linspace(100, 110, 12),
                         "bull": np.linspace(100, 125, 12)}, index=idx)
    figs = [price_technicals(px, theme=LIGHT),
            scenario_fan(proj, theme=LIGHT),
            price_levels(px, {"s": 90.0}, theme=LIGHT),
            event_timeline([(idx[2], "a"), (idx[9], "b")], price=px,
                           theme=LIGHT),
            event_timeline([(idx[2], "a"), (idx[9], "b")], theme=LIGHT)]
    for fig in figs:
        assert not _find_timestamps(fig.to_dict())


def test_light_png_palette_gate_all_builders(tmp_path):
    """In-repo version of the flagship palette gate: every builder's light
    PNG is bright; all but pure pos/neg charts carry gold/teal accents."""
    import numpy as np
    import pandas as pd
    from PIL import Image

    px = _series()
    idx = pd.date_range("2025-01-01", periods=60, freq="B")
    idx24 = pd.date_range("2025-01-01", periods=24, freq="ME")
    proj = pd.DataFrame({"bear": np.linspace(100, 95, 12),
                         "base": np.linspace(100, 110, 12),
                         "bull": np.linspace(100, 125, 12)})
    figs = {
        "technicals": price_technicals(px, theme=LIGHT),
        "waterfall": waterfall_bridge(["S", "a", "T"], [100, 10, 110],
                                      theme=LIGHT),
        "fan": scenario_fan(proj, theme=LIGHT),
        "attribution": attribution_bars({"a": 1.5, "b": -0.5}, theme=LIGHT),
        "comps": comps_bars({"A": 20.0, "B": 25.0}, highlight=["A"],
                            theme=LIGHT),
        "timeline": event_timeline([(idx[10], "earn"), (idx[40], "launch")],
                                   price=px, theme=LIGHT),
        "equity": equity_drawdown((1 + px.pct_change().fillna(0)).cumprod(),
                                  theme=LIGHT),
        "ic": ic_series(pd.Series(np.linspace(-0.03, 0.03, 24), index=idx24),
                        theme=LIGHT),
        "quantiles": quantile_wealth(pd.DataFrame(
            {"1": np.linspace(1, 1.2, 24), "2": np.linspace(1, 0.9, 24)},
            index=idx24), theme=LIGHT),
        "coverage": coverage(pd.Series(400 + np.arange(24), index=idx24),
                             theme=LIGHT),
        "metrics": metrics_table({"sharpe": 1.42}, theme=LIGHT),
        "dist": returns_dist(px.pct_change().dropna(), theme=LIGHT),
        "levels": price_levels(px, {"s": 90.0, "r": 130.0}, theme=LIGHT),
    }
    gold = np.array([143, 98, 31])
    teal = np.array([20, 118, 108])

    exempt_accents = {"attribution", "levels"}  # pure pos/neg semantics
    for name, fig in figs.items():
        p = save_figure(fig, tmp_path / f"{name}.png")
        arr = np.asarray(Image.open(p).convert("RGB")).reshape(-1, 3).astype(int)
        bright = arr.mean()
        assert bright > 150, (name, bright)
        if name not in exempt_accents:
            near_gold = (np.abs(arr - gold).max(axis=1) < 45)
            near_teal = (np.abs(arr - teal).max(axis=1) < 45)
            assert near_gold.any() or near_teal.any(), name
