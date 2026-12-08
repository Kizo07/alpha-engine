"""Single-name / CIO exhibit builders (pure: data in, figure out)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from ..fmt import _fmt, _slabel
from ..theme import _pal, _rgba, _styled, _xval

# ------------------------------------------------------------------ #
# flagship exhibit builders (single-name / CIO reports)
# ------------------------------------------------------------------ #
def price_technicals(price: pd.Series, volume: pd.Series | None = None,
                     ma_windows: tuple[int, int] = (20, 50), bb_n: int = 20,
                     rsi_n: int = 14,
                     ohlc: pd.DataFrame | None = None,
                     title: str = "Price, volume & momentum",
                     theme: str | dict | None = None) -> go.Figure:
    """Price with moving averages + Bollinger bands, volume, and RSI.

    ohlc: optional DataFrame with open/high/low/close columns — renders
    a candlestick panel (increasing=positive, decreasing=negative)
    instead of the close line; MAs/BB still derive from closes. Candle
    mode is single-panel only (no volume/RSI subpanels): finance traces
    currently render duplicated onto every subplot of the figure on
    plotly>=6.9 static + browser export (verified against the official
    candlestick+volume example, 2026-09-11), so subplots are unusable
    with candles until upstream fixes it.
    """
    pal = _pal(theme)
    px = pd.Series(price, dtype=float).dropna()
    if ohlc is not None:
        o = pd.DataFrame(ohlc)
        for col in ("open", "high", "low", "close"):
            if col not in o.columns:
                raise ValueError(
                    f"price_technicals: ohlc needs {col} column")
        o = o.dropna(subset=["open", "high", "low", "close"])
        px = pd.Series(o["close"], dtype=float)
        fig = go.Figure()
        fig.add_trace(go.Candlestick(
            x=o.index, open=o["open"], high=o["high"], low=o["low"],
            close=o["close"], name="OHLC",
            increasing_line_color=pal["positive"],
            decreasing_line_color=pal["negative"]))
        for w, color in zip(ma_windows, (pal["primary"], pal["secondary"])):
            ma = px.rolling(w, min_periods=1).mean()
            fig.add_trace(go.Scatter(x=ma.index, y=ma.values, name=f"MA{w}",
                                     line=dict(color=color, width=1.2)))
        mid = px.rolling(bb_n, min_periods=1).mean()
        sd = px.rolling(bb_n, min_periods=1).std()
        fig.add_trace(go.Scatter(x=mid.index, y=(mid + 2 * sd).values,
                                 name="BB+",
                                 line=dict(color=pal["muted"], width=1,
                                           dash="dot")))
        fig.add_trace(go.Scatter(x=mid.index, y=(mid - 2 * sd).values,
                                 name="BB-",
                                 line=dict(color=pal["muted"], width=1,
                                           dash="dot"),
                                 fill="tonexty",
                                 fillcolor=_rgba(pal["muted"], 0.12)))
        fig.update_yaxes(title_text="Price")
        # candlesticks ship with a rangeslider strip that eats half the
        # export and duplicates the panel — always off for print exhibits
        fig.update_xaxes(rangeslider_visible=False)
        return _styled(fig, title, theme=theme)
    fig = go.Figure().set_subplots(
        rows=3 if volume is not None else 2, cols=1, shared_xaxes=True,
        row_heights=[0.6, 0.18, 0.22] if volume is not None else [0.7, 0.3],
        vertical_spacing=0.05)
    fig.add_trace(go.Scatter(x=px.index, y=px.values, name="Price",
                             line=dict(color=pal["font"], width=1.8)),
                  row=1, col=1)
    for w, color in zip(ma_windows, (pal["primary"], pal["secondary"])):
        ma = px.rolling(w, min_periods=1).mean()
        fig.add_trace(go.Scatter(x=ma.index, y=ma.values, name=f"MA{w}",
                                 line=dict(color=color, width=1.2)), row=1,
                      col=1)
    mid = px.rolling(bb_n, min_periods=1).mean()
    sd = px.rolling(bb_n, min_periods=1).std()
    fig.add_trace(go.Scatter(x=mid.index, y=(mid + 2 * sd).values,
                             name="BB+", line=dict(color=pal["muted"],
                                                   width=1, dash="dot")),
                  row=1, col=1)
    fig.add_trace(go.Scatter(x=mid.index, y=(mid - 2 * sd).values,
                             name="BB-", line=dict(color=pal["muted"],
                                                   width=1, dash="dot"),
                             fill="tonexty",
                             fillcolor=_rgba(pal["muted"], 0.12)), row=1, col=1)
    r = 2
    if volume is not None:
        vol = pd.Series(volume, dtype=float).reindex(px.index)
        up = vol[px.diff() >= 0]
        fig.add_trace(go.Bar(x=up.index, y=up.values, name="Vol+",
                             marker_color=pal["positive"], opacity=0.5),
                      row=2, col=1)
        dn = vol[px.diff() < 0]
        fig.add_trace(go.Bar(x=dn.index, y=dn.values, name="Vol-",
                             marker_color=pal["negative"], opacity=0.5),
                      row=2, col=1)
        r = 3
    delta = px.diff()
    gain = delta.clip(lower=0).rolling(rsi_n, min_periods=1).mean()
    loss = (-delta.clip(upper=0)).rolling(rsi_n, min_periods=1).mean()
    rsi = 100 - 100 / (1 + gain / loss.replace(0, np.nan))
    rsi = rsi.fillna(100.0)
    fig.add_trace(go.Scatter(x=rsi.index, y=rsi.values, name="RSI",
                             line=dict(color=pal["secondary"], width=1.4)),
                  row=r, col=1)
    for level in (70, 30):
        fig.add_hline(y=level, line_dash="dot", line_color=pal["muted"],
                      row=r, col=1)
    fig.update_yaxes(title_text="Price", row=1)
    if volume is not None:
        fig.update_yaxes(title_text="Volume", row=2)
    fig.update_yaxes(title_text="RSI", range=[0, 100], row=r)
    return _styled(fig, title, theme=theme)


def waterfall_bridge(labels: list[str], values: list[float],
                     title: str = "Bridge",
                     totals: list[int] | None = None,
                     theme: str | dict | None = None) -> go.Figure:
    """Waterfall bridge (FCF walk, valuation build, margin walk).

    First bar is the starting absolute; `totals` lists extra bar indexes
    rendered as subtotals (default: just the last bar).
    """
    pal = _pal(theme)
    if len(labels) != len(values):
        raise ValueError("labels and values must have equal length")
    if len(values) < 2:
        raise ValueError("need at least a start and a total bar")
    total_idx = set(totals) if totals else {len(values) - 1}
    if any(t <= 0 or t >= len(values) for t in total_idx):
        raise ValueError("totals must index interior-or-last bars")
    measure = ["absolute"] + [
        "total" if i in total_idx else "relative"
        for i in range(1, len(values))]
    fig = go.Figure(go.Waterfall(
        x=labels, y=list(values), measure=measure,
        increasing=dict(marker=dict(color=pal["positive"])),
        decreasing=dict(marker=dict(color=pal["negative"])),
        totals=dict(marker=dict(color=pal["primary"])),
        connector=dict(line=dict(color=pal["muted"], width=1)),
        texttemplate="%{y:,.2s}", textposition="outside"))
    return _styled(fig, title, theme=theme)


def scenario_fan(projections: pd.DataFrame,
                 title: str = "Scenario fan",
                 theme: str | dict | None = None) -> go.Figure:
    """Bear/base/bull projection fan over time (columns bear/base/bull).

    The bear→base and base→bull bands get separate washes and each path
    is labeled with its terminal value, so the fan reads in print.
    """
    pal = _pal(theme)
    p = pd.DataFrame(projections)
    for col in ("bear", "base", "bull"):
        if col not in p.columns:
            raise ValueError(f"projections needs a {col!r} column")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=p.index, y=p["bear"].values, name="Bear",
                             line=dict(color=pal["negative"], width=1.4)))
    fig.add_trace(go.Scatter(x=p.index, y=p["base"].values, name="Base",
                             line=dict(color=pal["primary"], width=2.4),
                             fill="tonexty",
                             fillcolor=_rgba(pal["primary"], 0.12)))
    fig.add_trace(go.Scatter(x=p.index, y=p["bull"].values, name="Bull",
                             line=dict(color=pal["positive"], width=1.4),
                             fill="tonexty",
                             fillcolor=_rgba(pal["secondary"], 0.12)))
    x0, x1 = p.index[0], p.index[-1]
    try:
        x1e = x1 + (x1 - x0) * 0.14
    except TypeError:
        x1e = x1
    fig.update_xaxes(range=[_xval(x0), _xval(x1e)])
    for col, color in (("bear", pal["negative"]), ("base", pal["primary"]),
                       ("bull", pal["positive"])):
        fig.add_annotation(x=_xval(x1), y=float(p[col].iloc[-1]),
                           text=f"{col.capitalize()} {_fmt(p[col].iloc[-1])}",
                           showarrow=False, xanchor="left",
                           font=dict(size=22, color=color))
    return _styled(fig, title, theme=theme)


def attribution_bars(contrib: pd.Series | dict,
                     title: str = "Attribution",
                     theme: str | dict | None = None,
                     signed: bool = True) -> go.Figure:
    """Horizontal sorted contribution bars (factors, segments, names).

    Values are labeled outside each bar so the exhibit reads in print
    (no hover in PDF); height scales with the bar count. signed=True
    shows explicit +/- signs (for true deltas — attribution effects,
    spreads); signed=False labels plain unsigned quantities (levels,
    weights, counts) with no spurious '+' prefix.
    """
    pal = _pal(theme)
    s = pd.Series(contrib, dtype=float).dropna().sort_values()
    colors = [pal["positive"] if v >= 0 else pal["negative"] for v in s.values]
    labels = [_slabel(v) if signed else _fmt(v) for v in s.values]
    fig = go.Figure(go.Bar(x=s.values, y=[str(i) for i in s.index],
                           orientation="h", marker_color=colors, opacity=0.85,
                           text=labels,
                           textposition="outside",
                           textfont=dict(size=22, color=pal["font"])))
    fig.update_yaxes(title_text="")
    fig.update_layout(height=min(280 + 40 * len(s), 640))
    return _styled(fig, title, theme=theme)


def comps_bars(values: pd.Series | dict, metric_name: str = "",
               highlight: list[str] | None = None,
               title: str | None = None,
               theme: str | dict | None = None) -> go.Figure:
    """Peer-comparison bars sorted ascending; `highlight` names get primary.

    Values are labeled above each bar so the exhibit reads in print;
    height scales mildly with the peer count.
    """
    pal = _pal(theme)
    s = pd.Series(values, dtype=float).dropna().sort_values()
    hi = set(highlight or [])
    colors = [pal["primary"] if str(i) in hi else pal["secondary"]
              for i in s.index]
    fig = go.Figure(go.Bar(x=[str(i) for i in s.index], y=s.values,
                           marker_color=colors, opacity=0.85,
                           text=[_fmt(v) for v in s.values],
                           textposition="outside",
                           textfont=dict(size=22, color=pal["font"]),
                           hovertemplate="<b>%{x}</b><br>%{y:,.3s}"
                                         "<extra></extra>"))
    fig.update_yaxes(title_text=metric_name)
    fig.update_layout(height=min(400 + 10 * len(s), 600))
    return _styled(fig, title or f"Peer comps — {metric_name}", theme=theme)


def event_timeline(events: pd.DataFrame | list,
                   price: pd.Series | None = None,
                   title: str = "Catalyst timeline",
                   theme: str | dict | None = None) -> go.Figure:
    """Vertical event markers with labels, optionally over a price line.

    events: DataFrame with 'date' and 'label' columns (or list of
    (date, label) tuples); price: optional price series for context.
    Labels sit on staggered lanes (same-lane events are spaced apart) so
    dense catalyst calendars stay readable in print.
    """
    pal = _pal(theme)
    if not isinstance(events, pd.DataFrame):
        ev = [(pd.Timestamp(d), str(label)) for d, label in events]
    else:
        ev = [(pd.Timestamp(r["date"]), str(r["label"]))
              for _, r in events.iterrows()]
    ev = sorted(ev, key=lambda t: t[0])
    fig = go.Figure()
    if not ev:
        return _styled(fig, title, theme=theme)
    if price is not None:
        px = pd.Series(price, dtype=float).dropna()
        fig.add_trace(go.Scatter(x=px.index, y=px.values, name="Price",
                                 line=dict(color=pal["muted"], width=1.4)))
        axis_days = max((px.index[-1] - px.index[0]).days, 1)
    else:
        # invisible trace so the date axis spans the events
        fig.add_trace(go.Scatter(x=[_xval(d) for d, _ in ev],
                                 y=[0.0] * len(ev), opacity=0,
                                 showlegend=False, hoverinfo="skip"))
        axis_days = max((ev[-1][0] - ev[0][0]).days if len(ev) > 1 else 1, 1)
    # Lane gap must fit the LABELS on the AXIS (not the event span: a 12M
    # price axis compresses event-days to ~3.7px/day at hero width). Same-
    # lane events need axis_days * label_px / plot_px days between them
    # (MSFT v2: 65-day gaps still overlapped). Reference plot width 1300px
    # is conservative for standard-tier exports too.
    # Dollar signs are sanitized to USD: "$x ... $y" pairs render as
    # MathJax in annotations (MSFT v2: September node came out italic
    # serif), and lone dollars violate the desk voice rules anyway.
    ev = [(d, label.replace("$", "USD ")) for d, label in ev]
    maxlen = max(len(label) for _, label in ev)
    min_gap = pd.Timedelta(days=max(axis_days / 6,
                                    axis_days * maxlen * 16 / 1300))
    lanes_last: list = []
    t0, t1 = ev[0][0], ev[-1][0]
    for d, label in ev:
        lane = next((k for k, last in enumerate(lanes_last)
                     if d - last >= min_gap), len(lanes_last))
        lane = min(lane, 3)
        if lane < len(lanes_last):
            lanes_last[lane] = d
        else:
            lanes_last.append(d)
        # Center-anchored labels near the plot edges overflow the canvas
        # (MSFT v2: September node clipped at right). Clamp the anchor by
        # span position so edge labels grow inward.
        frac = ((d - t0).total_seconds() / max((t1 - t0).total_seconds(), 1)
                if len(ev) > 1 else 0.5)
        anchor = "left" if frac < 0.12 else ("right" if frac > 0.88
                                             else "center")
        fig.add_vline(x=_xval(d), line_dash="dot", line_color=pal["primary"],
                      line_width=1.2)
        fig.add_annotation(x=_xval(d), y=0.96 - 0.13 * lane, xref="x",
                           yref="paper", text=label, showarrow=False,
                           xanchor=anchor,
                           font=dict(size=22, color=pal["font"]))
    fig.update_yaxes(title_text="Price" if price is not None else "")
    return _styled(fig, title, theme=theme)


def returns_dist(returns: pd.Series, bins: int = 50,
                 title: str = "Return distribution",
                 theme: str | dict | None = None) -> go.Figure:
    """Histogram of per-period returns with p5/median/p95 markers.

    Bars left of zero read negative, right of zero positive; percentile
    lines are annotated with values so the shape reads in print.
    """
    pal = _pal(theme)
    r = pd.Series(returns, dtype=float).dropna()
    counts, edges = np.histogram(r.values, bins=max(10, int(bins)))
    centers = (edges[:-1] + edges[1:]) / 2
    colors = [pal["negative"] if c < 0 else pal["secondary"] for c in centers]
    fig = go.Figure(go.Bar(x=centers, y=counts, marker_color=colors,
                           opacity=0.85, name="frequency",
                           hovertemplate="%{x:.2%} · %{y}<extra></extra>"))
    for q, name, color in ((5, "p5", pal["negative"]),
                           (50, "median", pal["primary"]),
                           (95, "p95", pal["positive"])):
        v = float(r.quantile(q / 100))
        fig.add_vline(x=v, line_dash="dot", line_color=color, line_width=1.4)
        fig.add_annotation(x=v, y=1.0, yref="paper", text=f"{name} {v:.2%}",
                           showarrow=False, xanchor="center", yanchor="bottom",
                           font=dict(size=22, color=color))
    fig.update_xaxes(title_text="return", tickformat=".0%")
    fig.update_yaxes(title_text="frequency")
    return _styled(fig, title, theme=theme)


def price_levels(price: pd.Series, levels: dict[str, float] | list[float],
                 title: str = "Price with key levels",
                 theme: str | dict | None = None) -> go.Figure:
    """Price line with named support/resistance levels.

    levels: {name: price} (or bare price list, auto-named L1..Ln). Levels
    below the last close read support (positive) and above read
    resistance (negative); each carries a name+value annotation.
    """
    pal = _pal(theme)
    px = pd.Series(price, dtype=float).dropna()
    last = float(px.iloc[-1])
    lv = {f"L{i + 1}": float(v) for i, v in enumerate(levels)} \
        if isinstance(levels, list) else {str(k): float(v)
                                          for k, v in levels.items()}
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=px.index, y=px.values, name="Price",
                             line=dict(color=pal["font"], width=1.8)))
    for name, lvl in sorted(lv.items(), key=lambda t: t[1]):
        color = pal["positive"] if lvl <= last else pal["negative"]
        fig.add_hline(y=lvl, line_dash="dash", line_color=color,
                      line_width=1.2)
        fig.add_annotation(x=_xval(px.index[-1]), y=lvl,
                           text=f"{name} {lvl:,.2f}", showarrow=False,
                           xanchor="left",
                           font=dict(size=22, color=color))
    try:
        x0 = px.index[0]
        x1e = px.index[-1] + (px.index[-1] - px.index[0]) * 0.12
    except TypeError:
        pass
    else:
        fig.update_xaxes(range=[_xval(x0), _xval(x1e)])
    fig.update_yaxes(title_text="Price")
    return _styled(fig, title, theme=theme)
