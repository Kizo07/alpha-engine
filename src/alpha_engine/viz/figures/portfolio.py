"""Portfolio, risk, attribution and fundamentals builders (pure: data
in, figure out)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from ..fmt import _fmt, _slabel, fmt_pct
from ..theme import _pal, _rgba, _seq_colors, _styled

# ------------------------------------------------------------------ #
# portfolio / risk / attribution / fundamentals builders
#
# These close the gaps between quant tearsheets and a complete
# financial report: composition (donut, sectors), multi-period
# attribution, risk decomposition, rolling risk, fundamentals trends,
# and generic tables (holdings, contributors, trades).
# ------------------------------------------------------------------ #
def _per_label(d) -> str:
    """Short period label for attribution axes (dates -> YYYY-MM-DD)."""
    try:
        return pd.Timestamp(d).strftime("%Y-%m-%d")
    except (TypeError, ValueError):
        return str(d)


def brinson_effects(periods: pd.DataFrame,
                    cumulative: pd.Series | None = None,
                    title: str = "Brinson attribution by period",
                    theme: str | dict | None = None) -> go.Figure:
    """Grouped allocation/selection/interaction bars per period.

    periods: DataFrame indexed by date with allocation/selection/
    interaction columns (the 'periods' frame from
    attribution.brinson_attribution, or a JSON round-trip of it with a
    'date' column). cumulative: optional cumulative active-return
    series rendered as a second panel.
    """
    pal = _pal(theme)
    p = pd.DataFrame(periods)
    if "date" in p.columns:
        p = p.set_index("date")
    for col in ("allocation", "selection", "interaction"):
        if col not in p.columns:
            raise ValueError(
                f"periods needs an {col!r} column "
                "(use attribution.brinson_attribution)")
    labels = [_per_label(d) for d in p.index]
    rows = 2 if cumulative is not None else 1
    fig = go.Figure().set_subplots(
        rows=rows, cols=1, shared_xaxes=True,
        row_heights=[0.62, 0.38] if rows == 2 else [1.0],
        vertical_spacing=0.08)
    for col, color in (("allocation", pal["primary"]),
                       ("selection", pal["secondary"]),
                       ("interaction", pal["muted"])):
        vals = np.asarray(p[col], dtype=float)
        fig.add_trace(go.Bar(
            x=labels, y=vals, name=col.capitalize(),
            marker_color=color, opacity=0.85,
            text=[_slabel(v) for v in vals], textposition="auto",
            textfont=dict(size=22, color=pal["font"])), row=1, col=1)
    fig.update_yaxes(title_text="effect", tickformat=".1%", row=1)
    if cumulative is not None:
        cum = pd.Series(cumulative, dtype=float).dropna()
        fig.add_trace(go.Scatter(
            x=[_per_label(d) for d in cum.index], y=cum.values,
            name="Cumulative active", fill="tozeroy",
            fillcolor=_rgba(pal["primary"], 0.18),
            line=dict(color=pal["primary"], width=2)), row=2, col=1)
        fig.update_yaxes(title_text="active", tickformat=".1%", row=2)
    fig.update_layout(barmode="group")
    return _styled(fig, title, theme=theme)


def risk_decomposition(decomp: dict,
                       title: str = "Risk decomposition",
                       theme: str | dict | None = None) -> go.Figure:
    """Vol bars plus factor exposures from a portfolio_risk-style dict.

    Vols do not stack, so total/common/specific render as grouped bars
    (never a stacked bar that misstates the math); factor_exposures
    render as sorted horizontal bars beneath.
    """
    pal = _pal(theme)
    vols = [float(decomp.get(k, float("nan")))
            for k in ("total_vol", "common_vol", "specific_vol")]
    expo = dict(decomp.get("factor_exposures") or {})
    fig = go.Figure().set_subplots(
        rows=2, cols=1, shared_xaxes=False,
        row_heights=[0.34, 0.66], vertical_spacing=0.22)
    fig.add_trace(go.Bar(
        x=["Total", "Common", "Specific"], y=vols, name="vol",
        marker_color=[pal["primary"], pal["secondary"], pal["muted"]],
        opacity=0.85,
        text=[_fmt(v) for v in vols], textposition="outside",
        textfont=dict(size=22, color=pal["font"])), row=1, col=1)
    fig.update_yaxes(title_text="ann. vol", row=1)
    if expo:
        s = pd.Series(expo, dtype=float).dropna().sort_values()
        colors = [pal["positive"] if v >= 0 else pal["negative"]
                  for v in s.values]
        fig.add_trace(go.Bar(
            x=s.values, y=[str(i) for i in s.index], orientation="h",
            name="exposure", marker_color=colors, opacity=0.85,
            text=[_slabel(v) for v in s.values], textposition="outside",
            textfont=dict(size=22, color=pal["font"])), row=2, col=1)
    fig.update_yaxes(title_text="", row=2)
    fig.update_layout(height=560, showlegend=False)
    return _styled(fig, title, theme=theme)


def weights_donut(weights: pd.Series | dict,
                  top_n: int = 10,
                  title: str = "Portfolio weights",
                  theme: str | dict | None = None) -> go.Figure:
    """Donut of holdings; the tail beyond top_n folds into 'Other'."""
    pal = _pal(theme)
    s = pd.Series(dict(weights), dtype=float).dropna()
    s = s[s != 0].sort_values(ascending=False)
    if len(s) == 0:
        raise ValueError("weights is empty")
    s = s / s.sum()
    if len(s) > top_n:
        head = s.iloc[:top_n]
        s = pd.concat([head, pd.Series({"Other": float(s.iloc[top_n:].sum())})])
    fig = go.Figure(go.Pie(
        labels=[str(i) for i in s.index], values=s.values, hole=0.45,
        marker_colors=_seq_colors(pal, len(s)),
        textinfo="label+percent", textposition="outside",
        textfont=dict(size=22, color=pal["font"]),
        hovertemplate="<b>%{label}</b><br>%{percent} (%{value:.2%})"
                      "<extra></extra>"))
    return _styled(fig, title, theme=theme)


def sector_allocation(portfolio: pd.Series | dict,
                      benchmark: pd.Series | dict | None = None,
                      title: str = "Sector allocation vs benchmark",
                      theme: str | dict | None = None) -> go.Figure:
    """Sector-weight bars, portfolio alone or grouped with a benchmark."""
    pal = _pal(theme)
    port = pd.Series(dict(portfolio), dtype=float).dropna()
    port = port[port != 0].sort_values(ascending=False)
    if len(port) == 0:
        raise ValueError("portfolio sector weights are empty")
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=[str(i) for i in port.index], y=port.values, name="Portfolio",
        marker_color=pal["primary"], opacity=0.9,
        text=[fmt_pct(v) for v in port.values], textposition="outside",
        textfont=dict(size=22, color=pal["font"])))
    if benchmark is not None:
        bench = pd.Series(dict(benchmark), dtype=float) \
            .reindex(port.index).fillna(0.0)
        fig.add_trace(go.Bar(
            x=[str(i) for i in port.index], y=bench.values,
            name="Benchmark", marker_color=pal["muted"], opacity=0.7,
            text=[fmt_pct(v) for v in bench.values],
            textposition="outside",
            textfont=dict(size=22, color=pal["font"])))
        fig.update_layout(barmode="group")
    fig.update_yaxes(title_text="weight", tickformat=".0%")
    return _styled(fig, title, theme=theme)


def rolling_risk(returns: pd.Series, window: int = 63,
                 ann: int = 252,
                 title: str = "Rolling risk",
                 theme: str | dict | None = None) -> go.Figure:
    """Rolling annualized volatility and Sharpe (two panels)."""
    pal = _pal(theme)
    r = pd.Series(returns, dtype=float).dropna()
    if len(r) < window:
        raise ValueError(f"need at least {window} observations")
    rs = r.rolling(window).std()
    rv = rs * np.sqrt(ann)
    sharpe = r.rolling(window).mean() / rs.replace(0, np.nan) * np.sqrt(ann)
    fig = go.Figure().set_subplots(
        rows=2, cols=1, shared_xaxes=True,
        row_heights=[0.5, 0.5], vertical_spacing=0.08)
    fig.add_trace(go.Scatter(
        x=rv.index, y=rv.values, name="Vol", fill="tozeroy",
        fillcolor=_rgba(pal["secondary"], 0.18),
        line=dict(color=pal["secondary"], width=1.6)), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=sharpe.index, y=sharpe.values, name="Sharpe",
        line=dict(color=pal["primary"], width=1.6)), row=2, col=1)
    fig.add_hline(y=0, line_dash="dot", line_color=pal["muted"],
                  row=2, col=1)
    fig.update_yaxes(title_text="ann. vol", row=1)
    fig.update_yaxes(title_text="sharpe", row=2)
    return _styled(fig, title, theme=theme)


def financials_trend(df: pd.DataFrame,
                     bar_cols: list[str] | None = None,
                     title: str = "Financials trend",
                     theme: str | dict | None = None) -> go.Figure:
    """Fundamentals over time: bars + lines on twin axes.

    df: DataFrame indexed by period (e.g. revenue and EPS columns).
    bar_cols: columns rendered as bars on the primary axis (e.g.
    revenue); the rest render as lines on the secondary axis (e.g.
    EPS, margin) so mixed scales stay honest.
    """
    from plotly.subplots import make_subplots
    pal = _pal(theme)
    d = pd.DataFrame(df)
    if d.empty:
        raise ValueError("df is empty")
    bars = [c for c in (bar_cols or []) if c in d.columns]
    lines = [c for c in d.columns if c not in bars]
    x = [str(v) for v in d.index]
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    for col, color in zip(bars, _seq_colors(pal, max(len(bars), 1))):
        fig.add_trace(go.Bar(
            x=x, y=np.asarray(d[col], dtype=float), name=str(col),
            marker_color=color, opacity=0.8,
            text=[_fmt(v) for v in d[col].values],
            textposition="outside",
            textfont=dict(size=22, color=pal["font"])),
            secondary_y=False)
    line_colors = ([pal["secondary"], pal["primary"], pal["positive"],
                    pal["negative"], pal["muted"]] *
                   max((len(lines) + 4) // 5, 1))[:len(lines)]
    for col, color in zip(lines, line_colors):
        fig.add_trace(go.Scatter(
            x=x, y=np.asarray(d[col], dtype=float), name=str(col),
            mode="lines+markers",
            line=dict(color=color, width=2)), secondary_y=bool(bars))
    return _styled(fig, title, theme=theme)


def dataframe_table(df: pd.DataFrame,
                    title: str = "Holdings",
                    max_rows: int = 50,
                    theme: str | dict | None = None) -> go.Figure:
    """Any DataFrame as a styled table (holdings, contributors, trades).

    Numerics format compactly via _fmt; rows beyond max_rows are
    dropped (narrow the frame first for print exhibits).
    """
    pal = _pal(theme)
    d = pd.DataFrame(df)
    if d.empty:
        raise ValueError("df is empty")
    d = d.head(max_rows)
    cols = [""] + [str(c) for c in d.columns]
    cells = [[str(v) for v in d.index]] + \
        [[_fmt(v) for v in d[c].values] for c in d.columns]
    zebra = [pal["plot_bg"] if i % 2 == 0 else pal.get("paper_bg",
             pal["plot_bg"]) for i in range(len(d))]
    fig = go.Figure(go.Table(
        header=dict(values=cols, fill_color=pal["primary"],
                    font=dict(color=pal["plot_bg"], size=18),
                    align="left"),
        cells=dict(values=cells, fill_color=[zebra],
                   font=dict(color=pal["font"], size=16), align="left")))
    fig.update_layout(height=min(110 + 22 * len(d), 560))
    return _styled(fig, title, theme=theme)
