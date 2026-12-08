"""Quant tearsheet builders: equity/drawdown, IC, quantiles, coverage,
metrics tables (pure: data in, figure out)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from ..fmt import _flatten_metrics, _fmt
from ..theme import _pal, _rgba, _seq_colors, _styled

# ------------------------------------------------------------------ #
# chart builders (each returns a Figure)
# ------------------------------------------------------------------ #
def equity_drawdown(equity: pd.Series,
                    benchmark: pd.Series | None = None,
                    title: str = "Cumulative Performance",
                    log_scale: bool | None = None,
                    log_span: float = 500.0,
                    theme: str | dict | None = None) -> go.Figure:
    """Equity curve with benchmark overlay and a drawdown subpanel.

    log_scale=None auto-enables the log axis when the equity multiple
    exceeds log_span (default 500x) so long-run compounding stays readable.
    The benchmark is inner-joined on the common index (no stale flat-fill).
    """
    pal = _pal(theme)
    equity = pd.Series(equity, dtype=float).dropna()
    fig = go.Figure().set_subplots(
        rows=2, cols=1, shared_xaxes=True, row_heights=[0.72, 0.28],
        vertical_spacing=0.04)
    fig.add_trace(go.Scatter(x=equity.index, y=equity.values,
                             name="Strategy",
                             line=dict(color=pal["primary"], width=2)),
                  row=1, col=1)
    if benchmark is not None:
        bench = pd.Series(benchmark, dtype=float).dropna()
        common = equity.index.intersection(bench.index)
        if len(common):
            bench = bench.reindex(common)
            fig.add_trace(go.Scatter(
                x=bench.index, y=bench.values, name="Benchmark",
                line=dict(color=pal["muted"], width=1.4, dash="dot")),
                row=1, col=1)
    dd = equity / equity.cummax() - 1.0
    fig.add_trace(go.Scatter(
        x=dd.index, y=dd.values, name="Drawdown", fill="tozeroy",
        fillcolor=_rgba(pal["negative"], 0.25),
        line=dict(color=pal["negative"], width=1)),
        row=2, col=1)
    span = float(equity.iloc[-1] / equity.iloc[0])
    if log_scale or (log_scale is None and span > log_span):
        fig.update_yaxes(type="log", row=1)
    fig.update_yaxes(title_text="Equity", row=1)
    fig.update_yaxes(title_text="Drawdown", tickformat=".0%", row=2)
    return _styled(fig, title, theme=theme)


def ic_series(ic: pd.Series, rolling: int = 12,
              title: str | None = None,
              theme: str | dict | None = None) -> go.Figure:
    """Per-date information coefficient bars + rolling mean line."""
    pal = _pal(theme)
    ic = pd.Series(ic, dtype=float).dropna()
    roll_w = max(3, min(int(rolling), len(ic) // 3)) if len(ic) >= 6 else 0
    fig = go.Figure()
    colors = [pal["positive"] if v >= 0 else pal["negative"]
              for v in ic.values]
    fig.add_trace(go.Bar(x=ic.index, y=ic.values, name="IC",
                         marker_color=colors, opacity=0.65))
    if roll_w:
        fig.add_trace(go.Scatter(
            x=ic.index, y=ic.rolling(roll_w, min_periods=1).mean(),
            name=f"rolling {roll_w}",
            line=dict(color=pal["primary"], width=2)))
    fig.update_yaxes(title_text=title or "Information coefficient")
    return _styled(fig, title or "IC through time", theme=theme)


def ic_decay(decay_df: pd.DataFrame,
             title: str = "IC decay by horizon",
             theme: str | dict | None = None) -> go.Figure:
    """Mean IC per forward horizon; hover carries t-stat/ICIR/hit-rate.

    decay_df: rows = horizons, columns include ic_mean/tstat/icir/hit_rate.
    """
    pal = _pal(theme)
    d = decay_df.copy()
    hz = [str(h) for h in d.index]
    means = np.asarray(d["ic_mean"], dtype=float)
    colors = [pal["positive"] if m >= 0 else pal["negative"]
              for m in means]
    custom = np.asarray(d[["tstat", "icir", "hit_rate"]], dtype=float) \
        if {"tstat", "icir", "hit_rate"}.issubset(d.columns) else None
    hover = ("<b>%{x}</b><br>mean IC %{y:.4f}") + (
        "<br>t-stat %{customdata[0]:.2f}<br>ICIR %{customdata[1]:.2f}"
        "<br>hit rate %{customdata[2]:.1%}<extra></extra>" if custom is not None
        else "<extra></extra>")
    fig = go.Figure(go.Bar(x=hz, y=means, marker_color=colors,
                           customdata=custom, hovertemplate=hover,
                           text=[f"{m:+.4f}" for m in means],
                           textposition="outside",
                           textfont=dict(size=22, color=pal["font"])))
    fig.update_yaxes(title_text="mean IC")
    return _styled(fig, title, theme=theme)


def quantile_wealth(wealth: pd.DataFrame,
                    title: str = "Quantile baskets — cumulative growth",
                    theme: str | dict | None = None) -> go.Figure:
    """Cumulative growth per quantile bin plus the long-short spread.

    wealth: columns '1'..'q' (+ optional 'LS'), index dates.
    """
    pal = _pal(theme)
    w = pd.DataFrame(wealth)
    q_cols = sorted([c for c in w.columns if c != "LS"],
                    key=lambda c: int(c))
    colors = _seq_colors(pal, len(q_cols))
    fig = go.Figure()
    for col, color in zip(q_cols, colors):
        fig.add_trace(go.Scatter(x=w.index, y=w[col].values, name=f"Q{col}",
                                 line=dict(color=color, width=1.4)))
    if "LS" in w.columns:
        fig.add_trace(go.Scatter(x=w.index, y=w["LS"].values, name="L-S",
                                 line=dict(color=pal["primary"], width=2.6)))
    fig.update_yaxes(title_text="growth of 1")
    return _styled(fig, title, theme=theme)


def coverage(coverage_series: pd.Series,
             title: str = "Cross-sectional coverage at rebalance",
             theme: str | dict | None = None) -> go.Figure:
    """Names with valid signal at each rebalance date."""
    pal = _pal(theme)
    cov = pd.Series(coverage_series, dtype=float).dropna()
    fig = go.Figure(go.Scatter(
        x=cov.index, y=cov.values, fill="tozeroy",
        fillcolor=_rgba(pal["primary"], 0.18), name="coverage",
        line=dict(color=pal["primary"], width=2)))
    med = float(cov.median()) if len(cov) and cov.notna().any() else None
    if med is not None:
        fig.add_hline(y=med, line_dash="dot",
                      line_color=pal["muted"],
                      annotation_text=f"median {med:.0f}",
                      annotation_position="top left")
    fig.update_yaxes(title_text="names")
    return _styled(fig, title, theme=theme)


def metrics_table(metrics: dict,
                  title: str = "Performance metrics",
                  theme: str | dict | None = None) -> go.Figure:
    """Metrics as a styled two-column plotly table (metric | value).

    Nested dicts are flattened with dotted keys
    (e.g. equal_weight_benchmark.sharpe). Header carries the palette
    primary tint; body rows are zebra-striped to match showtable styling.
    """
    pal = _pal(theme)
    flat = _flatten_metrics(metrics)
    rows = sorted(flat)
    zebra = [pal["plot_bg"] if i % 2 == 0 else pal.get("paper_bg",
             pal["plot_bg"]) for i in range(len(rows))]
    fig = go.Figure(go.Table(
        header=dict(values=["metric", "value"],
                    fill_color=pal["primary"],
                    font=dict(color=pal["plot_bg"], size=18),
                    align="left"),
        cells=dict(values=[rows, [_fmt(flat[r]) for r in rows]],
                   fill_color=[zebra],
                   font=dict(color=pal["font"], size=16), align="left"),
    ))
    fig.update_layout(height=min(110 + 22 * len(rows), 560))
    return _styled(fig, title, theme=theme)


def metrics_markdown(metrics: dict, caption_text: str = "") -> str:
    """Flatten a metrics dict to showtable-ready Markdown (metric | value).

    Publish path: wrap the returned block in ::: {.rf-showtable} so the
    table renders with the spreadsheet treatment in HTML and PDF.
    """
    flat = _flatten_metrics(metrics)
    lines = ["| Metric | Value |", "|:-------|--------:|"]
    for k in sorted(flat):
        lines.append(f"| {k} | {_fmt(flat[k])} |")
    if caption_text:
        lines.append("")
        lines.append(f": {caption_text}")
    return "\n".join(lines) + "\n"
