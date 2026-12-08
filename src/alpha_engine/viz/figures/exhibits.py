"""Relationship, distribution and composition builders (pure: data in,
figure out)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from ..theme import _pal, _rgba, _seq_colors, _styled

# ------------------------------------------------------------------ #
# relationship / distribution / composition builders
#
# Chart-diversity Phase 1: bars and lines stop being the answer to
# every question. Data-type -> builder map (mirrored in report-forge
# docs/flagship-rules.md):
#   comparison ......... comps_bars / attribution_bars
#   correlation ........ corr_heatmap
#   distribution ....... distribution_box (box or violin)
#   static mix ......... weights_donut (<=10 slices) / treemap_weights
#   mix over time ...... mix_area (stacked)
#   multi-factor ....... radar_profile (<=4 overlays)
#   regression ......... coef_intervals (dots + CI whiskers)
#   bivariate .......... scatter_xy (optional OLS trend, bubbles)
#   seasonal grid ...... seasonality_grid (year x month quilt)
# ------------------------------------------------------------------ #
def _heat_labels(fig: go.Figure, xs: list, ys: list,
                 z: np.ndarray, fmt: str, pal: dict,
                 thresh: float = 0.55, vmax: float = 1.0) -> go.Figure:
    """Per-cell value labels with contrast chosen by cell intensity.

    A single text color fails heatmaps (dark ink vanishes on saturated
    cells, light ink on the plot background). Cells hotter than thresh
    (relative to vmax) get paper-colored ink, the rest font ink.
    Beyond 200 cells labels are dropped (hover still carries values).
    """
    if z.size > 200:
        return fig
    for j, yv in enumerate(ys):
        for i, xv in enumerate(xs):
            v = float(z[j, i])
            if not np.isfinite(v):
                continue
            hot = abs(v) / vmax >= thresh
            fig.add_annotation(
                x=xv, y=yv, text=fmt.format(v), showarrow=False,
                font=dict(size=22,
                          color=pal["paper_bg"] if hot else pal["font"]))
    return fig


def scatter_xy(x, y, labels=None, size=None, trend=True,
               x_title: str = "x", y_title: str = "y",
               title: str = "Scatter",
               theme: str | dict | None = None) -> go.Figure:
    """Bivariate scatter with optional OLS trend and bubble sizing.

    x, y: array-likes (non-finite pairs dropped). labels: per-point
    names shown on hover (and as text for n <= 25). size: per-point
    bubble values (third dimension). trend: OLS line through the
    cleaned pairs (needs >= 2 points).
    """
    pal = _pal(theme)
    xa = np.asarray(pd.Series(np.asarray(x), dtype=float))
    ya = np.asarray(pd.Series(np.asarray(y), dtype=float))
    n = min(len(xa), len(ya))
    xa, ya = xa[:n], ya[:n]
    mask = np.isfinite(xa) & np.isfinite(ya)
    xa, ya = xa[mask], ya[mask]
    if len(xa) == 0:
        raise ValueError("scatter_xy: no finite (x, y) pairs")
    lab = [str(v) for v in (list(labels)[:n] if labels is not None
                            else [f"p{i}" for i in range(n)])]
    lab = [v for v, m in zip(lab, mask) if m]
    fig = go.Figure()
    marker = dict(color=pal["secondary"], size=9, opacity=0.75,
                  line=dict(color=pal["paper_bg"], width=0.8))
    if size is not None:
        sa = np.asarray(pd.Series(np.asarray(size), dtype=float))[:n][mask]
        sa = np.nan_to_num(sa, nan=0.0, posinf=0.0, neginf=0.0)
        span = float(sa.max() - sa.min())
        marker["size"] = (10 + 26 * (sa - sa.min()) / span) if span > 0 \
            else 12
        marker["color"] = pal["primary"]
    fig.add_trace(go.Scatter(
        x=xa, y=ya, mode="markers",
        marker=marker, name="obs",
        customdata=np.asarray(lab, dtype=object),
        text=np.asarray(lab, dtype=object) if len(xa) <= 25 else None,
        textposition="top center",
        textfont=dict(size=20, color=pal["font"]),
        hovertemplate="<b>%{customdata}</b><br>"
                      f"{x_title} %{{x:,.3f}}<br>{y_title} %{{y:,.3f}}"
                      "<extra></extra>"))
    if trend and len(xa) >= 2 and np.ptp(xa) > 0:
        slope, icept = np.polyfit(xa, ya, 1)
        xs = np.array([xa.min(), xa.max()])
        resid = ya - (slope * xa + icept)
        r2 = 1 - float(np.sum(resid ** 2) / np.sum((ya - ya.mean()) ** 2)) \
            if float(np.sum((ya - ya.mean()) ** 2)) > 0 else 0.0
        fig.add_trace(go.Scatter(
            x=xs, y=slope * xs + icept, mode="lines", name=f"OLS (R2 {r2:.2f})",
            line=dict(color=pal["primary"], width=2, dash="dash")))
    fig.update_xaxes(title_text=x_title)
    fig.update_yaxes(title_text=y_title)
    return _styled(fig, title, theme=theme)


def corr_heatmap(matrix: pd.DataFrame,
                 title: str = "Correlation",
                 theme: str | dict | None = None) -> go.Figure:
    """Correlation / covariance matrix as a diverging heatmap.

    matrix: square DataFrame (values clipped to [-1, 1] for color).
    Cells carry two-decimal labels; the scale is anchored at zero so
    sign reads instantly — the exhibit bars cannot produce.
    """
    pal = _pal(theme)
    m = pd.DataFrame(matrix, dtype=float)
    if m.empty or m.shape[0] != m.shape[1]:
        raise ValueError("corr_heatmap: need a non-empty square matrix")
    lab = [str(v) for v in m.columns]
    z = np.clip(m.values, -1.0, 1.0)
    scale = [[0.0, pal["negative"]], [0.5, pal["muted"]],
             [1.0, pal["primary"]]]
    fig = go.Figure(go.Heatmap(
        z=z, x=lab, y=lab, zmin=-1, zmax=1, colorscale=scale,
        hovertemplate="<b>%{y} x %{x}</b><br>%{z:.3f}<extra></extra>",
        colorbar=dict(title="corr", tickfont=dict(color=pal["font"]))))
    fig = _heat_labels(fig, lab, lab, z, "{:.2f}", pal, thresh=0.5, vmax=1.0)
    fig.update_xaxes(side="bottom")
    fig.update_yaxes(autorange="reversed", automargin=True)
    return _styled(fig, title, theme=theme)


def seasonality_grid(monthly: pd.Series | pd.DataFrame,
                     title: str = "Seasonality",
                     theme: str | dict | None = None,
                     vmax: float | None = None) -> go.Figure:
    """Year-by-month returns quilt.

    monthly: Series with DatetimeIndex (decimal monthly returns, pivoted
    internally) or a DataFrame indexed by year with month columns.
    Diverging scale centered at zero; cells labeled in percent.
    vmax: color-axis half-range (default: robust 95th percentile of |z|
    so one outlier month cannot wash out the whole quilt; outliers
    saturate but keep their labels).
    """
    pal = _pal(theme)
    if isinstance(monthly, pd.Series):
        s = pd.Series(monthly, dtype=float).dropna()
        if not isinstance(s.index, pd.DatetimeIndex):
            raise ValueError("seasonality_grid: Series needs DatetimeIndex")
        frame = pd.DataFrame({"y": s.index.year, "m": s.index.month,
                              "v": s.values})
        grid = frame.pivot_table(index="y", columns="m", values="v",
                                 aggfunc="last")
    else:
        grid = pd.DataFrame(monthly, dtype=float)
    if grid.empty:
        raise ValueError("seasonality_grid: no data")
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
              "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    cols = [c for c in range(1, 13) if c in grid.columns]
    z = grid[cols].values
    if vmax is None:
        mag = np.abs(z[np.isfinite(z)])
        vmax = float(np.nanpercentile(mag, 95)) if mag.size else 0.01
        vmax = max(vmax, 0.05)
    scale = [[0.0, pal["negative"]], [0.5, pal["muted"]],
             [1.0, pal["positive"]]]
    # Year rows MUST be integers, never numeric strings: plotly mistypes a
    # numeric-string category axis on static export — cells render unfilled
    # and _heat_labels annotations drop to the x-axis (MSFT v2 page-4
    # defect). Integers on a linear axis place both correctly; explicit
    # tickvals keep half-year ghost ticks (2022.5) off the axis.
    try:
        yvals = [int(v) for v in grid.index]
    except (TypeError, ValueError):
        yvals = [str(v) for v in grid.index]
    fig = go.Figure(go.Heatmap(
        z=z, x=[months[c - 1] for c in cols],
        y=yvals,
        zmin=-vmax, zmax=vmax, colorscale=scale,
        hovertemplate="<b>%{y} %{x}</b><br>%{z:.2%}<extra></extra>",
        colorbar=dict(title="return", tickformat=".0%",
                      tickfont=dict(color=pal["font"]))))
    fig = _heat_labels(fig, [months[c - 1] for c in cols],
                       yvals, z, "{:.1%}",
                       pal, thresh=0.55, vmax=vmax)
    # year strings auto-parse as numeric -> interpolated 2022.5 ticks;
    # pin the axis to categorical so one row reads per year
    fig.update_yaxes(title_text="year", autorange="reversed",
                     tickmode="array", tickvals=yvals, automargin=True)
    return _styled(fig, title, theme=theme)


def distribution_box(groups: dict,
                     mode: str = "box",
                     title: str = "Distributions",
                     theme: str | dict | None = None) -> go.Figure:
    """Per-group return distributions: box or violin.

    groups: {name: array-like}. Boxes show quartiles + outliers (no
    hiding skew behind a bar of means); violins add the density shape.
    A dashed zero line anchors sign.
    """
    pal = _pal(theme)
    if mode not in ("box", "violin"):
        raise ValueError("distribution_box: mode must be 'box' or 'violin'")
    items = [(str(k), np.asarray(pd.Series(np.asarray(v), dtype=float)
                                 .dropna()))
             for k, v in dict(groups).items()]
    items = [(k, a) for k, a in items if len(a) > 0]
    if not items:
        raise ValueError("distribution_box: no non-empty groups")
    colors = _seq_colors(pal, len(items))
    fig = go.Figure()
    for (name, vals), color in zip(items, colors):
        if mode == "box":
            fig.add_trace(go.Box(y=vals, name=name, marker_color=color,
                                 boxmean="sd", boxpoints="outliers",
                                 line=dict(width=1.6)))
        else:
            fig.add_trace(go.Violin(y=vals, name=name, box_visible=True,
                                    meanline_visible=True,
                                    fillcolor=color, opacity=0.65,
                                    line=dict(color=color, width=1.6)))
    fig.add_hline(y=0, line_dash="dot", line_color=pal["muted"])
    fig.update_yaxes(title_text="value")
    return _styled(fig, title, theme=theme)


def treemap_weights(weights: pd.Series | dict,
                    groups: dict | None = None,
                    title: str = "Composition",
                    theme: str | dict | None = None) -> go.Figure:
    """Hierarchical composition (index weights, revenue mix).

    weights: {leaf: weight}. groups: {leaf: parent} for one hierarchy
    level (unmapped leaves sit at root). Long tails stay readable where
    a 30-bar chart collapses — area encodes weight, color separates.

    Parent nodes are passed explicitly with branchvalues="total": mixing
    grouped leaves with root ("") leaves and implicit parents blanks the
    static export on current plotly.js (verified 2026-09-11).
    """
    pal = _pal(theme)
    s = pd.Series(dict(weights), dtype=float).dropna()
    s = s[s != 0].sort_values(ascending=False)
    if len(s) == 0:
        raise ValueError("treemap_weights: weights is empty")
    s = s / s.abs().sum()
    gmap = {str(k): str(v) for k, v in dict(groups or {}).items()}
    leaf_names = [str(i) for i in s.index]
    for _leaf, grp in gmap.items():
        if grp in leaf_names:
            raise ValueError(
                f"treemap_weights: group name {grp!r} collides with a leaf")
    parents = [gmap.get(nm, "") for nm in leaf_names]
    labels: list[str] = list(leaf_names)
    values: list[float] = [float(v) for v in s.values]
    # largest leaf first in s: reverse the ramp so the biggest weight
    # takes the primary accent, not the muted tail
    colors: list[str] = list(reversed(_seq_colors(pal, len(s))))
    order: list[str] = []
    for grp in parents:
        if grp and grp not in order:
            order.append(grp)
    for grp in order:
        gsum = float(s[[n for n, p in zip(leaf_names, parents)
                        if p == grp]].sum())
        labels.append(grp)
        parents.append("")
        values.append(gsum)
        colors.append(pal["muted"])
    fig = go.Figure(go.Treemap(
        labels=labels, parents=parents, values=values,
        branchvalues="total",
        marker=dict(colors=colors,
                    line=dict(color=pal["paper_bg"], width=2)),
        textinfo="label+percent entry",
        textfont=dict(size=22, color=pal["font"]),
        hovertemplate="<b>%{label}</b><br>%{percentParent} of parent"
                      " (%{value:.2%})<extra></extra>"))
    return _styled(fig, title, theme=theme)


def mix_area(mix: pd.DataFrame,
             title: str = "Mix over time",
             as_pct: bool = True,
             theme: str | dict | None = None) -> go.Figure:
    """Stacked-area mix evolution (weights, revenue shares).

    mix: DataFrame indexed by date, columns are components. as_pct
    normalizes each row to 100%% so share shifts read directly; else
    raw levels stack. The time dimension bars cannot show.
    """
    pal = _pal(theme)
    d = pd.DataFrame(mix, dtype=float)
    if d.empty or len(d.columns) == 0:
        raise ValueError("mix_area: need a non-empty DataFrame")
    vals = d.fillna(0.0)
    if as_pct:
        rowsum = vals.sum(axis=1).replace(0, np.nan)
        vals = vals.div(rowsum, axis=0).fillna(0.0)
    colors = _seq_colors(pal, len(vals.columns))
    fig = go.Figure()
    for col, color in zip(vals.columns, colors):
        fig.add_trace(go.Scatter(
            x=vals.index, y=vals[col].values, name=str(col),
            mode="lines", stackgroup="one",
            groupnorm="percent" if as_pct else "",
            line=dict(color=color, width=1.2),
            fillcolor=_rgba(color, 0.55),
            hovertemplate=f"<b>{col}</b><br>%{{y:.1f}}%<extra></extra>"
            if as_pct else None))
    fig.update_yaxes(title_text="share" if as_pct else "level")
    if as_pct:
        # groupnorm="percent" already scales y to 0-100: a "%" tickformat
        # would multiply again (10000%). Suffix only.
        fig.update_yaxes(ticksuffix="%")
    return _styled(fig, title, theme=theme)


def radar_profile(profiles: dict,
                  categories: list[str] | None = None,
                  title: str = "Factor profile",
                  max_profiles: int = 4,
                  theme: str | dict | None = None) -> go.Figure:
    """Multi-axis profile overlay (factor exposures, scorecards).

    profiles: {name: [v1..vk]} over shared categories. Overlays cap at
    max_profiles (default 4) — beyond that the spiderweb is ink, use
    comps_bars. Values should be pre-normalized (z-scores / 0-100).
    """
    pal = _pal(theme)
    items = [(str(k), [float(v) for v in vals])
             for k, vals in dict(profiles).items()]
    if not items:
        raise ValueError("radar_profile: no profiles")
    if len(items) > max_profiles:
        raise ValueError(
            f"radar_profile: {len(items)} overlays exceed max_profiles="
            f"{max_profiles} — use comps_bars instead")
    cats = [str(c) for c in (categories if categories is not None
                             else [f"C{i + 1}" for i in
                                   range(len(items[0][1]))])]
    if any(len(v) != len(cats) for _, v in items):
        raise ValueError("radar_profile: profile/category length mismatch")
    colors = [pal["primary"], pal["secondary"], pal["positive"],
              pal["muted"]] * ((len(items) + 3) // 4)
    fig = go.Figure()
    for (name, vals), color in zip(items, colors):
        fig.add_trace(go.Scatterpolar(
            r=vals + vals[:1], theta=cats + cats[:1], name=name,
            fill="toself", fillcolor=_rgba(color, 0.18),
            line=dict(color=color, width=2),
            hovertemplate="<b>%{theta}</b> %{r:.2f}<extra></extra>"))
    fig.update_layout(polar=dict(
        bgcolor=pal["plot_bg"],
        radialaxis=dict(gridcolor=pal["grid"], linecolor=pal["border"],
                        tickfont=dict(color=pal["font"], size=20)),
        angularaxis=dict(gridcolor=pal["grid"],
                         tickfont=dict(color=pal["font"], size=22))))
    return _styled(fig, title, theme=theme)


def coef_intervals(coefs: pd.Series | dict,
                   lower: pd.Series | dict | None = None,
                   upper: pd.Series | dict | None = None,
                   title: str = "Estimates",
                   theme: str | dict | None = None) -> go.Figure:
    """Coefficient dots with confidence whiskers (horizontal).

    coefs: {label: estimate}; lower/upper: interval bounds (default:
    no whiskers). A zero reference line separates signal from noise —
    the exhibit spanning regressions and event-study CARs need.
    """
    pal = _pal(theme)
    c = pd.Series(dict(coefs), dtype=float)
    if len(c) == 0:
        raise ValueError("coef_intervals: coefs is empty")
    lab = [str(i) for i in c.index]
    lo = pd.Series(dict(lower), dtype=float).reindex(c.index) \
        if lower is not None else None
    hi = pd.Series(dict(upper), dtype=float).reindex(c.index) \
        if upper is not None else None
    colors = [pal["positive"] if v >= 0 else pal["negative"]
              for v in c.values]
    err = None
    if lo is not None and hi is not None:
        err = dict(type="data", symmetric=False,
                   array=(hi - c).values,
                   arrayminus=(c - lo).values,
                   color=pal["muted"], thickness=1.6, width=5)
    fig = go.Figure()
    scat_kwargs: dict = dict(
        x=c.values, y=lab, mode="markers", marker=dict(color=colors,
                                                       size=10),
        name="estimate",
        hovertemplate="<b>%{y}</b><br>%{x:,.4f}<extra></extra>")
    if err is not None:
        scat_kwargs["error_x"] = err
    fig.add_trace(go.Scatter(**scat_kwargs))
    fig.add_vline(x=0, line_dash="dot", line_color=pal["muted"])
    fig.update_xaxes(title_text="estimate")
    # Long coefficient names (e.g. "MOM (momentum)") overflow the fixed
    # left margin and clip on export (MSFT v2: "mentum)"). Axis automargin
    # grows the margin to fit tick labels; it survives _styled (axis-level,
    # computed at export including kaleido).
    fig.update_yaxes(automargin=True)
    return _styled(fig, title, theme=theme)
