"""Palettes, plotly templates and the shared figure styling (pure)."""
from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go

# ------------------------------------------------------------------ #
# theme
# ------------------------------------------------------------------ #
THEME = {
    "paper_bg": "#0e1117",
    "plot_bg": "#161b22",
    "font": "#c9d1d9",
    "grid": "#21262d",
    "border": "#30363d",
    "primary": "#58a6ff",
    "secondary": "#79c0ff",
    "positive": "#3fb950",
    "negative": "#f85149",
    "muted": "#8b949e",
    "quantile_seq": ["#1f3a5f", "#2d5a8e", "#58a6ff", "#79c0ff", "#a5d6ff"],
}

# ------------------------------------------------------------------ #
# QuantFlow identity — canonical palettes shared with report-forge's
# portfolio-dark (gold #c9a227 / teal #56cfc4 on #0a0d12) and
# portfolio-light (gold #8f621f / teal #14756c on #e5ddcc) themes.
# ------------------------------------------------------------------ #
QUANTFLOW_DARK = {
    "paper_bg": "#0a0d12",
    "plot_bg": "#10151d",
    "font": "#e7eaf0",
    "grid": "#1e2632",
    "border": "#1e2632",
    "primary": "#c9a227",
    "secondary": "#56cfc4",
    "positive": "#3fb950",
    "negative": "#f85149",
    "muted": "#9aa4b2",
    "quantile_seq": ["#5c5320", "#8a7a2a", "#c9a227", "#56cfc4", "#79c0ff"],
}

QUANTFLOW_LIGHT = {
    "paper_bg": "#e5ddcc",
    "plot_bg": "#ebe3d2",
    "font": "#362e21",
    "grid": "#d3c8b0",
    "border": "#d3c8b0",
    "primary": "#8f621f",
    "secondary": "#14756c",
    "positive": "#2e7d32",
    "negative": "#c62828",
    "muted": "#6d6250",
    "quantile_seq": ["#b09a5e", "#8f621f", "#6d4c17", "#14756c", "#0f4c44"],
}

# ------------------------------------------------------------------ #
# Cyan Ledger identity — mirrors report-forge's ledger-dark (#060a12
# midnight, gold #e3ac55, cyan #08bfff) and ledger-light (#eef3f6 ice,
# gold #8f621f, cyan #009ed9) report themes so engine-built exhibits
# sit on ledger pages with no restyling.
# ------------------------------------------------------------------ #
LEDGER_DARK = {
    "paper_bg": "#060a12",
    "plot_bg": "#0b1220",
    "font": "#e8eef4",
    "grid": "#16202e",
    "border": "#1d2b3f",
    "primary": "#e3ac55",
    "secondary": "#08bfff",
    "positive": "#34d399",
    "negative": "#f87171",
    "muted": "#93a3b8",
    "quantile_seq": ["#6b5a26", "#a3853a", "#e3ac55", "#08bfff", "#7fd8ff"],
}

LEDGER_LIGHT = {
    "paper_bg": "#eef3f6",
    "plot_bg": "#eef3f6",
    "font": "#22303c",
    "grid": "#d5dde4",
    "border": "#d5dde4",
    "primary": "#8f621f",
    "secondary": "#009ed9",
    "positive": "#1f8a4c",
    "negative": "#cf4444",
    "muted": "#63798a",
    "quantile_seq": ["#b09a5e", "#8f621f", "#6d4c17", "#009ed9", "#075e7d"],
}

# ------------------------------------------------------------------ #
# Studio white — the studio brand tokens (navy/steel on white) for
# charts on studio pages: white paper, mist plot panel, navy primary.
# Mirrors report-forge studio/brand.yml (report-forge's
# QUANTFLOW_PLOTLY_THEMES["studio-white"] must match; the warm-paper
# quantflow-light copy it replaced printed as beige cards on white).
# ------------------------------------------------------------------ #
STUDIO_WHITE = {
    "paper_bg": "#ffffff",
    "plot_bg": "#f2f5f8",
    "font": "#22303f",
    "grid": "#d8dfe7",
    "border": "#d8dfe7",
    "primary": "#1a2e4a",
    "secondary": "#3d6b9e",
    "positive": "#2e7d32",
    "negative": "#b3402a",
    "muted": "#5b6b7f",
    "quantile_seq": ["#5a6f8a", "#1a2e4a", "#101f36", "#3d6b9e", "#2a4d74"],
}

QUANTFLOW_THEMES = {"quantflow-dark": QUANTFLOW_DARK,
                    "quantflow-light": QUANTFLOW_LIGHT,
                    "ledger-dark": LEDGER_DARK,
                    "ledger-light": LEDGER_LIGHT,
                    "studio-white": STUDIO_WHITE}


def _rgba(hex_color: str, alpha: float) -> str:
    """hex '#rrggbb' -> 'rgba(r,g,b,alpha)' so fills derive from the palette."""
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


def _xval(v):
    """Scalar axis value safe for kaleido's JSON encoder.

    plotly accepts ISO date strings on date axes; raw pd.Timestamp
    scalars crash kaleido's JSON encoder, so builders must never leave
    scalar Timestamps in annotations, vlines, or axis ranges.
    (DatetimeIndex trace arrays are fine.)
    """
    if isinstance(v, (pd.Timestamp, datetime, np.datetime64)):
        try:
            return pd.Timestamp(v).isoformat()
        except Exception:
            return str(v)
    return v


def quantflow_template(dark: bool | str | dict = True) -> go.layout.Template:
    """A plotly Template carrying the QuantFlow identity (layout + colorway).

    Apply to any figure — engine-built or agent-built — so ad-hoc charts
    match flagship reports without per-run styling code.

    ``dark`` accepts the legacy bool (quantflow dark/light), a theme name
    (any QUANTFLOW_THEMES key, incl. ledger-dark/ledger-light), or a
    palette dict.
    """
    pal = _pal(dark) if isinstance(dark, (str, dict)) else (QUANTFLOW_DARK if dark else QUANTFLOW_LIGHT)
    ramp = pal["quantile_seq"]
    colorway = ([pal["primary"], pal["secondary"], pal["positive"],
                 pal["negative"]] + ramp + [pal["muted"]])
    return go.layout.Template(layout=dict(
        paper_bgcolor=pal["paper_bg"], plot_bgcolor=pal["plot_bg"],
        font=dict(family="Inter, system-ui", color=pal["font"], size=26),
        colorway=colorway,
        xaxis=dict(gridcolor=pal["grid"], zerolinecolor=pal["border"]),
        yaxis=dict(gridcolor=pal["grid"], zerolinecolor=pal["border"]),
        hovermode="x unified",
    ))


def apply_quantflow(fig: go.Figure, dark: bool = True,
                    title: str | None = None) -> go.Figure:
    """Restyle any figure in the QuantFlow identity (dark by default)."""
    pal = QUANTFLOW_DARK if dark else QUANTFLOW_LIGHT
    fig.update_layout(
        template=quantflow_template(dark),
        paper_bgcolor=pal["paper_bg"], plot_bgcolor=pal["plot_bg"],
        font=dict(family="Inter, system-ui", color=pal["font"], size=26),
        hovermode="x unified",
        margin=dict(l=95, r=24, t=88, b=70),
        legend=dict(orientation="h", yanchor="bottom", y=1.01),
    )
    if title is not None:
        fig.update_layout(title=dict(text=title, font=dict(size=32)))
    fig.update_xaxes(gridcolor=pal["grid"], zerolinecolor=pal["border"])
    fig.update_yaxes(gridcolor=pal["grid"], zerolinecolor=pal["border"])
    return fig


def stamp(fig: go.Figure, asof: str | None = None,
          source: str | None = None,
          params: dict | None = None) -> go.Figure:
    """Record exhibit provenance on the figure for auditability."""
    meta = dict(fig.layout.meta) if fig.layout.meta else {}
    if asof is not None:
        meta["asof"] = asof
    if source is not None:
        meta["source"] = source
    if params is not None:
        meta["params"] = params
    fig.update_layout(meta=meta)
    return fig


def caption(asof: str | None = None, source: str | None = None) -> str:
    """One-line exhibit caption footer ("As of … · Source: …")."""
    bits = []
    if asof:
        bits.append(f"As of {asof}")
    if source:
        bits.append(f"Source: {source}")
    return " · ".join(bits)


def _pal(theme: str | dict | None) -> dict:
    if theme is None:
        return THEME
    if isinstance(theme, dict):
        return theme
    try:
        return QUANTFLOW_THEMES[theme]
    except KeyError:
        raise ValueError(
            f"unknown theme {theme!r}; use None, a palette dict, or one of "
            f"{sorted(QUANTFLOW_THEMES)}")


def _template_for(theme: str | dict | None, pal: dict):
    """Resolve the plotly template by theme NAME (never object identity).

    A dict palette equal to a canonical one still matches, so copies and
    report-forge mirrors get the identity template instead of silently
    falling back to stock plotly_dark.
    """
    name = theme if isinstance(theme, str) else None
    if name is None:
        if pal == QUANTFLOW_DARK:
            name = "quantflow-dark"
        elif pal == QUANTFLOW_LIGHT:
            name = "quantflow-light"
        elif pal == LEDGER_DARK:
            name = "ledger-dark"
        elif pal == LEDGER_LIGHT:
            name = "ledger-light"
        elif pal == STUDIO_WHITE:
            name = "studio-white"
    if name in ("quantflow-dark", "ledger-dark"):
        return quantflow_template(name)
    if name in ("quantflow-light", "ledger-light", "studio-white"):
        return quantflow_template(name)
    return "plotly_dark"


# Traces that own no cartesian subplot (domain / polar): "x unified"
# hovermode blanks their static export on current plotly.js (treemap
# and donut rendered empty), so they fall back to "closest".
_DOMAIN_TRACES = frozenset(
    {"pie", "treemap", "sankey", "table", "funnelarea",
     "scatterpolar", "barpolar", "parcats", "parcoords"})


def _trace_kind(t) -> str:
    """Trace kind for the variety gate: lines stay 'scatter', stacked
    scatters read 'area', scatters with error bars read 'coef'."""
    ty = str(getattr(t, "type", "?"))
    if ty != "scatter":
        return ty
    if getattr(t, "stackgroup", None):
        return "area"
    for axis in ("error_x", "error_y"):
        err = getattr(t, axis, None)
        try:
            if err is not None and getattr(err, "array", None) is not None:
                return "coef"
        except Exception:
            pass
    return "scatter"


def _styled(fig: go.Figure, title: str,
            theme: str | dict | None = None) -> go.Figure:
    pal = _pal(theme)
    hover = ("closest" if any(getattr(t, "type", "") in _DOMAIN_TRACES
                              for t in fig.data)
             else "x unified")
    fig.update_layout(
        title=dict(text=title, font=dict(size=32)),
        template=_template_for(theme, pal),
        paper_bgcolor=pal["paper_bg"], plot_bgcolor=pal["plot_bg"],
        font=dict(family="Inter, system-ui", color=pal["font"], size=26),
        hovermode=hover,
        margin=dict(l=95, r=40, t=88, b=70),
        legend=dict(orientation="h", yanchor="bottom", y=1.01),
    )
    fig.update_xaxes(gridcolor=pal["grid"], zerolinecolor=pal["border"])
    fig.update_yaxes(gridcolor=pal["grid"], zerolinecolor=pal["border"])
    return fig




def _seq_colors(pal: dict, n: int) -> list[str]:
    """Sample n distinguishable colors from the palette ramp (no repeats)."""
    base = pal.get("quantile_seq", THEME["quantile_seq"])
    if n <= len(base):
        idx = [round(i * (len(base) - 1) / max(n - 1, 1)) for i in range(n)]
        return [base[i] for i in idx]
    try:
        from plotly.colors import sample_colorscale
        scale = [[0.0, pal.get("muted", "#888888")],
                 [0.5, pal.get("secondary", "#888888")],
                 [1.0, pal.get("primary", "#888888")]]
        return sample_colorscale(scale, [i / max(n - 1, 1) for i in range(n)])
    except ImportError:
        return [base[i % len(base)] for i in range(n)]
