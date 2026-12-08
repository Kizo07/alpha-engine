"""Number formatting for tables, labels and captions (pure)."""
from __future__ import annotations

import numpy as np


def _flatten_metrics(metrics: dict) -> dict:
    flat: dict[str, object] = {}
    for k, v in metrics.items():
        if isinstance(v, dict):
            for k2, v2 in v.items():
                flat[f"{k}.{k2}"] = v2
        elif isinstance(v, (list, tuple)):
            continue  # arrays don't belong in a summary table
        else:
            flat[k] = v
    return flat


def _fmt(v) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "-"
    if isinstance(v, str):
        return v
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    if abs(f) >= 1000:
        return f"{f:,.0f}"
    return f"{f:.4g}"


def fmt_pct(x: float, digits: int = 1) -> str:
    """Format a fraction as percent (0.234 -> '23.4%'); NaN -> '-'."""
    if x is None or not np.isfinite(float(x)):
        return "-"
    return f"{float(x) * 100:.{digits}f}%"


def fmt_bps(x: float, digits: int = 0) -> str:
    """Format a fraction as basis points (0.0062 -> '62 bps')."""
    if x is None or not np.isfinite(float(x)):
        return "-"
    return f"{float(x) * 10000:.{digits}f} bps"


def fmt_mult(x: float, digits: int = 1) -> str:
    """Format a multiple (23.45 -> '23.5x'); NaN -> '-'."""
    if x is None or not np.isfinite(float(x)):
        return "-"
    return f"{float(x):.{digits}f}x"


def _slabel(v: float) -> str:
    """Signed compact number for bar/endpoint print labels."""
    f = float(v)
    return ("+" if f >= 0 else "") + _fmt(f)
