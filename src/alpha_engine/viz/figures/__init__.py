"""Pure figure builders: data in, plotly Figure (or Markdown) out; no I/O."""
from __future__ import annotations

from .equity import (attribution_bars, comps_bars, event_timeline,
                     price_levels, price_technicals, returns_dist,
                     scenario_fan, waterfall_bridge)
from .exhibits import (coef_intervals, corr_heatmap, distribution_box,
                       mix_area, radar_profile, scatter_xy, seasonality_grid,
                       treemap_weights)
from .portfolio import (brinson_effects, dataframe_table, financials_trend,
                        risk_decomposition, rolling_risk, sector_allocation,
                        weights_donut)
from .tearsheet import (coverage, equity_drawdown, ic_decay, ic_series,
                        metrics_markdown, metrics_table, quantile_wealth)

__all__ = [
    "attribution_bars", "brinson_effects", "coef_intervals", "comps_bars",
    "corr_heatmap", "coverage", "dataframe_table", "distribution_box",
    "equity_drawdown", "event_timeline", "financials_trend", "ic_decay",
    "ic_series", "metrics_markdown", "metrics_table", "mix_area",
    "price_levels", "price_technicals", "quantile_wealth", "radar_profile",
    "returns_dist", "risk_decomposition", "rolling_risk", "scatter_xy",
    "scenario_fan", "seasonality_grid", "sector_allocation",
    "treemap_weights", "waterfall_bridge", "weights_donut",
]
