"""Cross-sectional factor research toolkit.

Panels are wide DataFrames (dates x tickers). Typical workflow:
    from alpha_engine.factors import forward_returns, zscore_norm, factor_report
    sig = zscore_norm(custom_signal)
    report = factor_report(sig, prices, q=5, horizons=[21])
"""
from .prep import (beta_vs_universe, forward_returns, group_neutralize,
                   idio_vol, rank_norm, regress_neutralize, rebalance_schedule,
                   universe_mask, window_to_days, winsorize, zscore_norm)
from .ic import (ic_decay, ic_seasonality, ic_summary, information_coefficient)
from .quantiles import assign_quantiles, factor_report, quantile_backtest
from ..backtest.metrics import performance_report  # noqa: F401 (re-export)

__all__ = [
    "forward_returns", "winsorize", "rank_norm", "zscore_norm",
    "group_neutralize", "regress_neutralize", "beta_vs_universe", "idio_vol",
    "universe_mask", "window_to_days", "rebalance_schedule",
    "information_coefficient", "ic_summary", "ic_decay", "ic_seasonality",
    "assign_quantiles", "quantile_backtest", "factor_report",
]
