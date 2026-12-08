"""Compatibility alias: ``run_sma_cross`` lives in
``alpha_engine.backtest.engine`` (numba engine; backtesting.py is no longer
a dependency)."""
from .engine import run_sma_cross

__all__ = ["run_sma_cross"]
