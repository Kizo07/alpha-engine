#!/usr/bin/env python
"""End-to-end demo: S&P500 cross-sectional momentum (numba engine)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from alpha_engine.catalog import adj_close_matrix
from alpha_engine.backtest.engine import run_cross_sectional_momentum
from alpha_engine.optimize import optimize_equal_weight
from alpha_engine.universe import load_universe

if __name__ == "__main__":
    uni = load_universe()
    tickers = uni["ticker"].tolist()
    prices = adj_close_matrix(tickers, start="2010-01-01")
    print(f"price matrix: {prices.shape[0]} days x {prices.shape[1]} tickers")

    res = run_cross_sectional_momentum(
        prices, lookback_days=126, top_n=20, rebalance="ME", fees=0.0005)
    print("\n--- momentum strategy metrics ---")
    print(json.dumps(res["metrics"], indent=2))

    bench = optimize_equal_weight(prices)
    print("--- equal-weight benchmark ---")
    print(json.dumps(bench["metrics"], indent=2))

    print("\nequity tail:")
    print(res["equity"].tail(5).round(2).to_string())
