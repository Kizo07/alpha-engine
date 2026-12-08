#!/usr/bin/env python
"""Build the S&P500 universe file.

- snapshot: current constituents from Wikipedia -> data/meta/universe.parquet
- history (point-in-time, survivorship-bias-free): hanshof membership
  snapshots (1996->present) -> data/meta/sp500_membership_pit.parquet (monthly
  snapshots) + data/meta/sp500_membership_intervals.parquet (ticker/start/end)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from alpha_engine.config import load_config
from alpha_engine.universe import fetch_sp500_constituents, save_universe

if __name__ == "__main__":
    cfg = load_config()
    uni = fetch_sp500_constituents(cfg)
    path = save_universe(uni, cfg)
    print(f"universe: {len(uni)} tickers -> {path}")

    from alpha_engine.extdata.universe_pit import fetch_universe_pit
    long_p, ivl_p = fetch_universe_pit(cfg)
    import pandas as pd
    n_ivl = len(pd.read_parquet(ivl_p))
    n_long = len(pd.read_parquet(long_p))
    n_cov = pd.read_parquet(long_p)["snapshot_date"].nunique()
    print(f"pit: {n_long} monthly rows over {n_cov} months -> {long_p}")
    print(f"pit: {n_ivl} membership intervals -> {ivl_p}")
