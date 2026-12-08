#!/usr/bin/env python
"""Ingest daily OHLCV history for all S&P500 tickers (or a subset)."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from alpha_engine.catalog import build_views
from alpha_engine.config import load_config, meta_dir
from alpha_engine.ingest import ingest_tickers
from alpha_engine.universe import fetch_sp500_constituents, load_universe, save_universe

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", nargs="*", default=None,
                    help="only ingest these tickers")
    ap.add_argument("--skip-stats", action="store_true")
    ap.add_argument("--rebuild-universe", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    if args.symbols:
        ticks = [s.upper() for s in args.symbols]
    else:
        if args.rebuild_universe or not (meta_dir(cfg) / "universe.parquet").exists():
            save_universe(fetch_sp500_constituents(cfg), cfg)
        ticks = load_universe(cfg)["ticker"].tolist()
    print(f"ingesting {len(ticks)} tickers ...")
    res = ingest_tickers(ticks, cfg, collect_stats=not args.skip_stats)
    build_views(cfg)
    print(f"ok={len(res['ok'])} failed={len(res['failed'])}")
    if res["failed"]:
        print("failed:", res["failed"])
    print("budget:", res["budget"])
