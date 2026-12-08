import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alpha_engine.backtest.metrics import (max_drawdown, performance_report,
                                           sharpe, sortino)
from alpha_engine.backtest.engine import run_weighted
from alpha_engine.catalog import adj_close_matrix, catalog_summary
from alpha_engine.config import check_storage_budget, data_dir, load_config
from alpha_engine.ingest import ingest_ticker, ingest_tickers, load_ticker
from alpha_engine.mcp_server import (engine_status, get_latest_quotes,
                                     get_price_history, list_instruments)
from alpha_engine.universe import (fetch_sp500_constituents, load_universe,
                                   save_universe)


def synthetic_prices(n_tickers=50, n_days=1500, seed=7):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-02", periods=n_days)
    rets = rng.normal(0.0004, 0.015, size=(n_days, n_tickers))
    rets[0] = 0
    prices = 100 * np.exp(np.cumsum(rets, axis=0))
    return pd.DataFrame(prices, index=dates,
                        columns=[f"T{i:03d}" for i in range(n_tickers)])


def test_config_and_budget():
    cfg = load_config()
    assert cfg["storage"]["budget_gb"] == 50
    assert data_dir(cfg).exists()
    assert check_storage_budget(cfg)["ok"]


@pytest.fixture
def scratch_data_root(tmp_path, monkeypatch):
    """Network tests write into a scratch data root, never the live
    ``data/`` (P2 incident: the Wikipedia scrape and the Yahoo ingests
    overwrote data/meta/universe.parquet and data/prices/{AAPL,MSFT})."""
    root = tmp_path / "data"
    monkeypatch.setenv("ALPHA_ENGINE_DATA_DIR", str(root))
    return root


@pytest.mark.network
def test_universe_scrape(scratch_data_root):
    uni = fetch_sp500_constituents()
    assert len(uni) > 400
    assert {"ticker", "name", "gics_sector"}.issubset(uni.columns)
    save_universe(uni)
    assert (data_dir() / "meta" / "universe.parquet").exists()


@pytest.mark.network
def test_ingest_single_ticker(scratch_data_root):
    for sym in ["AAPL", "MSFT"]:
        df = ingest_ticker(sym)
        assert not df.empty
        assert {"open", "high", "low", "close", "adj_close", "volume"}.issubset(df.columns)
        assert df.index.is_monotonic_increasing
        df2 = load_ticker(sym)
        assert len(df2) >= len(df) - 1


@pytest.mark.network
@pytest.mark.localdata
def test_ingest_incremental(scratch_data_root):
    import shutil
    live = ROOT / load_config()["data_dir"] / "prices" / "AAPL.parquet"
    (scratch_data_root / "prices").mkdir(parents=True)
    shutil.copy(live, scratch_data_root / "prices" / "AAPL.parquet")
    before = load_ticker("AAPL")
    after = ingest_ticker("AAPL")
    assert len(after) >= len(before)


@pytest.mark.localdata
def test_catalog_views_and_queries():
    # read-only: building here flipped the live store's `current` on
    # every run (snapshot builds are covered by test_snapshot_store)
    summary = catalog_summary()
    assert summary["tickers"] >= 1
    px = adj_close_matrix(["AAPL", "MSFT"])
    assert not px.empty and {"AAPL", "MSFT"}.issubset(px.columns)
    q = get_latest_quotes("AAPL, MSFT")
    assert "AAPL" in q


@pytest.mark.localdata
def test_price_history_tool():
    out = get_price_history("AAPL", limit=10)
    assert json.loads(out)[-1]["ticker"] == "AAPL"


def test_metrics_sanity():
    dates = pd.bdate_range("2020-01-01", periods=504)
    rng = np.random.default_rng(1)
    rets = pd.Series(rng.normal(0.0005, 0.01, size=504), index=dates)
    eq = 100 * (1 + rets).cumprod()
    rep = performance_report(eq)
    assert rep["total_return"] > 0
    assert sharpe(rets) > 0
    assert max_drawdown(eq) <= 0
    assert sortino(rets) > 0


def test_weighted_backtest():
    prices = synthetic_prices(n_tickers=10, n_days=500)
    w = pd.DataFrame(0.1, index=prices.index, columns=prices.columns)
    res = run_weighted(prices, w)
    assert res["metrics"]["total_return"] > -1


def test_mcp_status():
    out = engine_status()
    data = json.loads(out)
    assert "storage" in data and "catalog" in data


def test_mcp_list_instruments():
    out = list_instruments(limit=5)
    assert out.startswith("[") or "universe" in out.lower()
