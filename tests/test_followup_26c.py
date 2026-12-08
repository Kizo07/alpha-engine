"""Follow-up fixes (26c): weekend-gate completion + stamp disclosure.

Offline/synthetic only. Covers the latent Yahoo/Stooq bypass and the
raw-read bypass closed in 26c, the MCP tail-key forwarding, spark
distinct-name counts + outside-window disclosure, caller-list basis
labels, and the intervals spec drift fix. Live-store behaviour is
probed separately in Audit/26c-fix-followup.md.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alpha_engine import ingest, spark_bridge  # noqa: E402
from alpha_engine.ingest import _normalize, download_stooq  # noqa: E402

# 2024-01-05 Fri, 01-06 Sat, 01-07 Sun, 01-08 Mon
_DATES = pd.to_datetime(
    ["2024-01-05", "2024-01-06", "2024-01-07", "2024-01-08"])


def _yahoo_raw():
    return pd.DataFrame({
        "Open": [10.0, 11.0, 12.0, 13.0],
        "High": [10.0, 11.0, 12.0, 13.0],
        "Low": [10.0, 11.0, 12.0, 13.0],
        "Close": [10.0, 11.0, 12.0, 13.0],
        "Adj Close": [10.0, 11.0, 12.0, 13.0],
        "Volume": [100.0, 100.0, 100.0, 100.0],
        "Dividends": [0.0, 0.0, 0.0, 0.0],
        "Stock Splits": [0.0, 0.0, 0.0, 0.0],
    }, index=pd.DatetimeIndex(_DATES, name="Date"))


def test_normalize_drops_weekend_bars():
    out = _normalize(_yahoo_raw())
    assert list(out.index) == [pd.Timestamp("2024-01-05"),
                               pd.Timestamp("2024-01-08")]
    assert (out.index.weekday < 5).all()
    assert out["close"].tolist() == pytest.approx([10.0, 13.0])


def test_stooq_drops_weekend_bars(monkeypatch, tmp_path):
    monkeypatch.setenv("ALPHA_ENGINE_DATA_DIR", str(tmp_path))  # landing
    csv = ("date,open,high,low,close,volume\n"
           "2024-01-05,10,10,10,10,100\n"
           "2024-01-06,11,11,11,11,100\n"
           "2024-01-07,12,12,12,12,100\n"
           "2024-01-08,13,13,13,13,100\n")

    import requests

    def _send(self, method, url, **kw):
        r = requests.Response()
        r.status_code, r._content = 200, csv.encode()
        return r

    monkeypatch.setattr(requests.Session, "request", _send)
    out = download_stooq("TST")
    assert list(out.index) == [pd.Timestamp("2024-01-05"),
                               pd.Timestamp("2024-01-08")]
    assert (pd.DatetimeIndex(out.index).weekday < 5).all()


def test_ingest_ticker_merge_heals_weekend_file(tmp_path, monkeypatch):
    cfg = {"data_dir": str(tmp_path / "data"),
           "ingest": {"incremental_lookback_days": 5, "retries": 1,
                      "workers": 1}}
    pdir = tmp_path / "data" / "prices"
    pdir.mkdir(parents=True)
    stale = pd.DataFrame({
        "ticker": ["TST"] * 4, "source": ["yahoo"] * 4,
        "open": [10.0, 11.0, 12.0, 13.0], "high": [10.0, 11.0, 12.0, 13.0],
        "low": [10.0, 11.0, 12.0, 13.0], "close": [10.0, 11.0, 12.0, 13.0],
        "adj_close": [10.0, 11.0, 12.0, 13.0],
        "volume": [100.0] * 4, "dividends": [0.0] * 4,
        "splits": [0.0] * 4,
    }, index=pd.DatetimeIndex(_DATES, name="date"))
    stale.to_parquet(pdir / "TST.parquet")

    class _Tick:
        def history(self, start=None, auto_adjust=False, actions=True):
            return _yahoo_raw().iloc[[0, 3]]  # Fri + Mon only

    monkeypatch.setattr("yfinance.Ticker", lambda t: _Tick())
    out = ingest.ingest_ticker("TST", cfg)
    assert (out.index.weekday < 5).all()
    on_disk = pd.read_parquet(pdir / "TST.parquet")
    assert (pd.to_datetime(on_disk.index).weekday < 5).all()
    assert 11.0 not in on_disk["close"].tolist()
    assert 12.0 not in on_disk["close"].tolist()


def test_catalog_matrix_never_returns_weekend(tmp_path, monkeypatch):
    import duckdb

    from alpha_engine.catalog import adj_close_matrix

    monkeypatch.setenv("ALPHA_ENGINE_PANEL_ENGINE", "pandas")
    pdir = tmp_path / "data" / "prices"
    pdir.mkdir(parents=True)
    for tick, base in (("AAA", 100.0), ("BBB", 50.0)):
        pd.DataFrame({
            "ticker": [tick] * 4,
            "date": _DATES,
            "adj_close": [base, base + 1, base + 2, base + 3],
        }).to_parquet(pdir / f"{tick}.parquet", index=False)
    con = duckdb.connect(str(tmp_path / "data" / "catalog.db"))
    glob = str(pdir / "*.parquet").replace("'", "''")
    con.execute(f"CREATE VIEW prices AS SELECT * FROM read_parquet('{glob}')")
    con.close()
    cfg = {"data_dir": str(tmp_path / "data")}
    wide = adj_close_matrix(["AAA", "BBB"], cfg=cfg)
    assert not wide.empty
    assert (wide.index.weekday < 5).all()
    assert list(wide.index) == [pd.Timestamp("2024-01-05"),
                                pd.Timestamp("2024-01-08")]


_INTERVALS = [
    ("AAA", "2014-01-01", "2016-12-31"),
    ("BBB", "2014-01-01", "2016-12-31"),
    ("GHOST", "2014-01-01", "2016-12-31"),
]


def _spark_cfg(tmp_path):
    meta = Path(tmp_path) / "data" / "meta"
    meta.mkdir(parents=True, exist_ok=True)
    ivl = pd.DataFrame(_INTERVALS, columns=["ticker", "start", "end"])
    ivl["start"] = pd.to_datetime(ivl["start"])
    ivl["end"] = pd.to_datetime(ivl["end"])
    ivl.to_parquet(meta / "sp500_membership_intervals.parquet", index=False)
    pd.DataFrame({"ticker": ["AAA", "BBB", "GHOST"],
                  "name": ["A", "B", "G"], "gics_sector": ["Tech"] * 3,
                  "universe": ["sp500"] * 3}).to_parquet(
        meta / "universe.parquet", index=False)
    return {"data_dir": str(Path(tmp_path) / "data")}


def _spark_prices(n=400):
    idx = pd.bdate_range("2014-06-02", periods=n)
    return pd.DataFrame({
        "AAA": 100 * np.exp(np.cumsum(np.full(n, 0.002))),
        "BBB": 100 * np.exp(np.cumsum(np.full(n, 0.0005))),
        "GHOST": 100 * np.exp(np.cumsum(np.full(n, 0.01))),
    }, index=idx)


def _spark_kwargs(cfg, universe_pit):
    return {
        "hypothesis_id": "hyp_26c", "signal_ref": "test",
        "params": {"type": "momentum", "lookback": 5, "holding": 1,
                   "turnover": 1.0},
        "universe_pit": universe_pit,
        "dates": {"is_start": "2015-01-05", "is_end": "2015-11-30",
                  "oos_start": "2015-07-01", "oos_end": "2015-11-30"},
        "costs": {"bps": 5.0, "slippage": 2.0, "borrow": 0.0},
        "splits": {"purge": 0, "embargo": 0}, "seed": 7, "cfg": cfg,
    }


@pytest.fixture
def spark26(tmp_path, monkeypatch):
    cfg = _spark_cfg(tmp_path)
    prices = _spark_prices()

    def _matrix(tickers, start=None, end=None, cfg=None):
        cols = [t for t in dict.fromkeys(tickers) if t in prices.columns]
        out = prices[cols]
        if start:
            out = out[out.index >= start]
        if end:
            out = out[out.index <= end]
        return out

    monkeypatch.setattr(spark_bridge, "adj_close_matrix", _matrix)
    return cfg


def test_spark_counts_use_distinct_names(spark26):
    out = spark_bridge.run_backtest(
        **_spark_kwargs(spark26, "AAA,AAA,BBB,GHOST@2015-01-05"))
    assert out["n_requested"] == 3
    assert out["n_validated"] == 3
    assert out["universe_as_of_outside_window"] is False


def test_spark_outside_window_disclosed(spark26):
    out = spark_bridge.run_backtest(
        **_spark_kwargs(spark26, "AAA,BBB,GHOST@2016-06-01"))
    assert out["universe_basis"] == "sp500-pit"
    assert out["universe_as_of_outside_window"] is True


def test_causal_and_risk_carry_caller_list_basis(spark26, monkeypatch):
    prices = _spark_prices()
    monkeypatch.setattr(
        spark_bridge, "adj_close_matrix",
        lambda ticks, start=None, end=None, cfg=None: prices[
            [t for t in dict.fromkeys(ticks) if t in prices.columns]])
    out = spark_bridge.causal_test(
        episode_id="ep26c", targets=["AAA", "BBB"], conditioning=None)
    assert out["universe_basis"] == "caller-list-unvalidated"

    monkeypatch.setattr(spark_bridge, "_resolve_factor_ids",
                        lambda fm, cfg=None: ["ff_mkt_rf"])
    idx = prices.index
    hist = pd.DataFrame({
        "date": list(idx) * 1, "factor_id": ["ff_mkt_rf"] * len(idx),
        "ret": np.full(len(idx), 0.001), "frequency": ["daily"] * len(idx),
    })
    monkeypatch.setattr(spark_bridge, "get_factor_history",
                        lambda fids, start=None, end=None, cfg=None: hist)
    book = spark_bridge.risk_decompose(
        holdings_uri="AAA:0.5,BBB:0.5", factor_model="ff5+momentum")
    assert book["universe_basis"] == "caller-list-unvalidated"


def test_intervals_spec_carries_tail_columns():
    from alpha_engine.datasets import load_dataset_specs

    spec = load_dataset_specs()["sp500_membership_intervals"]
    names = [c["name"] for c in spec["columns"]]
    assert names == ["ticker", "start", "end", "end_observed",
                     "end_is_censored"]
