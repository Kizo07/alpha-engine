"""Spark run_backtest PIT stamps (B.5.4, offline synthetic).

The caller list in `universe_pit` ("SYM,…@YYYY-MM-DD") is validated
against point-in-time membership on that single date, strict and
fail-loud: a non-member or an uncovered date raises ValueError before
any price is read and no numbers are returned. A validated run stamps
universe_basis/pit_coverage/member_counts plus the requested/validated
counts; without `@date` the basis is honestly labelled unvalidated.
Stamps never shrink a valid list — validated and unvalidated runs on
the same names give identical numbers.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alpha_engine import spark_bridge
from alpha_engine.extdata.universe_pit import extend_open_intervals

INTERVALS_2015 = [
    ("AAA", "2014-01-01", "2016-12-31"),
    ("BBB", "2014-01-01", "2016-12-31"),
    # GHOST leaves mid-2015: member in H1, non-member in H2
    ("GHOST", "2014-01-01", "2015-06-30"),
]


def _write_intervals(tmp_path, rows):
    meta = Path(tmp_path) / "data" / "meta"
    meta.mkdir(parents=True, exist_ok=True)
    ivl = pd.DataFrame(rows, columns=["ticker", "start", "end"])
    ivl["start"] = pd.to_datetime(ivl["start"])
    ivl["end"] = pd.to_datetime(ivl["end"])
    ivl.to_parquet(meta / "sp500_membership_intervals.parquet", index=False)
    uni = pd.DataFrame({"ticker": ["AAA", "BBB", "GHOST"],
                        "name": ["A", "B", "G"],
                        "gics_sector": ["Tech"] * 3,
                        "universe": ["sp500"] * 3})
    uni.to_parquet(meta / "universe.parquet", index=False)
    return {"data_dir": str(Path(tmp_path) / "data")}


def _prices(n=400, start="2014-06-02"):
    idx = pd.bdate_range(start, periods=n)
    ghost = 100 * np.exp(np.cumsum(np.full(n, 0.01)))
    aaa = 100 * np.exp(np.cumsum(np.full(n, 0.002)))
    bbb = 100 * np.exp(np.cumsum(np.full(n, 0.0005)))
    return pd.DataFrame({"AAA": aaa, "BBB": bbb, "GHOST": ghost}, index=idx)


def _kwargs(cfg, universe_pit):
    return {
        "hypothesis_id": "hyp_spark_pit",
        "signal_ref": "test",
        "params": {"type": "momentum", "lookback": 5, "holding": 1,
                   "turnover": 1.0},
        "universe_pit": universe_pit,
        "dates": {"is_start": "2015-01-05", "is_end": "2015-11-30",
                  "oos_start": "2015-07-01", "oos_end": "2015-11-30"},
        "costs": {"bps": 5.0, "slippage": 2.0, "borrow": 0.0},
        "splits": {"purge": 0, "embargo": 0},
        "seed": 7,
        "cfg": cfg,
    }


@pytest.fixture
def spark_pit(tmp_path, monkeypatch):
    cfg = _write_intervals(tmp_path, INTERVALS_2015)
    prices = _prices()

    def _matrix(tickers, start=None, end=None, cfg=None):
        cols = [t for t in tickers if t in prices.columns]
        out = prices[cols]
        if start:
            out = out[out.index >= start]
        if end:
            out = out[out.index <= end]
        return out

    monkeypatch.setattr(spark_bridge, "adj_close_matrix", _matrix)
    return cfg, prices


def test_spark_validated_stamps_single_date(spark_pit):
    cfg, _prices_ = spark_pit
    out = spark_bridge.run_backtest(
        **_kwargs(cfg, "AAA,BBB,GHOST@2015-01-05"))
    # §15.2 contract keys unchanged (additive stamps only)
    for key in ("sr", "T", "skew", "kurt", "gross_sr", "cost_drag",
                "ic_mean", "ic_series_uri", "symbols", "oos_sr", "oos_T",
                "simulated", "provider"):
        assert key in out, key
    assert out["simulated"] is False
    assert out["provider"] == "alpha_engine"
    assert out["symbols"] == 3
    assert out["universe_as_of"] == "2015-01-05"
    assert out["universe_basis"] == "sp500-pit"
    assert out["universe_validation"] == "single-date-static-list"
    assert out["pit_coverage"] == ["2014-01-01", "2016-12-31"]
    assert out["member_counts"] == {"2015-01-05": 3}
    assert out["n_requested"] == 3
    assert out["n_validated"] == 3
    assert out["universe_excluded"] == []
    assert out["pit_tail_provisional"] is False


def test_spark_nonmember_fails_loud(spark_pit):
    cfg, _prices_ = spark_pit
    with pytest.raises(ValueError, match="not PIT members") as exc:
        spark_bridge.run_backtest(**_kwargs(cfg, "AAA,BBB,ZZZ@2015-01-05"))
    assert "ZZZ" in str(exc.value)
    # per-date: GHOST validates in January, fails after leaving
    spark_bridge.run_backtest(**_kwargs(cfg, "AAA,BBB,GHOST@2015-01-05"))
    with pytest.raises(ValueError, match="not PIT members") as exc2:
        spark_bridge.run_backtest(
            **_kwargs(cfg, "AAA,BBB,GHOST@2015-09-01"))
    assert "GHOST" in str(exc2.value)


def test_spark_uncovered_date_fails_loud(spark_pit):
    cfg, _prices_ = spark_pit
    with pytest.raises(ValueError, match="PIT unavailable"):
        spark_bridge.run_backtest(
            **_kwargs(cfg, "AAA,BBB,GHOST@1990-01-01"))


def test_spark_no_date_unvalidated_label(spark_pit):
    cfg, _prices_ = spark_pit
    out = spark_bridge.run_backtest(**_kwargs(cfg, "AAA,BBB,GHOST"))
    assert out["universe_as_of"] is None
    assert out["universe_basis"] == "caller-list-unvalidated"
    assert out["universe_validation"] == "none-no-as-of-date"
    assert out["member_counts"] == {}
    assert out["n_requested"] == 3
    assert out["n_validated"] is None
    assert out["universe_excluded"] is None
    assert out["symbols"] == 3


def test_spark_stamps_never_shrink_valid_list(spark_pit):
    cfg, _prices_ = spark_pit
    validated = spark_bridge.run_backtest(
        **_kwargs(cfg, "AAA,BBB,GHOST@2015-01-05"))
    unvalidated = spark_bridge.run_backtest(**_kwargs(cfg, "AAA,BBB,GHOST"))
    assert validated["sr"] == unvalidated["sr"]
    assert validated["T"] == unvalidated["T"]
    assert validated["symbols"] == unvalidated["symbols"] == 3


def test_spark_tail_provisional_stamps(tmp_path, monkeypatch):
    rows = [
        ("AAA", "2014-01-01", "2026-08-18"),
        ("BBB", "2014-01-01", "2026-08-18"),
        ("GHOST", "2014-01-01", "2026-08-18"),
    ]
    meta = Path(tmp_path) / "data" / "meta"
    meta.mkdir(parents=True, exist_ok=True)
    ivl = pd.DataFrame(rows, columns=["ticker", "start", "end"])
    ivl["start"] = pd.to_datetime(ivl["start"])
    ivl["end"] = pd.to_datetime(ivl["end"])
    ext = extend_open_intervals(ivl, extended_to="2026-11-06")
    ext.to_parquet(meta / "sp500_membership_intervals.parquet", index=False)
    uni = pd.DataFrame({"ticker": ["AAA", "BBB", "GHOST"],
                        "name": ["A", "B", "G"],
                        "gics_sector": ["Tech"] * 3,
                        "universe": ["sp500"] * 3})
    uni.to_parquet(meta / "universe.parquet", index=False)
    cfg = {"data_dir": str(Path(tmp_path) / "data")}
    prices = _prices()

    def _matrix(tickers, start=None, end=None, cfg=None):
        cols = [t for t in tickers if t in prices.columns]
        out = prices[cols]
        if start:
            out = out[out.index >= start]
        if end:
            out = out[out.index <= end]
        return out

    monkeypatch.setattr(spark_bridge, "adj_close_matrix", _matrix)
    out = spark_bridge.run_backtest(
        **_kwargs(cfg, "AAA,BBB,GHOST@2026-11-06"))
    assert out["universe_basis"] == "sp500-pit"
    assert out["member_counts"] == {"2026-11-06": 3}
    assert out["pit_tail_provisional"] is True
    assert out["pit_observed_end"] == "2026-08-18"
    assert out["pit_extended_to"] == "2026-11-06"
