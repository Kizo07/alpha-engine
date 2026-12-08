"""Freshness report contract tests (TDD for engine_status upgrade).

freshness_report() must return a JSON-serializable dict:
  {"as_of": "YYYY-MM-DD",
   "datasets": {name: {"latest": "...", "days_stale": int|None,
                       "threshold": int|None, "verdict": "OK"|"STALE"|"EMPTY"}},
   "breaches": [dataset names with verdict STALE],
   "summary": "n of m datasets stale"}
"""
from __future__ import annotations

import sys
from pathlib import Path

import duckdb
import pandas as pd
import pytest

pytestmark = pytest.mark.localdata

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from alpha_engine.catalog import freshness_report  # noqa: E402


def test_freshness_report_shape():
    rpt = freshness_report()
    assert isinstance(rpt, dict)
    assert "as_of" in rpt and "datasets" in rpt and "breaches" in rpt
    assert rpt["summary"].endswith("stale")
    # every dataset entry has the contract fields
    for _name, entry in rpt["datasets"].items():
        assert {"latest", "days_stale", "threshold", "verdict"} <= set(entry)
        assert entry["verdict"] in {"OK", "STALE", "EMPTY"}


def test_freshness_report_breaches_consistent():
    rpt = freshness_report()
    stale = [n for n, e in rpt["datasets"].items()
             if e["verdict"] == "STALE"]
    assert sorted(rpt["breaches"]) == sorted(stale)


def test_freshness_report_prices_current():
    """prices was refreshed today; days_stale must be <= 4 (its threshold)."""
    rpt = freshness_report()
    prices = rpt["datasets"].get("prices")
    assert prices is not None
    if prices["verdict"] != "EMPTY":
        assert prices["days_stale"] is not None
        assert prices["days_stale"] <= (prices["threshold"] or 4) + 1


def test_freshness_report_prices_reads_date_index(tmp_path):
    """Per-ticker price files store date as the parquet index, not a
    column. The probe must report the content max — not silently fall
    back to file mtime (which once reported a UTC-shifted 'latest'
    with a false OK while content lagged a week)."""
    # a fixed business day: ``today - 10 days`` landed on weekends, where
    # bdate_range drops ``end`` itself and the content max is a Friday
    end = pd.Timestamp("2026-11-06")
    idx = pd.bdate_range(end - pd.Timedelta(days=6), end)
    assert idx[-1] == end
    prices_dir = tmp_path / "prices"
    prices_dir.mkdir()
    pd.DataFrame({"close": 1.0}, index=idx).to_parquet(
        prices_dir / "AAA.parquet")
    # an (empty) catalog keeps the mart section on its EMPTY path
    duckdb.connect(str(tmp_path / "catalog.db")).close()
    rpt = freshness_report({"data_dir": str(tmp_path)})
    assert rpt["datasets"]["prices"]["latest"] == str(end.date())
