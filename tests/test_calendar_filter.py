"""Roadmap 0.2: calendar-filter acceptance beyond the ingest gates.

The weekday ingest filters must not disturb the trading-day helpers:
`rebalance_dates`/`rebalance_schedule` pick the last trading day per
period and never return a weekend, on legacy (weekend-polluted) or on
already-filtered indexes.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alpha_engine.factors.prep import rebalance_schedule  # noqa: E402
from alpha_engine.indicators import rebalance_dates  # noqa: E402

# Jan-2024 trading days plus the weekend fixtures 01-06 (Sat) / 01-07 (Sun).
_WEEKDAYS = pd.to_datetime(
    ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05",
     "2024-01-08", "2024-01-09", "2024-01-10",
     "2024-01-30", "2024-01-31", "2024-02-01", "2024-02-02"])
_POLLUTED = _WEEKDAYS.insert(4, pd.Timestamp("2024-01-06")) \
    .insert(5, pd.Timestamp("2024-01-07")).sort_values()


def test_rebalance_dates_never_returns_weekend():
    out = rebalance_dates(_WEEKDAYS, freq="ME")
    assert len(out) == 2
    assert (out.weekday < 5).all()
    # month-end rebalance = last trading day of each month
    assert out.tolist() == [pd.Timestamp("2024-01-31"),
                            pd.Timestamp("2024-02-02")]


def test_rebalance_dates_ignores_weekend_bars_in_input():
    # Legacy behaviour: even with weekend bars present, the month-end
    # pick is still the last trading day, never a weekend.
    out = rebalance_dates(pd.DatetimeIndex(_POLLUTED), freq="ME")
    assert (out.weekday < 5).all()
    assert out.tolist() == [pd.Timestamp("2024-01-31"),
                            pd.Timestamp("2024-02-02")]


def test_rebalance_dates_on_filtered_index_matches():
    # A weekday-filtered index (post 0.2) yields the same schedule as the
    # unfiltered one — the filter does not shift rebalance days.
    filtered = pd.DatetimeIndex(_POLLUTED[_POLLUTED.weekday < 5])
    assert rebalance_dates(filtered, freq="ME").tolist() == \
        rebalance_dates(pd.DatetimeIndex(_POLLUTED), freq="ME").tolist()


def test_rebalance_month_ending_on_weekend_picks_friday():
    # M4: the dangerous case the original fixtures never exercised —
    # August 2024 ends on Sat 08-31; the rebalance must be Fri 08-30.
    idx = pd.to_datetime(["2024-08-28", "2024-08-29", "2024-08-30",
                          "2024-08-31", "2024-09-02"])
    out = rebalance_dates(pd.DatetimeIndex(idx), freq="ME")
    assert out.tolist() == [pd.Timestamp("2024-08-30"),
                            pd.Timestamp("2024-09-02")]
    assert (out.weekday < 5).all()
    # weekend-only period contributes no rebalance date
    wknd = pd.to_datetime(["2024-08-31", "2024-09-01"])
    assert len(rebalance_dates(pd.DatetimeIndex(wknd), freq="ME")) == 0


def test_rebalance_schedule_wrapper_unaffected():
    out = rebalance_schedule(_WEEKDAYS, freq="ME")
    assert (out.weekday < 5).all()
    assert out.tolist() == [pd.Timestamp("2024-01-31"),
                            pd.Timestamp("2024-02-02")]
