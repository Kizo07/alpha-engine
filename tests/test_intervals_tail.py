"""Censored-end provisional tail (22b sec.4.1, offline synthetic).

Upstream ends 2026-08-18; the builder extends ONLY the still-member
(open) intervals to the last trading day, stamping the observed end.
History at/before the observed end must stay bit-identical, closed
intervals must never move, strict tail lookups succeed only with the
provisional stamp visible, and dates past the extension still error.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alpha_engine.extdata.universe_pit import (
    extend_open_intervals,
    last_trading_day,
    load_intervals,
    load_membership_panel,
    membership_coverage_detail,
)
from alpha_engine.universe import (
    members_on,
    membership_panel_for_window,
    membership_stamps,
    pit_coverage,
)

PLAIN = pd.DataFrame(
    [
        ("AAA", "2026-01-05", "2026-08-18"),
        ("BBB", "2026-01-05", "2026-08-18"),
        ("OLD", "2020-01-06", "2026-06-22"),
        ("HIST", "2015-01-05", "2015-12-31"),
    ],
    columns=["ticker", "start", "end"],
)
PLAIN["start"] = pd.to_datetime(PLAIN["start"])
PLAIN["end"] = pd.to_datetime(PLAIN["end"])


def _write(tmp_path, ivl: pd.DataFrame):
    meta = Path(tmp_path) / "data" / "meta"
    meta.mkdir(parents=True, exist_ok=True)
    ivl.to_parquet(meta / "sp500_membership_intervals.parquet", index=False)
    uni = pd.DataFrame({"ticker": ["AAA", "BBB", "GHOST"],
                        "name": ["A", "B", "G"],
                        "gics_sector": ["Tech"] * 3,
                        "universe": ["sp500"] * 3})
    uni.to_parquet(meta / "universe.parquet", index=False)
    return {"data_dir": str(Path(tmp_path) / "data")}


def test_last_trading_day_weekend_rollback():
    assert last_trading_day("2026-11-08") == pd.Timestamp("2026-11-06")
    assert last_trading_day("2026-11-07") == pd.Timestamp("2026-11-06")
    assert last_trading_day("2026-11-06") == pd.Timestamp("2026-11-06")
    assert last_trading_day("2026-11-09") == pd.Timestamp("2026-11-09")


def test_extend_only_open_intervals():
    out = extend_open_intervals(PLAIN, extended_to="2026-11-06")
    by = out.set_index("ticker")
    assert by.loc["AAA", "end"] == pd.Timestamp("2026-11-06")
    assert by.loc["BBB", "end"] == pd.Timestamp("2026-11-06")
    assert by.loc["AAA", "end_observed"] == pd.Timestamp("2026-08-18")
    assert bool(by.loc["AAA", "end_is_censored"]) is True
    # closed intervals never move and are never flagged
    assert by.loc["OLD", "end"] == pd.Timestamp("2026-06-22")
    assert by.loc["HIST", "end"] == pd.Timestamp("2015-12-31")
    assert bool(by.loc["OLD", "end_is_censored"]) is False
    # history columns untouched
    pd.testing.assert_series_equal(
        out.set_index("ticker")["start"].sort_index(),
        PLAIN.set_index("ticker")["start"].sort_index())


def test_extend_noop_when_not_after_observed():
    out = extend_open_intervals(PLAIN, extended_to="2026-08-18")
    assert out["end"].max() == pd.Timestamp("2026-08-18")
    assert not out["end_is_censored"].any()
    assert (out["end_observed"] == out["end"]).all()


def test_tail_lookup_panel_and_stamps(tmp_path):
    cfg_plain = _write(tmp_path / "plain", PLAIN.copy())
    ext = extend_open_intervals(PLAIN, extended_to="2026-11-06")
    cfg = _write(tmp_path / "ext", ext)

    assert pit_coverage(cfg) == ["2015-01-05", "2026-11-06"]
    detail = membership_coverage_detail(cfg)
    assert detail["pit_observed_end"] == "2026-08-18"
    assert detail["pit_extended_to"] == "2026-11-06"
    assert detail["pit_tail_provisional"] is True

    ivl = load_intervals(cfg)
    assert "end_observed" in ivl.columns
    assert int(ivl["end_is_censored"].sum()) == 2

    # strict tail succeeds as PIT with the provisional stamp visible
    tail = members_on("2026-11-06", cfg=cfg, strict=True)
    assert tail["universe"].iloc[0] == "sp500-pit"
    assert sorted(tail["ticker"]) == ["AAA", "BBB"]
    assert bool(tail["pit_tail_provisional"].iloc[0]) is True
    assert str(tail["pit_observed_end"].iloc[0]) == "2026-08-18"

    # observed-end lookup is PIT but not provisional
    obs = members_on("2026-08-18", cfg=cfg, strict=True)
    assert sorted(obs["ticker"]) == ["AAA", "BBB"]
    assert bool(obs["pit_tail_provisional"].iloc[0]) is False

    # past the extension strict still fails loud
    with pytest.raises(ValueError, match="PIT unavailable"):
        members_on("2026-11-09", cfg=cfg, strict=True)

    # history at/before the observed end is identical plain vs extended
    idx_hist = pd.bdate_range("2026-08-10", "2026-08-18")
    p_plain = load_membership_panel(cfg_plain, idx_hist,
                                    columns=["AAA", "OLD"])
    p_ext = load_membership_panel(cfg, idx_hist, columns=["AAA", "OLD"])
    pd.testing.assert_frame_equal(p_plain, p_ext)

    # tail panel succeeds; leaver stays out; beyond still errors
    idx_tail = pd.bdate_range("2026-11-02", "2026-11-06")
    panel = load_membership_panel(cfg, idx_tail, columns=["AAA", "OLD"])
    assert bool(panel.loc["2026-11-06", "AAA"]) is True
    assert not panel["OLD"].any()
    with pytest.raises(ValueError, match="does not cover"):
        load_membership_panel(cfg, pd.bdate_range("2026-11-09", periods=2))

    # implicit window now truncates to the extended end, not 2026-08-18
    idx_wide = pd.bdate_range("2026-11-02", "2026-11-20")
    clipped, truncated = membership_panel_for_window(
        idx_wide, columns=["AAA"], cfg=cfg, truncate_tail=True)
    assert truncated == "2026-11-06"
    assert clipped.index.max() == pd.Timestamp("2026-11-06")

    # stamps carry the provisional tail disclosure
    prices = pd.DataFrame(
        {"AAA": 1.0, "BBB": 1.0, "OLD": 1.0}, index=idx_tail)
    mask = load_membership_panel(cfg, idx_tail,
                                 columns=list(prices.columns))
    stamps = membership_stamps(mask, prices, cfg=cfg)
    assert stamps["pit_coverage"] == ["2015-01-05", "2026-11-06"]
    assert stamps["pit_observed_end"] == "2026-08-18"
    assert stamps["pit_extended_to"] == "2026-11-06"
    assert stamps["pit_tail_provisional"] is True
