"""Roadmap 0.3 PIT wiring (offline, synthetic intervals/prices).

2015 backtest must exclude non-members per rebalance date, missing
intervals must error explicitly (never silent snapshot), and every
result must stamp universe_basis + per-date member counts.
"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alpha_engine.backtest.kernels import run_sweep
from alpha_engine.backtest.engine import run_cross_sectional_momentum
from alpha_engine.extdata.universe_pit import load_membership_panel
from alpha_engine.universe import members_on, membership_panel


def _write_intervals(tmp_path, rows):
    meta = Path(tmp_path) / "data" / "meta"
    meta.mkdir(parents=True, exist_ok=True)
    ivl = pd.DataFrame(rows, columns=["ticker", "start", "end"])
    ivl["start"] = pd.to_datetime(ivl["start"])
    ivl["end"] = pd.to_datetime(ivl["end"])
    ivl.to_parquet(meta / "sp500_membership_intervals.parquet", index=False)
    # snapshot universe for non-strict fallback checks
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


INTERVALS_2015 = [
    ("AAA", "2014-01-01", "2016-12-31"),
    ("BBB", "2014-01-01", "2016-12-31"),
    # GHOST leaves mid-2015: member in H1, non-member in H2
    ("GHOST", "2014-01-01", "2015-06-30"),
]


def test_panel_truth_table_and_boundaries(tmp_path):
    cfg = _write_intervals(tmp_path, INTERVALS_2015)
    idx = pd.to_datetime(["2015-06-30", "2015-07-01", "2015-01-05"])
    idx = idx.sort_values()
    panel = load_membership_panel(cfg, idx, columns=["AAA", "GHOST", "ZZZ"])
    assert bool(panel.loc["2015-06-30", "GHOST"]) is True   # end inclusive
    assert bool(panel.loc["2015-07-01", "GHOST"]) is False
    assert bool(panel.loc["2015-01-05", "AAA"]) is True
    assert not panel["ZZZ"].any()  # never a member


def test_panel_missing_intervals_errors(tmp_path):
    cfg = {"data_dir": str(Path(tmp_path) / "data")}
    (Path(tmp_path) / "data" / "meta").mkdir(parents=True, exist_ok=True)
    with pytest.raises(FileNotFoundError, match="PIT intervals not built"):
        load_membership_panel(cfg, pd.bdate_range("2015-01-02", periods=3))
    with pytest.raises(FileNotFoundError, match="build_universe"):
        membership_panel(pd.bdate_range("2015-01-02", periods=3), cfg=cfg)


def test_panel_uncovered_date_errors(tmp_path):
    cfg = _write_intervals(tmp_path, INTERVALS_2015)
    with pytest.raises(ValueError, match="does not cover"):
        load_membership_panel(cfg, pd.bdate_range("2017-01-02", periods=3))


def test_members_on_strict_missing_and_uncovered(tmp_path):
    cfg = _write_intervals(tmp_path, INTERVALS_2015)
    pit = members_on("2015-01-05", cfg=cfg, strict=True)
    assert pit["universe"].iloc[0] == "sp500-pit"
    assert "GHOST" in pit["ticker"].tolist()
    gone = members_on("2015-09-01", cfg=cfg, strict=True)
    assert "GHOST" not in gone["ticker"].tolist()
    with pytest.raises(ValueError, match="PIT unavailable"):
        members_on("1990-01-01", cfg=cfg, strict=True)
    # non-strict legacy fallback preserved (snapshot, distinguishable)
    fb = members_on("1990-01-01", cfg=cfg)
    assert fb["universe"].iloc[0] == "sp500"


def test_runner_2015_excludes_nonmembers_per_rebalance(tmp_path):
    cfg = _write_intervals(tmp_path, INTERVALS_2015)
    prices = _prices()
    mask = membership_panel(prices.index, columns=list(prices.columns), cfg=cfg)
    res = run_cross_sectional_momentum(prices, lookback_days=21, top_n=1,
                                       rebalance="ME", membership=mask)
    w = res["weights"]
    # Selection is per rebalance date: the June basket (GHOST still a
    # member then) holds into July, but no rebalance from July on may
    # select it again.
    h2 = w.loc["2015-08-01":]
    assert (h2["GHOST"] == 0).all(), "GHOST selected after leaving index"
    assert (h2["AAA"] > 0).any()
    counts = res["metrics"]["member_counts"]
    assert counts, "member_counts stamp missing"
    # H1 2015 counts include GHOST (3), H2 exclude it (2)
    assert any(v == 3 for k, v in counts.items() if k < "2015-07-01")
    assert all(v == 2 for k, v in counts.items() if k >= "2015-07-01")
    # legacy path (no membership) would have picked GHOST: sanity
    legacy = run_cross_sectional_momentum(prices, lookback_days=21, top_n=1,
                                          rebalance="ME")
    assert (legacy["weights"].loc["2015-07-01":, "GHOST"] > 0).any()


def test_sweep_ghost_never_chosen(tmp_path):
    prices = _prices(n=500)
    mask = pd.DataFrame(True, index=prices.index, columns=prices.columns)
    mask["GHOST"] = False
    masked = run_sweep(prices, [21], [1], use_gpu=False, membership=mask)
    members_only = run_sweep(prices[["AAA", "BBB"]], [21], [1], use_gpu=False)
    got = float(masked["results"].loc[(21, 1), "cagr"])
    ref = float(members_only["results"].loc[(21, 1), "cagr"])
    assert abs(got - ref) < 1e-9
    unmasked = run_sweep(prices, [21], [1], use_gpu=False)
    assert float(unmasked["results"].loc[(21, 1), "cagr"]) > got + 0.5


def _call_tool(name, args):
    import alpha_engine.mcp_server as m
    result = asyncio.run(m.mcp.call_tool(name, args))
    return result.content[0].text


@pytest.fixture
def mcp_pit(tmp_path, monkeypatch):
    # ops import load_config / adj_close_matrix at call time: patch the
    # source modules (the seams the @op bodies read through)
    import alpha_engine.catalog as catalog
    import alpha_engine.config as config
    cfg = _write_intervals(tmp_path, INTERVALS_2015)
    prices = _prices()
    monkeypatch.setattr(config, "load_config", lambda *a, **k: cfg)

    def _matrix(tickers, start=None, end=None, cfg=None):
        cols = [t for t in tickers if t in prices.columns]
        out = prices[cols]
        if start:
            out = out[out.index >= start]
        if end:
            out = out[out.index <= end]
        return out
    monkeypatch.setattr(catalog, "adj_close_matrix", _matrix)
    return cfg, prices


def test_mcp_momentum_2015_pit_stamps_and_counts(mcp_pit):
    text = _call_tool("run_momentum_backtest", {
        "lookback_days": 21, "top_n": 1, "rebalance": "ME",
        "start": "2015-01-01", "end": "2015-12-31"})
    payload = json.loads(text)
    assert payload["universe_basis"] == "sp500-pit"
    assert payload["pit_coverage"] == ["2014-01-01", "2016-12-31"]
    assert payload["in_sample"] is True
    assert payload["n_universe_pit"] == 3
    counts = payload["member_counts"]
    assert counts, counts
    assert all(v == 3 for k, v in counts.items() if k < "2015-07-01")
    assert all(v == 2 for k, v in counts.items() if k >= "2015-07-01")
    assert "error" not in payload


def test_mcp_momentum_snapshot_basis_is_stamped(mcp_pit, monkeypatch):
    import alpha_engine.ops._common as common
    uni = pd.DataFrame({"ticker": ["AAA", "BBB", "GHOST"],
                        "name": ["A", "B", "G"],
                        "gics_sector": ["Tech"] * 3})
    monkeypatch.setattr(common, "universe_frame", lambda cfg=None: uni)
    text = _call_tool("run_momentum_backtest", {
        "lookback_days": 21, "top_n": 1, "start": "2015-01-01",
        "end": "2015-12-31", "universe_basis": "snapshot"})
    payload = json.loads(text)
    assert payload["universe_basis"] == "snapshot"
    assert payload["survivorship_biased"] is True
    assert payload["member_counts"]


def test_mcp_explicit_uncovered_end_errors(mcp_pit):
    text = _call_tool("run_momentum_backtest", {
        "start": "2015-01-01", "end": "2017-06-30"})
    payload = json.loads(text)
    assert "error" in payload and "does not cover" in payload["error"]
    assert "metrics" not in payload


def test_panel_for_window_truncates_only_stale_tail(tmp_path):
    from alpha_engine.universe import membership_panel_for_window
    cfg = _write_intervals(tmp_path, INTERVALS_2015)
    idx = pd.bdate_range("2016-12-01", periods=40)  # extends past 2016-12-31
    panel, truncated = membership_panel_for_window(
        idx, columns=["AAA"], cfg=cfg, truncate_tail=True)
    assert truncated == "2016-12-31"
    assert panel.index.max() <= pd.Timestamp("2016-12-31")
    with pytest.raises(ValueError, match="does not cover"):
        membership_panel_for_window(idx, columns=["AAA"], cfg=cfg,
                                    truncate_tail=False)


def test_mcp_members_as_of_unbuilt_universe_returns_json(monkeypatch):
    # M2 edge: neither intervals nor snapshot built -> stamped JSON,
    # never a traceback string.
    import alpha_engine.universe as uni_mod

    def _raise(as_of=None, cfg=None, strict=False):
        raise FileNotFoundError("universe not built yet: /nope.parquet")
    monkeypatch.setattr(uni_mod, "members_on", _raise)
    payload = json.loads(_call_tool("universe_members_as_of",
                                    {"as_of": "2015-01-01"}))
    assert payload["universe_basis"] == "unavailable"
    assert payload["pit_covered"] is False
    assert payload["tickers"] == []
    assert "error" in payload


def test_mcp_missing_intervals_errors(tmp_path, monkeypatch):
    import alpha_engine.config as config
    cfg = {"data_dir": str(Path(tmp_path) / "empty" / "data")}
    monkeypatch.setattr(config, "load_config", lambda *a, **k: cfg)
    text = _call_tool("run_momentum_backtest", {
        "start": "2015-01-01", "end": "2015-12-31"})
    payload = json.loads(text)
    assert "error" in payload and "PIT" in payload["error"]
    assert "metrics" not in payload


def test_mcp_sweep_pit_stamps(mcp_pit):
    text = _call_tool("run_param_sweep", {
        "lookbacks": "21", "top_ns": "1", "use_gpu": False})
    payload = json.loads(text)
    assert payload["universe_basis"] == "sp500-pit"
    assert payload["tradability_mask"] is True
    assert payload["member_counts"]
    assert payload["results"], "sweep results missing"


def test_mcp_factor_pit_stamps(mcp_pit, monkeypatch):
    import alpha_engine.factor_lab as fl
    _cfg, prices = mcp_pit
    panels = {k: prices.copy() for k in
              ("CLOSE", "OPEN", "HIGH", "LOW", "VOLUME", "ADJ_CLOSE")}
    monkeypatch.setattr(fl, "load_price_panels",
                        lambda cfg=None, start=None, end=None,
                        universe_basis="pit", fields=None:
                        (panels, prices, None))
    text = _call_tool("run_factor_analysis", {"signal_name": "mom_21d", "q": 2})
    payload = json.loads(text)
    assert payload["universe_basis"] == "sp500-pit"
    assert payload["member_counts"]
    assert payload["sector_basis"] == "snapshot"


def test_factor_panels_masked_to_pit(tmp_path, monkeypatch):
    import duckdb
    import alpha_engine.factor_lab as fl
    cfg = _write_intervals(tmp_path, INTERVALS_2015)
    prices = _prices(n=120)
    rows = []
    for tic in prices.columns:
        for d, v in prices[tic].items():
            rows.append((d, tic, v, v, v, v, float(v), 1000.0))
    long = pd.DataFrame(rows, columns=["date", "ticker", "open", "high",
                                       "low", "close", "adj_close", "volume"])
    con = duckdb.connect(":memory:")
    con.register("long_df", long)
    con.execute("CREATE TABLE prices AS SELECT * FROM long_df")
    monkeypatch.setattr(fl, "_connect_ro", lambda cfg=None: con)
    monkeypatch.setattr(fl, "panel_engine", lambda cfg=None: "pandas")
    panels, px, _sec = fl.load_price_panels(cfg=cfg, universe_basis="pit")
    assert px["GHOST"].loc["2015-07-01":].isna().all()
    assert px["AAA"].notna().all()
    # snapshot basis leaves GHOST untouched
    con2 = duckdb.connect(":memory:")
    con2.register("long_df", long)
    con2.execute("CREATE TABLE prices AS SELECT * FROM long_df")
    monkeypatch.setattr(fl, "_connect_ro", lambda cfg=None: con2)
    _p2, px2, _s2 = fl.load_price_panels(cfg=cfg, universe_basis="snapshot")
    assert px2["GHOST"].notna().all()


def test_membership_stamps_fail_loud_past_coverage(tmp_path):
    # M1: stamps must never silently stamp sp500-pit with zero counts.
    from alpha_engine.universe import membership_stamps
    cfg = _write_intervals(tmp_path, INTERVALS_2015)
    prices = _prices()
    mask = membership_panel(prices.index, columns=list(prices.columns),
                            cfg=cfg)
    future = prices.copy()
    future.index = pd.bdate_range("2017-01-02", periods=len(prices))
    with pytest.raises(ValueError, match="does not cover"):
        membership_stamps(mask, future, cfg=cfg)


def test_members_on_fallback_carries_warning(tmp_path):
    # M2: snapshot fallback is distinguishable AND warned in-band.
    cfg = _write_intervals(tmp_path, INTERVALS_2015)
    fb = members_on("1990-01-01", cfg=cfg)
    assert fb["universe"].iloc[0] == "sp500"
    assert "warning" in fb.columns
    assert "snapshot" in str(fb["warning"].iloc[0])


def test_runner_weights_zero_after_leaving(tmp_path):
    # L3: exported weights must not show a leaver as held mid-period.
    cfg = _write_intervals(tmp_path, INTERVALS_2015)
    prices = _prices()
    mask = membership_panel(prices.index, columns=list(prices.columns),
                            cfg=cfg)
    res = run_cross_sectional_momentum(prices, lookback_days=21, top_n=1,
                                       rebalance="ME", membership=mask)
    w = res["weights"]
    assert (w.loc["2015-07-01":, "GHOST"] == 0).all()


def test_sweep_date_varying_membership_zeroes_leaver(tmp_path):
    # L4c: date-varying mask (not just never-member): leaver returns
    # after exit are zeroed, matching a NaN-truncated price panel run
    # through the price-present validity path without membership=.
    cfg = _write_intervals(tmp_path, INTERVALS_2015)
    prices = _prices(n=500)
    mask = membership_panel(prices.index, columns=list(prices.columns),
                            cfg=cfg)
    masked = run_sweep(prices, [21], [1], use_gpu=False, membership=mask)
    truncated = prices.copy()
    truncated.loc["2015-07-01":, "GHOST"] = np.nan
    ref = run_sweep(truncated, [21], [1], use_gpu=False)
    got = float(masked["results"].loc[(21, 1), "cagr"])
    assert abs(got - float(ref["results"].loc[(21, 1), "cagr"])) < 1e-9
    unmasked = run_sweep(prices, [21], [1], use_gpu=False)
    assert float(unmasked["results"].loc[(21, 1), "cagr"]) > got + 0.5


def test_factor_panels_masked_polars_branch(tmp_path, monkeypatch):
    # L4d: the polars loader branch masks identically to pandas.
    import duckdb
    import alpha_engine.factor_lab as fl
    cfg = _write_intervals(tmp_path, INTERVALS_2015)
    prices = _prices(n=120)
    rows = []
    for tic in prices.columns:
        for d, v in prices[tic].items():
            rows.append((d, tic, v, v, v, v, float(v), 1000.0))
    long = pd.DataFrame(rows, columns=["date", "ticker", "open", "high",
                                       "low", "close", "adj_close",
                                       "volume"])
    con = duckdb.connect(":memory:")
    con.register("long_df", long)
    con.execute("CREATE TABLE prices AS SELECT * FROM long_df")
    monkeypatch.setattr(fl, "_connect_ro", lambda cfg=None: con)
    monkeypatch.setattr(fl, "panel_engine", lambda cfg=None: "polars")
    panels, px, _sec = fl.load_price_panels(cfg=cfg,
                                            universe_basis="pit")
    assert px["GHOST"].loc["2015-07-01":].isna().all()
    assert px["AAA"].notna().all()


def test_mcp_factor_end_to_end_masking(mcp_pit, monkeypatch):
    # L4e: composition, not just stamps — real loader + real mask.
    import duckdb
    import alpha_engine.factor_lab as fl
    _cfg, prices = mcp_pit
    rows = []
    for tic in prices.columns:
        for d, v in prices[tic].items():
            rows.append((d, tic, v, v, v, v, float(v), 1000.0))
    long = pd.DataFrame(rows, columns=["date", "ticker", "open", "high",
                                       "low", "close", "adj_close",
                                       "volume"])
    con = duckdb.connect(":memory:")
    con.register("long_df", long)
    con.execute("CREATE TABLE prices AS SELECT * FROM long_df")
    monkeypatch.setattr(fl, "_connect_ro", lambda cfg=None: con)
    monkeypatch.setattr(fl, "panel_engine", lambda cfg=None: "pandas")
    text = _call_tool("run_factor_analysis",
                      {"signal_name": "mom_21d", "q": 2})
    payload = json.loads(text)
    assert payload["universe_basis"] == "sp500-pit"
    assert payload["sector_basis"] == "snapshot"
    assert all(v == 2 for k, v in payload["member_counts"].items()
               if k >= "2015-07-01")


def test_cli_demo_and_sweep_stamp_pit(tmp_path, monkeypatch, capsys):
    # M3: CLI backtest paths serve PIT numbers with stamps by default.
    import alpha_engine.catalog as catalog
    import alpha_engine.config as config
    from alpha_engine.cli import main as cli_main
    cfg = _write_intervals(tmp_path, INTERVALS_2015)
    prices = _prices()
    monkeypatch.setattr(config, "load_config", lambda *a, **k: cfg)
    monkeypatch.setattr(
        catalog, "adj_close_matrix",
        lambda tickers, start=None, end=None, cfg=None: prices[
            [t for t in tickers if t in prices.columns]].loc[
            (prices.index >= start) if start else prices.index])
    assert cli_main(["demo", "--lookback-days", "21", "--top-n", "1",
                     "--start", "2015-01-01"]) == 0
    out = capsys.readouterr().out
    assert '"universe_basis": "sp500-pit"' in out
    assert cli_main(["sweep", "--lookbacks", "21", "--top-ns", "1",
                     "--no-gpu", "--start", "2015-01-01"]) == 0
    out = capsys.readouterr().out
    assert '"universe_basis": "sp500-pit"' in out
    assert '"tradability_mask": true' in out


def test_viz_backtest_stamps(tmp_path, monkeypatch):
    import alpha_engine.catalog as catalog
    import alpha_engine.config as config
    import alpha_engine.viz as viz
    cfg = _write_intervals(tmp_path, INTERVALS_2015)
    prices = _prices()
    monkeypatch.setattr(config, "load_config", lambda *a, **k: cfg)
    monkeypatch.setattr(
        catalog, "adj_close_matrix",
        lambda tickers, start=None, end=None, cfg=None: prices[
            [t for t in tickers if t in prices.columns]])
    _figs, meta = viz.backtest_report_figs(start="2015-01-01",
                                           lookback_days=21, top_n=1)
    assert meta["universe_basis"] == "sp500-pit"
    assert meta["member_counts"]
    assert all(v == 2 for k, v in meta["member_counts"].items()
               if k >= "2015-07-01")
