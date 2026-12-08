import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import alpha_engine.factors_ingest as fi
from alpha_engine.factors_thematic import (construct_single_excess,
                                           construct_theme_basket)


def _yahoo_frame(dates, prices):
    idx = pd.DatetimeIndex(dates, name="date")
    px = pd.Series(prices, index=idx, dtype=float)
    return pd.DataFrame({
        "ticker": "T", "source": "yahoo",
        "open": px * 0.999, "high": px * 1.001, "low": px * 0.999,
        "close": px, "adj_close": px,
        "volume": 1e6, "dividends": 0.0, "splits": 0.0,
    })


def test_parse_yahoo_closes_prefers_adj_close():
    dates = pd.bdate_range("2024-01-02", periods=4)
    a = _yahoo_frame(dates, [100.0, 101.0, 102.0, 103.0])
    b = _yahoo_frame(dates[1:], [50.0, 51.0, 52.0]).drop(columns=["adj_close"])
    wide = fi.parse_yahoo_closes({"AAA": a, "BBB": b})
    assert list(wide.columns) == ["AAA", "BBB"]
    assert wide["AAA"].iloc[0] == pytest.approx(100.0)
    assert pd.isna(wide["BBB"].iloc[0])  # unioned date axis
    assert wide["BBB"].iloc[-1] == pytest.approx(52.0)  # close fallback


def test_parse_yahoo_closes_dedupes_and_skips_empty():
    dates = pd.bdate_range("2024-01-02", periods=3)
    dup = pd.concat([_yahoo_frame(dates, [10.0, 11.0, 12.0]),
                     _yahoo_frame(dates[:1], [99.0])])  # dup first date
    wide = fi.parse_yahoo_closes({"AAA": dup, "EMPTY": pd.DataFrame()})
    assert list(wide.columns) == ["AAA"]
    assert len(wide) == 3
    assert wide["AAA"].iloc[0] == pytest.approx(99.0)  # keep last


def test_parse_yahoo_closes_empty():
    assert fi.parse_yahoo_closes({}).empty
    assert fi.parse_yahoo_closes({"X": pd.DataFrame()}).empty


def test_thematic_risk_free_reads_ff_parquet(tmp_path):
    from alpha_engine.config import data_dir  # noqa: F401
    cfg = {"data_dir": str(tmp_path)}
    fdir = tmp_path / "factors"
    fdir.mkdir(parents=True)
    dates = pd.bdate_range("2024-01-02", periods=3)
    pd.DataFrame({"date": dates, "rf": [1.0, 2.0, 3.0]}).to_parquet(
        fdir / "ff_factors_daily.parquet", index=False)
    rf = fi._thematic_risk_free(dates, cfg)
    assert list(rf) == pytest.approx([0.01, 0.02, 0.03])  # pct -> decimal


def test_thematic_risk_free_ffills_capped_tail(tmp_path):
    cfg = {"data_dir": str(tmp_path)}
    fdir = tmp_path / "factors"
    fdir.mkdir(parents=True)
    # FF ends 30d before the ETF panel -> within the 45d cap: tail carried
    ff_dates = pd.bdate_range("2024-01-02", periods=3)
    pd.DataFrame({"date": ff_dates, "rf": [1.0, 2.0, 3.0]}).to_parquet(
        fdir / "ff_factors_daily.parquet", index=False)
    dates = pd.bdate_range(ff_dates[-1] + pd.Timedelta(days=1), periods=5)
    rf = fi._thematic_risk_free(dates, cfg)
    assert len(rf) == 5
    assert list(rf) == pytest.approx([0.03] * 5)  # last FF rate carried


def test_thematic_risk_free_beyond_cap_raises(tmp_path):
    cfg = {"data_dir": str(tmp_path)}
    fdir = tmp_path / "factors"
    fdir.mkdir(parents=True)
    ff_dates = pd.bdate_range("2024-01-02", periods=3)
    pd.DataFrame({"date": ff_dates, "rf": [1.0, 2.0, 3.0]}).to_parquet(
        fdir / "ff_factors_daily.parquet", index=False)
    dates = pd.bdate_range(ff_dates[-1] + pd.Timedelta(days=90), periods=5)
    with pytest.raises(RuntimeError, match="cap"):
        fi._thematic_risk_free(dates, cfg)


def test_thematic_risk_free_missing_source_raises(tmp_path):
    cfg = {"data_dir": str(tmp_path)}
    (tmp_path / "factors").mkdir(parents=True)
    dates = pd.bdate_range("2024-01-02", periods=2)
    with pytest.raises(RuntimeError, match="unavailable"):
        fi._thematic_risk_free(dates, cfg)


def _mini_universe():
    recs = {
        "AAA": ("theme", "2024-01-02"),
        "BBB": ("theme", "2024-01-02"),
        "SOXX": ("infra", "2024-01-02"),
        "SMH": ("infra", "2024-01-02"),
        "USO": ("oil_px", "2024-01-05"),  # late inception -> NaN/count discipline
        "XLE": ("oil_eq", "2024-01-02"),
    }
    uni = pd.DataFrame(
        [(b, pd.Timestamp(d)) for b, d in recs.values()],
        index=list(recs), columns=["bucket", "first_return_date"])
    return uni


def _mini_prices():
    dates = pd.bdate_range("2024-01-02", periods=8)
    n = len(dates)
    return {
        "AAA": _yahoo_frame(dates, 100 * 1.01 ** np.arange(n)),
        "BBB": _yahoo_frame(dates, 50 * 1.02 ** np.arange(n)),
        "SOXX": _yahoo_frame(dates, 200 * 0.99 ** np.arange(n)),
        "SMH": _yahoo_frame(dates, 150 * 1.005 ** np.arange(n)),
        "USO": _yahoo_frame(dates, 80 + np.arange(n, dtype=float)),
        "XLE": _yahoo_frame(dates, 90 - np.arange(n, dtype=float)),
    }


def _run_fetch(monkeypatch, tmp_path, frames):
    cfg = {"data_dir": str(tmp_path)}
    fdir = tmp_path / "factors"
    fdir.mkdir(parents=True, exist_ok=True)
    dates = pd.bdate_range("2024-01-02", periods=8)
    pd.DataFrame({"date": dates, "rf": 1.0}).to_parquet(
        fdir / "ff_factors_daily.parquet", index=False)  # 1 pct -> 0.01
    uni = _mini_universe()
    monkeypatch.setattr(fi, "load_universe", lambda *a, **k: uni)
    monkeypatch.setattr(fi, "download_yahoo", lambda t, ctx=None: frames[t])
    monkeypatch.setattr(fi, "_yahoo_total_assets",
                        lambda t, ctx=None: {"AAA": 300.0,
                                             "BBB": 100.0}.get(t, 50.0))
    return fi.fetch_thematic(cfg), uni, dates


def test_fetch_thematic_offline_parquet(monkeypatch, tmp_path):
    path, uni, dates = _run_fetch(monkeypatch, tmp_path, _mini_prices())
    assert path.name == "thematic_factors_daily.parquet"
    df = pd.read_parquet(path)
    assert list(df.columns) == ["date", "ai_theme", "ai_infra", "oil_px",
                                "oil_eq", "ai_theme_n", "ai_infra_n",
                                "oil_px_n", "oil_eq_n"]
    assert len(df) == 8
    # percent units + active counts, recomputed against Coder A construction
    closes = fi.parse_yahoo_closes(_mini_prices())
    rets = closes.pct_change()
    aum = pd.DataFrame(
        {t: {"AAA": 300.0, "BBB": 100.0}.get(t, 50.0)
         for t in closes.columns}, index=closes.index)
    rf = pd.Series(0.01, index=closes.index)
    basket = construct_theme_basket(rets, aum, rf, uni, "theme")
    pd.testing.assert_series_equal(
        df.set_index("date")["ai_theme"], basket["factor"] * 100.0,
        check_names=False, check_freq=False)
    assert (df["ai_theme_n"] == basket["n_active"].to_numpy()).all()
    assert (df["ai_theme_n"].iloc[1:] == 2).all()  # both live after lag
    single = construct_single_excess(rets, rf, uni, "SOXX", "SMH")
    pd.testing.assert_series_equal(
        df.set_index("date")["ai_infra"], single * 100.0,
        check_names=False, check_freq=False)
    assert (df["ai_infra_n"].iloc[1:] == 1).all()
    # NaN-before-inception for the late oil leg (USO first return 2024-01-05;
    # point-in-time: no lagged weight on the very first active day, so the
    # leg goes live 2024-01-08)
    early = df[df["date"] < "2024-01-08"]
    assert early["oil_px"].isna().all()
    assert (early["oil_px_n"] == 0).all()
    assert df[df["date"] >= "2024-01-08"]["oil_px"].notna().all()
    # first row has no computable return -> all-NaN factors, zero counts
    assert df.iloc[0][["ai_theme", "ai_infra", "oil_eq"]].isna().all()


def test_fetch_thematic_failure_writes_schema_only(monkeypatch, tmp_path):
    cfg = {"data_dir": str(tmp_path)}
    monkeypatch.setattr(fi, "load_universe",
                        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    path = fi.fetch_thematic(cfg)  # guarded fetch: never raises
    assert path.exists()
    df = pd.read_parquet(path)
    assert list(df.columns) == ["date", "ai_theme", "ai_infra", "oil_px",
                                "oil_eq", "ai_theme_n", "ai_infra_n",
                                "oil_px_n", "oil_eq_n"]
    assert len(df) == 0


def test_thematic_raw_spec_mirrors_ff_contract():
    spec = yaml.safe_load((ROOT / "datasets" / "raw" /
                           "thematic_factors_daily.yaml").read_text())
    assert spec["ingest"]["tool"] == "alpha_engine.factors_ingest.fetch_thematic"
    assert spec["ingest"]["cadence"] == "daily"
    assert spec["origin"]["freshness"]["warn_after"] == [8, "day"]
    assert spec["origin"]["location"] == "factors/thematic_factors_daily.parquet"
    cols = [c["name"] for c in spec["columns"]]
    assert cols == ["date", "ai_theme", "ai_infra", "oil_px", "oil_eq",
                    "ai_theme_n", "ai_infra_n", "oil_px_n", "oil_eq_n"]
