"""Real-data reconciliation of the factors layer (requires factors refreshed
and dbt built: `alpha-engine factors refresh && alpha-engine build`)."""
import sys
from pathlib import Path

import duckdb
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

pytestmark = pytest.mark.localdata


def _con():
    from alpha_engine.store import connect_catalog
    return connect_catalog(ROOT / "data" / "catalog.db")


def _monthly_series(con, factor_id: str) -> pd.Series:
    df = con.execute(
        "SELECT date, ret, frequency FROM marts.factors_daily WHERE factor_id = ?",
        [factor_id]).fetchdf()
    assert not df.empty, f"missing factor {factor_id}"
    df["m"] = pd.to_datetime(df["date"]).dt.to_period("M")
    daily = df[df["frequency"] == "daily"].groupby("m")["ret"].sum()
    monthly = df[df["frequency"] == "monthly"].groupby("m")["ret"].last()
    if len(daily):
        return pd.concat([daily, monthly[~monthly.index.isin(daily.index)]])
    return monthly


#: the isolated LSE bad prints (closes <= 10 % of both neighbours that
#: revert, e.g. 0.01) are dropped in the raw `prices` view
#: (datasets/raw/prices.yaml origin.bad_prints). Moves > +100 % that remain
#: are other artefacts -- one-day spike-ups (BRK-B 1813, TEL 1000),
#: unadjusted splits / spin-offs / reorganisations, a few real moves: 23 rows
#: in the 2026-11 store, still enough to wreck the EW market (corr 0.27).
#: Reconciliation runs without them; the bound fails if the filter regresses
#: (+9 rows) or a new batch of bad prints lands.
BAD_PRINT = 1.0
MAX_BAD_PRINTS = 30
#: the EW market needs a real cross-section: the window starts at the
#: snapshot's first date with this many names (2003-09 in the 2026-11
#: store; before that the LSE leg holds <= 5 names on most days)
MIN_NAMES = 100


def _clean_returns(con, cols: str = "date, ret_1d") -> pd.DataFrame:
    start, n_bad = con.execute(f"""
        SELECT (SELECT min(date) FROM (SELECT date FROM marts.returns_daily
                GROUP BY date HAVING count(*) >= {MIN_NAMES})),
               (SELECT count(*) FROM marts.returns_daily
                WHERE abs(ret_1d) > {BAD_PRINT})""").fetchone()
    assert start is not None, "no date with a real cross-section"
    assert n_bad <= MAX_BAD_PRINTS, f"{n_bad} bad price prints"
    return con.execute(
        f"SELECT {cols} FROM marts.returns_daily WHERE date >= ? "
        f"AND abs(ret_1d) <= {BAD_PRINT}", [start]).fetchdf()


def test_factor_inventory():
    """As-of aware: the daily set is FF (8) + thematic (4) + the global-q
    model (5) when that source has been ingested into the snapshot."""
    con = _con()
    rows = con.execute(
        "SELECT split_part(factor_id, '_', 1), frequency, "
        "COUNT(DISTINCT factor_id) FROM marts.factors_daily "
        "GROUP BY 1, 2").fetchall()
    by = {(p, f): n for p, f, n in rows}
    daily = {p: n for (p, f), n in by.items() if f == "daily"}
    assert daily.get("ff") == 8 and daily.get("thematic") == 4, daily
    assert daily.get("gq", 0) in (0, 5) and \
        set(daily) <= {"ff", "thematic", "gq"}, daily
    n_monthly = sum(n for (p, f), n in by.items() if f == "monthly")
    assert n_monthly >= 155  # 153 jkp + 3 aqr (+ gq monthly)
    con.close()


def test_mkt_rf_matches_ew_market():
    con = _con()
    ew = _clean_returns(con).groupby("date", as_index=False)["ret_1d"].mean()
    ew["m"] = pd.to_datetime(ew["date"]).dt.to_period("M")
    ew_m = ew.groupby("m")["ret_1d"].apply(lambda x: (1 + x).prod() - 1)
    mkt = _monthly_series(con, "ff_mkt_rf")
    j = pd.DataFrame({"ew": ew_m, "mkt": mkt}).dropna()
    assert len(j) >= 120
    corr = j["ew"].corr(j["mkt"])
    assert corr > 0.85, f"corr(EW, ff_mkt_rf) = {corr}"
    con.close()


def test_momentum_spread_matches_ff_mom():
    con = _con()
    fwd = _clean_returns(con, "date, ticker, ret_1d")
    start = fwd["date"].min()
    fwd["m"] = pd.to_datetime(fwd["date"]).dt.to_period("M")
    fwd_m = (fwd.groupby(["ticker", "m"])["ret_1d"]
             .apply(lambda x: (1 + x).prod() - 1).rename("fwd").reset_index())
    ms = con.execute(
        "SELECT date, ticker, rank_126d FROM marts.momentum_scores "
        "WHERE date >= ?", [start]).fetchdf()
    ms["m"] = pd.to_datetime(ms["date"]).dt.to_period("M")
    me = ms.sort_values("date").groupby([ms["m"], "ticker"]).tail(1).copy()
    me["m_next"] = me["m"] + 1
    joined = me.merge(fwd_m, left_on=["ticker", "m_next"], right_on=["ticker", "m"])

    def spread(g):
        k = max(len(g) // 5, 1)
        return (g.nsmallest(k, "rank_126d")["fwd"].mean()
                - g.nlargest(k, "rank_126d")["fwd"].mean())

    sp = joined.groupby("m_next").apply(spread, include_groups=False)
    mom = _monthly_series(con, "ff_mom")
    j = pd.DataFrame({"sp": sp, "mom": mom}).dropna()
    corr = j["sp"].corr(j["mom"])
    assert corr > 0.3, f"corr(mom spread, ff_mom) = {corr}"
    con.close()


def test_rf_magnitude_and_monthly_compounding():
    con = _con()
    avg, lo, hi = con.execute(
        "SELECT avg(rf), min(rf), max(rf) FROM marts.risk_free_daily "
        "WHERE date BETWEEN '2010-01-01' AND '2020-12-31'").fetchone()
    assert 0 <= avg <= 0.0002 and 0 <= lo and hi < 0.001
    n, mx = con.execute(
        "SELECT count(*), max(rf) FROM marts.risk_free_monthly").fetchone()
    assert n >= 1100 and 0 < mx < 0.02
    con.close()


def test_cross_source_value_and_quality_agreement():
    con = _con()
    hml_devil = _monthly_series(con, "aqr_hml_devil_us")
    hml = _monthly_series(con, "ff_hml")
    j = pd.DataFrame({"d": hml_devil, "h": hml}).dropna()
    assert j["d"].corr(j["h"]) > 0.5, "HML Devil should track HML monthly"

    qmj = _monthly_series(con, "aqr_qmj_us")
    rmw = _monthly_series(con, "ff_rmw")
    j2 = pd.DataFrame({"q": qmj, "r": rmw}).dropna()
    assert j2["q"].corr(j2["r"]) > 0.4, "QMJ should track RMW monthly"

    be_me = _monthly_series(con, "jkp_be_me")
    j3 = pd.DataFrame({"b": be_me, "h": hml}).dropna()
    assert j3["b"].corr(j3["h"]) > 0.5, "JKP be_me should track HML monthly"
    con.close()


def test_benchmarks_present_and_verbatim():
    con = _con()
    rows = con.execute(
        "SELECT DISTINCT ticker FROM staging.stg_benchmarks").fetchall()
    ticks = {r[0] for r in rows}
    assert {"^GSPC", "^VIX", "DX-Y.NYB", "GC=F"} <= ticks
    # oil went negative 2020-04-20 - real data, must not be clamped
    neg = con.execute(
        "SELECT close FROM staging.stg_benchmarks "
        "WHERE ticker='CL=F' AND date='2020-04-20'").fetchone()
    assert neg and neg[0] < 0
    con.close()


def test_get_risk_free_and_factor_helpers():
    from alpha_engine.catalog import get_factor_history, get_risk_free
    rf = get_risk_free(start="2020-01-01", end="2020-12-31")
    assert rf is not None and len(rf) > 200
    assert (rf < 0.001).all()
    df = get_factor_history(["ff_mkt_rf", "aqr_qmj_us"], start="2020-01-01")
    assert not df.empty
    assert set(df["factor_id"]) == {"ff_mkt_rf", "aqr_qmj_us"}


def test_excess_metrics_end_to_end():
    from alpha_engine.backtest.metrics import performance_report
    rf = get_risk_free_series()
    idx = pd.bdate_range("2020-01-02", periods=500)
    eq = pd.Series(100 * (1 + pd.Series(
        __import__("numpy").random.default_rng(1).normal(0.0004, 0.01, 500),
        index=idx)).cumprod())
    rep = performance_report(eq, rf=rf)
    assert "sharpe_excess" in rep and "sortino_excess" in rep
    base = performance_report(eq)
    assert rep["sharpe"] == base["sharpe"]  # raw keys unchanged

    with pytest.raises(ValueError):  # percent-unit guard
        performance_report(eq, rf=4.0)


def get_risk_free_series():
    from alpha_engine.catalog import get_risk_free
    rf = get_risk_free(start="2019-12-01", end="2022-12-31")
    assert rf is not None
    return rf
