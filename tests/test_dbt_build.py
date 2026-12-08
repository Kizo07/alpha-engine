import shutil
import sys
from pathlib import Path

import duckdb
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alpha_engine.datasets import (_find_dbt, check_relation_matches_specs,
                                   create_raw_views, generate_dbt_yaml,
                                   load_dataset_specs, run_dbt)

pytestmark = pytest.mark.skipif(
    _find_dbt() is None, reason="dbt executable not installed")


def test_dbt_build_offline(synthetic_store):
    tmp, cfg, wide = synthetic_store
    specs = load_dataset_specs(cfg)
    assert len(create_raw_views(cfg)) == 28
    generate_dbt_yaml(specs, cfg)

    # keep dbt artifacts (target/, logs/) out of the repo
    rc, output = run_dbt("build", cfg, target_path=tmp / "target",
                         log_path=tmp / "logs")
    assert rc == 0, output[-3000:]

    from alpha_engine.store import connect_catalog
    con = connect_catalog(Path(tmp) / "data" / "catalog.db")
    try:
        # C2: staging AND mart relations match spec columns exactly
        problems = check_relation_matches_specs(cfg, specs)
        assert problems is not None, "catalog unexpectedly unopenable"
        assert problems == []

        # staging relations live in the staging schema
        stg = con.execute(
            "SELECT table_schema, table_name FROM information_schema.tables "
            "WHERE table_name LIKE 'stg_%' ORDER BY table_name").fetchall()
        assert {r[0] for r in stg} == {"staging"}
        assert len(stg) == 11  # 3 equity + 8 factor staging views

        # reconcile ret_1d with pandas on every synthetic ticker
        sql_rets = con.execute(
            "SELECT date, ticker, ret_1d FROM marts.returns_daily ORDER BY ticker, date"
        ).fetchdf().set_index(["date", "ticker"])["ret_1d"]
        pd_rets = wide.pct_change().stack()
        joined = pd.DataFrame({"sql": sql_rets, "pandas": pd_rets}).dropna()
        # one sql row lacks a pandas counterpart: T000's gap-resumption row
        # (pandas pct_change vs NaN across the gap) - documented convention
        assert len(joined) == len(sql_rets) - 1
        assert float((joined.sql - joined.pandas).abs().max()) < 1e-12

        # momentum: exact on gap-free tickers (T001..T004) for all windows;
        # row-window convention diverges from pandas only on the gapped T000
        for col, window in (("mom_63d", 63), ("mom_126d", 126), ("mom_252d", 252)):
            mom = con.execute(
                f"SELECT date, ticker, {col} FROM marts.momentum_scores"
            ).fetchdf().set_index(["date", "ticker"])[col]
            pd_mom = (wide / wide.shift(window) - 1).stack()
            j2 = pd.DataFrame({"sql": mom, "pandas": pd_mom}).dropna()
            gap_free = j2[j2.index.get_level_values(1) != "T000"]
            assert float((gap_free.sql - gap_free.pandas).abs().max()) < 1e-10

        # quotes_latest = last row per ticker, reconciled with pandas
        q = con.execute(
            "SELECT ticker, date, close FROM marts.quotes_latest ORDER BY ticker"
        ).fetchdf()
        assert list(q["ticker"]) == sorted(wide.columns)
        for _, row in q.iterrows():
            s = wide[row["ticker"]]
            assert row["close"] == pytest.approx(s.iloc[-1], rel=1e-12)

        # rank_126d: 1 = best mom per date
        bad = con.execute("""
            WITH ranked AS (
                SELECT date, mom_126d,
                       rank() OVER (PARTITION BY date ORDER BY mom_126d DESC) r
                FROM marts.momentum_scores
            )
            SELECT COUNT(*) FROM ranked WHERE r = 1 AND mom_126d IS NULL
        """).fetchone()[0]
        assert bad == 0

        # --- factors layer ---
        # unified mart: daily french rows + monthly aqr/jkp rows, namespaced ids
        rows = con.execute("""
            SELECT frequency, source, count(DISTINCT factor_id)
            FROM marts.factors_daily GROUP BY 1, 2 ORDER BY 1, 2
        """).fetchall()
        assert ("daily", "french", 8) in rows
        assert ("monthly", "aqr", 2) in rows
        assert ("monthly", "jkp", 2) in rows
        # ff staging converted pct->decimal (rf fixture = 0.012 pct -> 0.00012)
        rf0 = con.execute("SELECT rf FROM staging.stg_ff_factors LIMIT 1").fetchone()[0]
        assert rf0 == pytest.approx(0.00012)
        # thematic staging converted pct->decimal; counts pass through
        th = con.execute(
            "SELECT ai_theme, ai_infra, oil_px, oil_eq, ai_theme_n, "
            "ai_infra_n, oil_px_n, oil_eq_n FROM staging.stg_thematic LIMIT 1"
        ).fetchone()
        assert all(abs(v) < 0.1 for v in th[:4])
        assert th[4:] == (7, 1, 3, 1)
        # thematic legs land in the unified mart as daily rows
        trows = con.execute("""
            SELECT frequency, source, count(DISTINCT factor_id)
            FROM marts.factors_daily
            WHERE source = 'thematic' GROUP BY 1, 2
        """).fetchall()
        assert trows == [("daily", "thematic", 4)]
        # ust staging converted pct->decimal
        y = con.execute("SELECT y_10y FROM staging.stg_ust_yields LIMIT 1").fetchone()[0]
        assert 0.0 < y < 0.1
        # risk-free marts exist and are decimal-sized
        rfd = con.execute("SELECT avg(rf) FROM marts.risk_free_daily").fetchone()[0]
        assert 0 < rfd < 0.001
        rfm = con.execute("SELECT count(*), max(rf) FROM marts.risk_free_monthly").fetchone()
        assert rfm[0] > 0 and rfm[1] < 0.01
        # benchmark ticker kept VERBATIM (no dash normalization)
        bt = con.execute("SELECT DISTINCT ticker FROM staging.stg_benchmarks").fetchall()
        assert bt == [("DX-Y.NYB",)]
        # jkp namespacing + offline dedupe pin: staging keeps the row with the
        # LARGEST n_factors per (name, date) - fixture has a dup at months[0]
        jids = {r[0] for r in con.execute(
            "SELECT DISTINCT factor_id FROM marts.factors_daily WHERE source='jkp'"
        ).fetchall()}
        assert jids == {"jkp_be_me", "jkp_mom_12_2"}
        dedup = con.execute("""
            SELECT ret FROM staging.stg_jkp_factors
            WHERE name = 'be_me'
              AND date = (SELECT min(date) FROM staging.stg_jkp_factors WHERE name='be_me')
        """).fetchone()
        assert dedup[0] == pytest.approx(0.05)  # max-n row survived, -0.99 dropped
    finally:
        con.close()
