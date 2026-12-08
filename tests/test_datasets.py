import sys
from pathlib import Path

import duckdb
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alpha_engine.datasets import (check_relation_matches_specs,
                                   check_spec_model_consistency,
                                   create_raw_views, dbt_project_dir,
                                   emit_catalog_jsonld, generate_dbt_yaml,
                                   load_dataset_specs)


def test_all_specs_valid_and_consistent():
    specs = load_dataset_specs()
    assert len(specs) == 45
    assert {s["layer"] for s in specs.values()} == {"raw", "staging", "mart"}
    assert check_spec_model_consistency(specs=specs) == []


def test_raw_specs_declare_expected_views():
    specs = load_dataset_specs()
    raw = {s["origin"]["view"] for s in specs.values() if s["layer"] == "raw"}
    assert raw == {"prices", "universe", "ticker_stats", "ff_factors_daily",
                   "ust_yields_daily", "fred_series", "aqr_factors_monthly",
                   "jkp_factors_monthly", "benchmarks",
                   "globalq_factors", "french_industries_daily",
                   "cboe_vol_indices", "macro_sentiment", "fomc_calendar",
                   "earnings_dates", "finra_short_interest", "cftc_cot",
                   "pageviews_monthly", "sp500_membership_pit",
                   "sp500_membership_intervals", "companyfacts",
                   "form4_transactions", "thirteenf_holdings",
                   "thematic_factors_daily",
                   "lse_stocks_daily", "lse_yields_daily",
                   "lse_fundamentals_reports", "lse_insider_trades"}


def test_create_raw_views_projects_contract(synthetic_store):
    tmp, cfg, _ = synthetic_store
    created = create_raw_views(cfg)
    assert len(created) == 28
    from alpha_engine.store import connect_catalog
    con = connect_catalog(Path(tmp) / "data" / "catalog.db", read_only=False)
    try:
        cols = [r[1] for r in con.execute("PRAGMA table_info('prices')").fetchall()]
        assert cols == ["ticker", "source", "date", "open", "high", "low", "close",
                        "adj_close", "volume", "dividends", "splits"]
        n = con.execute("SELECT COUNT(*) FROM prices").fetchone()[0]
        assert n > 0
    finally:
        con.close()


def test_generate_dbt_yaml_roundtrip(tmp_path):
    specs = load_dataset_specs()
    # write into a tmp project dir so the committed dbt yml is not touched
    cfg = {"data_dir": str(tmp_path / "data"),
           "datasets_dir": "datasets",
           "dbt": {"project_dir": str(tmp_path / "dbt_alpha")}}
    (tmp_path / "data").mkdir()
    written = generate_dbt_yaml(specs, cfg)
    assert all(str(tmp_path) in str(p) for p in written)
    staging = yaml.safe_load((tmp_path / "dbt_alpha" / "models" / "staging" / "schema.yml").read_text())
    marts = yaml.safe_load((tmp_path / "dbt_alpha" / "models" / "marts" / "schema.yml").read_text())
    src_tables = {t["name"]: t for t in staging["sources"][0]["tables"]}
    assert {"prices", "universe", "ticker_stats", "ff_factors_daily",
            "ust_yields_daily", "fred_series", "aqr_factors_monthly",
            "jkp_factors_monthly", "benchmarks",
            "thematic_factors_daily"} <= set(src_tables)
    assert src_tables["prices"]["freshness"]["warn_after"] == {"count": 4, "period": "day"}
    assert src_tables["ff_factors_daily"]["freshness"]["warn_after"] == {"count": 45, "period": "day"}
    assert src_tables["thematic_factors_daily"]["freshness"]["warn_after"] == {"count": 8, "period": "day"}
    stg_models = {m["name"]: m for m in staging["models"]}
    assert {"stg_prices", "stg_universe", "stg_ticker_stats", "stg_ff_factors",
            "stg_ust_yields", "stg_fred_series", "stg_aqr_factors",
            "stg_jkp_factors", "stg_benchmarks",
            "stg_thematic"} <= set(stg_models)
    assert stg_models["stg_prices"]["meta"]["spec_version"] == "1.0"
    uc = stg_models["stg_prices"]["tests"]
    assert any("unique_combination" in t for t in uc)
    # constraints.unique -> generated dbt unique test
    uni_ticker = next(c for c in stg_models["stg_universe"]["columns"]
                      if c["name"] == "ticker")
    assert "unique" in uni_ticker["tests"]
    mart_models = {m["name"]: m for m in marts["models"]}
    assert {"returns_daily", "momentum_scores", "quotes_latest",
            "factors_daily", "risk_free_daily", "risk_free_monthly"} <= set(mart_models)
    assert mart_models["returns_daily"]["meta"]["spec_version"] == "1.0"


def test_jsonld_catalog(synthetic_store):
    tmp, cfg, _ = synthetic_store
    create_raw_views(cfg)
    specs = load_dataset_specs(cfg)
    out = emit_catalog_jsonld(specs, cfg)
    import json
    cat = json.loads(out.read_text())
    assert cat["@type"] == "DataCatalog"
    names = {d["identifier"] for d in cat["dataset"]}
    assert len(names) == 45
    prices = next(d for d in cat["dataset"]
                  if d["identifier"].endswith(":prices"))
    assert prices["version"] == "1.1"
    assert prices["temporalCoverage"].startswith("2")
    vm = {v["name"]: v for v in prices["variableMeasured"]}
    assert vm["ticker"]["propertyID"] == "https://schema.org/tickerSymbol"
    assert vm["close"]["propertyID"].startswith("urn:alpha-engine:")
    rd = next(d for d in cat["dataset"] if d["identifier"].endswith(":returns_daily"))
    assert rd["distribution"][0]["encodingFormat"] == "duckdb"


@pytest.mark.localdata
def test_real_store_matches_contracts():
    assert check_relation_matches_specs() == []


@pytest.mark.localdata
def test_raw_spec_columns_exist_in_views():
    specs = load_dataset_specs()
    from alpha_engine.store import connect_catalog
    con = connect_catalog(ROOT / "data" / "catalog.db")
    try:
        for name, spec in specs.items():
            if spec["layer"] != "raw":
                continue
            cols = {r[1] for r in
                    con.execute(f"PRAGMA table_info('{spec['origin']['view']}')").fetchall()}
            spec_cols = {c["name"] for c in spec["columns"]}
            assert spec_cols <= cols, f"{name}: spec columns missing from view: {spec_cols - cols}"
    finally:
        con.close()
