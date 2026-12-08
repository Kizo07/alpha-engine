import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alpha_engine.extdata.core import (
    parse_cboe_history_csv, parse_edgar_companyfacts, parse_form4_xml,
    parse_french_industries_csv, parse_globalq_csv,
    parse_wayback_constituents)
from alpha_engine.extdata.universe_pit import (
    load_membership_as_of, membership_intervals, monthly_panel,
    parse_historical_components_csv)

CBOE_CSV = """\
Date,VIX Close,VIX High,VIX Low
01/03/2022,22.50,24.10,21.90
01/04/2022,23.11,24.55,22.70
"""

FRENCH_IND = """\
  3 Industry Portfolios (junk header)
,CndrMat ,Durbl ,Manuf
20240102,    1.10,    0.52,   -0.31
20240103,   -0.44,    0.13,    0.27
20240104,   -99.99,   0.05,   -0.12
"""

GLOBALQ_CSV = """\
date,R_MKT-R_F,R_F-R_F,ME,IA,ROE
2024-01-02,0.51,0.02,0.33,0.11,-0.07
2024-01-03,-0.62,0.02,0.14,0.09,0.21
"""

FORM4_XML = """\
<?xml version="1.0"?>
<ownershipDocument>
  <schemaVersion>X0306</schemaVersion>
  <periodOfReport>2024-03-05</periodOfReport>
  <reportingOwner>
    <reportingOwnerId><rptOwnerName>DOE JANE</rptOwnerName></reportingOwnerId>
    <reportingOwnerRelationship>
      <isDirector>0</isDirector>
      <isOfficer>1</isOfficer>
      <officerTitle>COO</officerTitle>
    </reportingOwnerRelationship>
  </reportingOwner>
  <nonDerivativeTable>
    <nonDerivativeTransaction>
      <securityTitle><value>Common Stock</value></securityTitle>
      <transactionDate><value>2024-03-01</value></transactionDate>
      <transactionAmounts>
        <transactionShares><value>1500</value></transactionShares>
        <transactionPricePerShare><value>180.25</value></transactionPricePerShare>
        <transactionAcquiredDisposedCode><value>A</value></transactionAcquiredDisposedCode>
      </transactionAmounts>
      <ownershipNature><directOrIndirectOwnership><value>D</value></directOrIndirectOwnership></ownershipNature>
    </nonDerivativeTransaction>
  </nonDerivativeTable>
</ownershipDocument>
"""

WAYBACK_HTML = """\
<html><body>
<table class="wikitable">
<thead><tr><th>Symbol</th><th>Security</th></tr></thead>
<tbody>
<tr><td>AAPL</td><td>Apple</td></tr>
<tr><td>MSFT</td><td>Microsoft</td></tr>
<tr><td>JUNK_NOT_A_TICKER_TOO_LONG_XX</td><td>x</td></tr>
</tbody></table>
</body></html>
"""


def test_parse_cboe_history_csv():
    df = parse_cboe_history_csv(CBOE_CSV, "VIX")
    assert list(df.columns) == ["series", "date", "value"]
    assert len(df) == 2
    assert df["series"].eq("VIX").all()
    assert df["date"].iloc[0] == pd.Timestamp("2022-01-03")
    assert df["value"].iloc[0] == pytest.approx(22.50)


def test_parse_cboe_missing_close_raises():
    with pytest.raises(ValueError):
        parse_cboe_history_csv("a,b\n1,2\n", "VIX")


def test_parse_french_industries_decimal_and_sentinels():
    df = parse_french_industries_csv(FRENCH_IND, 3)
    assert [c for c in df.columns if c != "date"] == \
        ["ind_01", "ind_02", "ind_03"]
    # percent -> decimal
    assert df["ind_01"].iloc[0] == pytest.approx(0.011)
    # -99.99 sentinel -> NaN
    assert np.isnan(df["ind_01"].iloc[2])
    assert df["ind_03"].iloc[0] == pytest.approx(-0.0031)


def test_parse_globalq_long_decimal_skip_rf():
    df = parse_globalq_csv(GLOBALQ_CSV, 2024)
    ids = set(df["factor_id"])
    assert "gq_r_mkt_r_f" in ids and "gq_me" in ids
    assert "gq_r_f_r_f" not in ids  # literal rf dup column dropped
    row = df[(df.factor_id == "gq_me") & (df.date == pd.Timestamp("2024-01-02"))]
    assert row["ret"].iloc[0] == pytest.approx(0.0033)


def test_parse_edgar_companyfacts_filters_tags():
    obj = {"cik": 320193, "entityName": "APPLE INC", "facts": {
        "us-gaap": {"NetIncomeLoss": {"units": {"USD": [
            {"end": "2024-03-31", "val": 23636, "accn": "0000320193-24-000006",
             "fy": 2024, "fp": "Q2", "form": "10-Q", "filed": "2024-05-03"}]}},
            "SomeOtherTag": {"units": {"USD": [
                {"end": "2024-03-31", "val": 1, "form": "10-Q"}]}},
        },
        "dei": {"EntityCommonStockSharesOutstanding": {"units": {"shares": [
            {"end": "2024-01-18", "val": 15550061000, "form": "10-Q",
             "filed": "2024-02-02"}]}}}}}
    keep = {"us-gaap": ["NetIncomeLoss"],
            "dei": ["EntityCommonStockSharesOutstanding"]}
    df = parse_edgar_companyfacts(obj, "AAPL", keep)
    assert set(df["tag"]) == {"NetIncomeLoss",
                              "EntityCommonStockSharesOutstanding"}
    assert df["ticker"].eq("AAPL").all()
    ni = df[df.tag == "NetIncomeLoss"].iloc[0]
    assert ni["val"] == 23636 and ni["cik"] == 320193


def test_parse_form4_xml():
    df = parse_form4_xml(FORM4_XML, "AAPL")
    assert len(df) == 1
    r = df.iloc[0]
    assert r["insider_name"] == "DOE JANE"
    assert bool(r["is_officer"]) and not bool(r["is_director"])
    assert r["officer_title"] == "COO"
    assert r["shares"] == pytest.approx(1500.0)
    assert r["price"] == pytest.approx(180.25)
    assert r["acquired_disposed"] == "A"
    assert r["period_of_report"] == "2024-03-05"


def test_parse_wayback_constituents_filters_junk():
    df = parse_wayback_constituents(WAYBACK_HTML, "20240501000000")
    assert set(df["ticker"]) == {"AAPL", "MSFT"}
    assert df["snapshot_date"].iloc[0] == pd.Timestamp("2024-05-01")


def test_membership_intervals_gap_splits():
    long_df = pd.DataFrame({
        "snapshot_date": pd.to_datetime(
            ["2020-01-01", "2020-02-01", "2022-06-01", "2020-01-01"]),
        "ticker": ["AAPL", "AAPL", "AAPL", "ZZZ"]})
    ivl = membership_intervals(long_df)
    aapl = ivl[ivl.ticker == "AAPL"].sort_values("start")
    assert len(aapl) == 2
    assert aapl["start"].iloc[0] == pd.Timestamp("2020-01-01")
    assert aapl["end"].iloc[0] == pd.Timestamp("2020-02-01")
    assert aapl["start"].iloc[1] == pd.Timestamp("2022-06-01")


HIST_CSV = """\
date,tickers
2020-01-02,"AAPL,MSFT,BRK.B"
2020-01-03,"AAPL,MSFT,BRK.B"
2020-02-03,"AAPL,MSFT"
"""


def test_parse_historical_components_csv():
    daily = parse_historical_components_csv(HIST_CSV)
    assert set(daily.columns) == {"observation_date", "ticker"}
    # BRK.B normalized to Yahoo style, matching universe.fetch_sp500
    assert "BRK-B" in set(daily["ticker"])
    assert "BRK.B" not in set(daily["ticker"])
    jan2 = set(daily[daily.observation_date == "2020-01-02"]["ticker"])
    assert jan2 == {"AAPL", "MSFT", "BRK-B"}
    feb3 = set(daily[daily.observation_date == "2020-02-03"]["ticker"])
    assert feb3 == {"AAPL", "MSFT"}


def test_monthly_panel_downsamples_to_first_obs():
    daily = parse_historical_components_csv(HIST_CSV)
    panel = monthly_panel(daily)
    assert set(panel.columns) == {"snapshot_date", "ticker"}
    assert set(panel["snapshot_date"]) == {
        pd.Timestamp("2020-01-01"), pd.Timestamp("2020-02-01")}
    jan = set(panel[panel.snapshot_date == "2020-01-01"]["ticker"])
    assert jan == {"AAPL", "MSFT", "BRK-B"}


def test_load_membership_as_of_pit(tmp_path, monkeypatch):
    import alpha_engine.extdata.universe_pit as pit
    ivl = pd.DataFrame({
        "ticker": ["AAPL", "ENRON"],
        "start": pd.to_datetime(["2000-01-01", "2000-01-01"]),
        "end": pd.to_datetime(["2020-12-31", "2001-11-30"])})
    (tmp_path / "meta").mkdir()
    ivl.to_parquet(tmp_path / "meta" / "sp500_membership_intervals.parquet")
    monkeypatch.setattr(pit, "meta_read_dir", lambda cfg=None: tmp_path / "meta")
    assert load_membership_as_of(None, "2001-06-01") == ["AAPL", "ENRON"]
    # ENRON removed after 2001-11-30 -> excluded; no survivorship bias
    assert load_membership_as_of(None, "2002-06-01") == ["AAPL"]
    assert load_membership_as_of(None, "1999-01-01") == []
