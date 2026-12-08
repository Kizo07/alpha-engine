import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alpha_engine.factors_ingest import (parse_aqr_sheet, parse_fred_csv,
                                         parse_french_csv, parse_jkp_csv,
                                         parse_ust_csv)

FRENCH_3F = """\
  Fama/French Daily Research Factors (junk)
,,Mkt-RF,SMB,HML,RF
19260701,    0.09,   -0.25,   -0.27,    0.01
19260702,    0.79,   -0.28,    0.26,    0.01
19260703,   -0.62,    0.11,    0.05,    0.01
19260706,   -0.29,   -0.08,   -0.05,    0.01
  Copyright 2026 Kenneth French
"""

FRENCH_MOM = """\
  Momentum Factor (junk)
,Mom
19261113,    0.28
19261114,   -0.24
"""


def test_parse_french_daily():
    df = parse_french_csv(FRENCH_3F,
                          {"Mkt-RF": "mkt_rf", "SMB": "smb",
                           "HML": "hml", "RF": "rf"})
    assert list(df.columns) == ["date", "mkt_rf", "smb", "hml", "rf"]
    assert len(df) == 4
    assert df["date"].iloc[0] == pd.Timestamp("1926-07-01")
    assert df["mkt_rf"].iloc[0] == pytest.approx(0.09)  # pct preserved
    assert df["rf"].iloc[0] == pytest.approx(0.01)


def test_parse_french_momentum_padded_header():
    df = parse_french_csv(FRENCH_MOM, {"Mom": "mom"})
    assert len(df) == 2
    assert df["mom"].iloc[0] == pytest.approx(0.28)


def test_parse_french_sentinels():
    text = FRENCH_3F.replace("    0.01\n19260703", " -99.99\n19260703")
    df = parse_french_csv(text, {"Mkt-RF": "mkt_rf", "SMB": "smb",
                                 "HML": "hml", "RF": "rf"})
    assert pd.isna(df["rf"].iloc[1])
    assert not df["mkt_rf"].isna().any()


UST = """\
"Date","1 Mo","2 Mo","3 Mo","1 Yr","10 Yr"
"04/01/2024","5.22","5.23","","5.20","4.32"
"04/02/2024","5.21","5.22","5.23","5.21","4.30"
"""


def test_parse_ust():
    df = parse_ust_csv(UST)
    assert df["date"].iloc[0] == pd.Timestamp("2024-04-01")
    assert df["y_1m"].iloc[0] == pytest.approx(5.22)
    assert "y_3m" in df.columns and pd.isna(df["y_3m"].iloc[0])
    for absent in ("y_4m", "y_30y"):
        assert absent in df.columns and df[absent].isna().all()


FRED = "observation_date,DGS10\n2024-04-01,4.32\n2024-04-02,.\n2024-04-03,4.35\n"


def test_parse_fred_missing_dots():
    df = parse_fred_csv(FRED, "DGS10")
    assert len(df) == 3
    assert pd.isna(df["value"].iloc[1])
    assert df["series"].iloc[0] == "DGS10"


JKP = ("location,name,freq,weighting,n_factors,date,ret\n"
       "usa,value,monthly,vw,1,1926-12-31,0.0376922559\n"
       "usa,value,monthly,vw,3,1927-01-31,-0.0008288159\n")


def test_parse_jkp_verbatim():
    df = parse_jkp_csv(JKP)
    assert list(df.columns) == ["location", "name", "freq", "weighting",
                                "n_factors", "date", "ret"]
    assert df["ret"].iloc[0] == pytest.approx(0.0376922559)


def _fake_aqr_xlsx() -> bytes:
    import io
    import openpyxl
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "QMJ Factors"
    ws.append(["AQR Capital Management, LLC - Quality Minus Junk"])
    ws.append([None])
    ws.append(["DATE", "AUS", "USA", "GLOBAL"])
    ws.append(["07/31/1957", None, 0.0123, 0.0045])
    ws.append(["08/31/1957", None, -0.0071, 0.0021])
    ws.append(["bogus row", None, "n/a", None])
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def test_parse_aqr_usa_only():
    df = parse_aqr_sheet(_fake_aqr_xlsx(), "qmj_us")
    assert list(df.columns) == ["factor_id", "date", "ret"]
    assert len(df) == 2  # GLOBAL/AUS excluded, bogus row skipped
    assert df["date"].iloc[0] == pd.Timestamp("1957-07-31")
    assert df["ret"].iloc[0] == pytest.approx(0.0123)
    assert (df["factor_id"] == "qmj_us").all()
