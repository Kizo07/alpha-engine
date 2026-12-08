"""Build the offline source-parity fixtures (dev tool, run once).

Every payload is DERIVED from the local parquet store (``data/``) or
synthesised -- no network. Vendor formats follow the real files (header
junk, sentinels, ISO vs YYYYMMDD dates, extra sections, 404 years, a 410
endpoint, dash/dot ticker fallback, weekend and next-day bars ...) so the
pure parsers see the same quirks as live. Re-running overwrites
``payloads/``, ``seed/`` and ``scenario.yaml`` (not ``expected/``).

    .venv/bin/python tests/fixtures/sources/_make_fixtures.py
"""
from __future__ import annotations

import io
import json
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
DATA = REPO / "data"
CFG = yaml.safe_load((REPO / "config.yaml").read_text())
FRENCH = CFG["factors"]["french_base_url"].rstrip("/")
UNIVERSE = ["AAPL", "MSFT", "BRK-B", "PG"]   # PG = today's rotation slice


def rd(rel: str) -> pd.DataFrame:
    return pd.read_parquet(DATA / rel)


class Scn:
    def __init__(self, name: str, call: str, source: str | None = None,
                 **extra):
        self.dir = HERE / name
        for sub in ("payloads", "seed"):
            shutil.rmtree(self.dir / sub, ignore_errors=True)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.doc = {"call": call, "source": source, **extra,
                    "routes": []}

    def payload(self, fname: str, content: bytes | str) -> str:
        p = self.dir / "payloads" / fname
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(content.encode() if isinstance(content, str)
                      else content)
        return fname

    def route(self, url: str, fname: str | None = None, status: int = 200,
              method: str = "GET", **kw) -> None:
        r = {"url": url, "status": status}
        if method != "GET":
            r["method"] = method
        if fname:
            r["file"] = fname
        r.update(kw)
        self.doc["routes"].append(r)

    def seed(self, rel: str, df: pd.DataFrame | str, **kw) -> None:
        p = self.dir / "seed" / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(df, str):
            p.write_text(df)
        else:
            df.to_parquet(p, **kw)

    def yf(self, ticker: str, **kw) -> None:
        self.doc.setdefault("yfinance", {})[ticker] = kw

    def save(self) -> None:
        if not self.doc["routes"]:
            del self.doc["routes"]
        (self.dir / "scenario.yaml").write_text(
            yaml.safe_dump(self.doc, sort_keys=False, width=200))


def zipped(inner: str, text: str | bytes) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        info = zipfile.ZipInfo(inner, date_time=(2026, 11, 1, 0, 0, 0))
        zf.writestr(info, text)
    return buf.getvalue()


def universe_seed(s: Scn, tickers=UNIVERSE) -> None:
    uni = rd("meta/universe.parquet")
    s.seed("meta/universe.parquet",
           uni.set_index("ticker").loc[tickers].reset_index())


def yf_raw(df: pd.DataFrame, gains: bool = False) -> pd.DataFrame:
    """Normalised price frame -> a yfinance ``history()`` frame."""
    idx = pd.DatetimeIndex(pd.to_datetime(df.index)).tz_localize(
        "America/New_York")
    out = pd.DataFrame({
        "Open": df["open"].to_numpy(), "High": df["high"].to_numpy(),
        "Low": df["low"].to_numpy(), "Close": df["close"].to_numpy(),
        "Adj Close": df["adj_close"].to_numpy(),
        "Volume": df["volume"].astype("int64").to_numpy(),
        "Dividends": df["dividends"].to_numpy(),
        "Stock Splits": df["splits"].to_numpy()}, index=idx)
    if gains:
        out["Capital Gains"] = 0.0
    out.index.name = "Date"
    return out


def synth_prices(seed: int, n: int = 60, start="2026-08-17",
                 p0=100.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, periods=n)
    close = p0 * np.exp(np.cumsum(rng.normal(0, 0.012, n)))
    df = pd.DataFrame({"open": close * 0.998, "high": close * 1.01,
                       "low": close * 0.99, "close": close,
                       "adj_close": close,
                       "volume": rng.integers(1e5, 5e6, n).astype(float),
                       "dividends": 0.0, "splits": 0.0}, index=idx)
    return df.round(4)


# ------------------------------------------------------------- factors
def make_ff():
    s = Scn("ff", "factors", "ff")
    ff = rd("factors/ff_factors_daily.parquet").tail(15).reset_index(
        drop=True)
    files = {
        "3F": ("F-F_Research_Data_Factors_daily", ["Mkt-RF", "SMB", "HML",
                                                   "RF"],
               ["mkt_rf", "smb", "hml", "rf"], False),
        "5F": ("F-F_Research_Data_5_Factors_2x3_daily",
               ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF"],
               ["mkt_rf", "smb", "hml", "rmw", "cma", "rf"], False),
        "MOM": ("F-F_Momentum_Factor_daily", ["Mom   "], ["mom"], True),
        "ST_REV": ("F-F_ST_Reversal_Factor_daily", ["ST_Rev"], ["st_rev"],
                   False),
        "LT_REV": ("F-F_LT_Reversal_Factor_daily", ["LT_Rev"], ["lt_rev"],
                   False),
    }
    for key, (stem, vendor, ours, iso) in files.items():
        lines = [f"This file was created by CMPT_{key}_RETS_DAILY using "
                 "the 202609 CRSP database.",
                 "Missing data are indicated by -99.99 or -999.", "",
                 "," + ",".join(vendor)]
        for i, r in ff.iterrows():
            d = r["date"].strftime("%Y-%m-%d" if iso else "%Y%m%d")
            vals = [r[c] for c in ours]
            if key == "LT_REV" and i == 3:
                vals = [-99.99]
            lines.append(d + "," + ",".join(f"{v:8.2f}" for v in vals))
        lines += ["", "Copyright 2026 Eugene F. Fama and Kenneth R. French",
                  ""]
        f = s.payload(f"{stem}_CSV.zip",
                      zipped(f"{stem}.CSV", "\r\n".join(lines)))
        s.route(f"{FRENCH}/{stem}_CSV.zip", f)
    s.save()


def make_ust():
    s = Scn("ust", "factors", "ust")
    base = CFG["factors"]["ust_base_url"].rstrip("/")
    u = rd("factors/ust_yields_daily.parquet")
    vend = {"y_1m": "1 Mo", "y_2m": "2 Mo", "y_3m": "3 Mo", "y_4m": "4 Mo",
            "y_6m": "6 Mo", "y_1y": "1 Yr", "y_2y": "2 Yr", "y_3y": "3 Yr",
            "y_5y": "5 Yr", "y_7y": "7 Yr", "y_10y": "10 Yr",
            "y_20y": "20 Yr", "y_30y": "30 Yr"}
    for year, extra in ((2025, False), (2026, True)):
        rows = u[u["date"].dt.year == year].tail(8).iloc[::-1]
        cols = list(vend)
        head = ["Date"] + [f'"{vend[c]}"' for c in cols]
        if extra:
            head.insert(2, '"1.5 Month"')
        lines = [",".join(head)]
        for _, r in rows.iterrows():
            vals = ["" if pd.isna(r[c]) else f"{r[c]:.2f}" for c in cols]
            if extra:
                vals.insert(1, "4.20")
            lines.append(r["date"].strftime("%m/%d/%Y") + "," + ",".join(vals))
        f = s.payload(f"ust_{year}.csv", "\n".join(lines) + "\n")
        s.route(f"{base}/daily-treasury-rates.csv/{year}/all"
                f"?type=daily_treasury_yield_curve&field_tdr_date_value={year}"
                "&page&_format=csv", f)
    s.save()


def make_fred():
    s = Scn("fred", "factors", "fred")
    fr = rd("factors/fred_series.parquet")
    for i, sid in enumerate(CFG["factors"]["fred_series"]):
        if i == 2:
            continue   # 404 -> skipped series
        rows = fr[fr["series"] == sid].tail(10)
        lines = [f"observation_date,{sid}"]
        for j, (_, r) in enumerate(rows.iterrows()):
            v = "" if (j == 4 or pd.isna(r["value"])) else f"{r['value']:g}"
            if j == 6 and i == 0:
                v = "."
            lines.append(f"{r['date']:%Y-%m-%d},{v}")
        f = s.payload(f"{sid}.csv", "\n".join(lines) + "\n")
        s.route(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}", f)
    s.save()


def make_aqr():
    import openpyxl

    s = Scn("aqr", "factors", "aqr")
    aq = rd("factors/aqr_factors_monthly.parquet")
    for key, url in CFG["factors"]["aqr"].items():
        if key == "hml_devil":
            continue   # 404 -> skipped
        rows = aq[aq["factor_id"] == f"{key}_us"].tail(12)
        wb = openpyxl.Workbook()
        ws0 = wb.active
        ws0.title = "Disclosures"
        ws0.append(["AQR Capital Management -- data set disclosures"])
        ws = wb.create_sheet(f"{key.upper()} Factors")
        ws.append([f"{key.upper()} Factors: monthly"])
        ws.append([])
        ws.append(["Source: AQR"])
        ws.append(["DATE", "AUS", "USA", "Global"])
        for j, (_, r) in enumerate(rows.iterrows()):
            d = r["date"].to_pydatetime() if j % 2 else \
                r["date"].strftime("%m/%d/%Y")
            usa = None if j == 5 else float(r["ret"])
            ws.append([d, 0.01, usa, 0.002])
        ws.append(["Note: returns are excess of T-bills", None, "n/a", None])
        buf = io.BytesIO()
        wb.save(buf)
        f = s.payload(f"{key}.xlsx", buf.getvalue())
        s.route(url, f)
    s.save()


def make_jkp():
    s = Scn("jkp", "factors", "jkp")
    jk = rd("factors/jkp_factors_monthly.parquet")
    rows = pd.concat([jk.head(6), jk.tail(6)])
    rows = rows.assign(date=rows["date"].dt.strftime("%Y-%m-%d"))
    f = s.payload("jkp.zip", zipped("[usa]_[all_factors]_[monthly]_[vw].csv",
                                    rows.to_csv(index=False)))
    s.route(CFG["factors"]["jkp_url"], f)
    s.save()


def make_thematic():
    s = Scn("thematic", "factors", "thematic")
    uni = pd.read_csv(DATA / "factors" / "etf_universe.csv")
    for i, t in enumerate(uni["ticker"]):
        if t == "DBO":
            continue   # no history -> skipped
        df = synth_prices(100 + i, n=64, start="2026-08-13")
        if t == "WTAI":
            df.loc[df.index[:5], "adj_close"] = np.nan  # close fallback rows
        f = f"yf_{t}.parquet"
        (s.dir / "payloads").mkdir(parents=True, exist_ok=True)
        yf_raw(df).to_parquet(s.dir / "payloads" / f)
        kw = {"history": f}
        if t != "IRBO":                       # no AUM -> NaN weight
            kw["info"] = {"totalAssets": float(1e8 * (i + 1))}
        s.yf(t, **kw)
    ff = rd("factors/ff_factors_daily.parquet")
    s.seed("factors/ff_factors_daily.parquet",
           ff[ff["date"] >= "2026-05-01"].reset_index(drop=True))
    s.save()


# ------------------------------------------------------------- ext
def make_pit():
    s = Scn("pit_universe", "ext", "pit_universe")
    urls = CFG["ext_data"]["pit_universe"]["history_csv_urls"]
    s.route(urls[0], status=404)
    rows = [("2023-01-03", "AAPL,MSFT,BRK.B,OLD"),
            ("2023-01-20", "AAPL,MSFT,BRK.B,OLD"),
            ("2023-02-01", "AAPL,MSFT,BRK.B,OLD"),
            ("2024-06-03", "AAPL,MSFT,BRK.B,NEW"),
            ("2024-06-17", "AAPL,MSFT,BRK.B,NEW,OLD"),
            ("2025-09-02", "AAPL,MSFT,NEW,OLD"),
            ("2026-06-30", "AAPL,MSFT,NEW,OLD,PG")]
    text = "date,tickers\n" + "".join(f'{d},"{t}"\n' for d, t in rows)
    s.route(urls[1], s.payload("history.csv", text))
    s.save()


SEC_TICKERS = {"0": {"cik_str": 320193, "ticker": "AAPL",
                     "title": "Apple Inc."},
               "1": {"cik_str": 789019, "ticker": "MSFT",
                     "title": "MICROSOFT CORP"},
               "2": {"cik_str": 1067983, "ticker": "BRK-B",
                     "title": "BERKSHIRE HATHAWAY INC"}}

# P5: the EDGAR scenarios follow the live formats recorded 2026-11-17
# (submissions ``recent`` columns incl. ``reportDate``, Form 4
# ``primaryDocument`` = the XSL view ``xslF345X06/form4.xml``, raw ownership
# XML with true/false flags, 13F directory listings and information tables
# in thousands and in dollars); names and numbers are synthetic.


def _fact(end, val, accn, fy, fp, form, filed, start=None):
    d = {"end": end, "val": val, "accn": accn, "fy": fy, "fp": fp,
         "form": form, "filed": filed, "frame": "CY2026Q3I"}
    if start:
        d = {"start": start, **d}
    return d


def make_edgar():
    # universe CIKs (no SEC ticker map needed) + one --symbols ticker
    # outside the universe (map fetched, no CIK there); MSFT cached and
    # current (kept, not fetched); PG cached but stale (re-fetched; its
    # filer answers cik as zero-padded text); BRK-B has no facts (404)
    s = Scn("edgar", "ext", "edgar",
            tickers=["AAPL", "MSFT", "BRK-B", "PG", "ZZZZ"])
    universe_seed(s)
    s.route("https://www.sec.gov/files/company_tickers.json",
            s.payload("company_tickers.json", json.dumps(SEC_TICKERS)))
    facts = {"cik": 320193, "entityName": "Apple Inc.", "facts": {
        "dei": {"EntityCommonStockSharesOutstanding": {
            "label": "Entity Common Stock, Shares Outstanding",
            "units": {"shares": [
                _fact("2026-07-17", 14594180000, "0000320193-26-000020",
                      2026, "Q3", "10-Q", "2026-07-31"),
                _fact("2026-10-23", 14532180000, "0000320193-26-000026",
                      2026, "FY", "10-K", "2026-11-03")]}}},
        "us-gaap": {
            "Revenues": {"label": "Revenues", "units": {"USD": [
                _fact("2026-09-26", 4.21e11, "0000320193-26-000026", 2026,
                      "FY", "10-K", "2026-11-03", start="2025-09-28"),
                _fact("2026-09-26", 4.21e11, "0000320193-26-000026", 2026,
                      "FY", "10-K", "2026-11-03", start="2025-09-28")]}},
            "NetIncomeLoss": {"label": "Net Income", "units": {"USD": [
                _fact("2026-06-27", 2.3e10, "0000320193-26-000020", 2026,
                      "Q3", "10-Q", "2026-07-31", start="2026-03-29")]}},
            "SomethingElse": {"units": {"USD": [_fact(
                "2026-01-01", 1, "x", 2026, "Q1", "10-Q", "2026-02-01")]}}},
        "ffd": {"Fee": {"units": {"USD": [_fact(
            "2026-01-01", 5, "x", 2026, "Q1", "S-8", "2026-02-01")]}}}}}
    s.route("https://data.sec.gov/api/xbrl/companyfacts/CIK0000320193.json",
            s.payload("facts_AAPL.json", json.dumps(facts)))
    facts_pg = {"cik": "0000080424", "entityName": "PROCTER & GAMBLE Co",
                "facts": {"us-gaap": {"Assets": {"units": {"USD": [
                    _fact("2026-09-30", 1.25e11, "0000080424-26-000090",
                          2027, "Q1", "10-Q", "2026-10-24")]}}}}}
    s.route("https://data.sec.gov/api/xbrl/companyfacts/CIK0000080424.json",
            s.payload("facts_PG.json", json.dumps(facts_pg)))
    s.route("https://data.sec.gov/api/xbrl/companyfacts/CIK0001067983.json",
            status=404, text="Not Found")
    old = pd.DataFrame([{
        "ticker": t, "cik": c, "entity": e, "taxonomy": "us-gaap",
        "tag": "Assets", "end": end, "start": None, "val": v, "accn": "a",
        "fy": fy, "fp": "Q1", "form": "10-Q", "filed": filed}
        for t, c, e, end, v, fy, filed in [
            ("MSFT", 789019, "MICROSOFT CORP", "2026-09-30", 6.2e11, 2027,
             "2026-10-29"),
            ("PG", 80424, "PROCTER & GAMBLE Co", "2026-06-30", 1.22e11,
             2026, "2026-08-04")]])
    s.seed("fundamentals/companyfacts.parquet", old)
    s.save()


FORM4_XML = """<?xml version="1.0"?>
<ownershipDocument>

    <schemaVersion>X0609</schemaVersion>

    <documentType>4</documentType>

    <periodOfReport>{date}</periodOfReport>

    <issuer>
        <issuerCik>0000320193</issuerCik>
        <issuerName>Apple Inc.</issuerName>
        <issuerTradingSymbol>AAPL</issuerTradingSymbol>
    </issuer>

    <reportingOwner>
        <reportingOwnerId>
            <rptOwnerCik>0000000001</rptOwnerCik>
            <rptOwnerName>{name}</rptOwnerName>
        </reportingOwnerId>
        <reportingOwnerRelationship>
            <isDirector>{director}</isDirector>
            <isOfficer>{officer}</isOfficer>
            <isTenPercentOwner>false</isTenPercentOwner>
            <isOther>false</isOther>
            <officerTitle>{title}</officerTitle>
        </reportingOwnerRelationship>
    </reportingOwner>

    <aff10b5One>true</aff10b5One>

    <nonDerivativeTable>
        <nonDerivativeTransaction>
            <securityTitle>
                <value>Common Stock</value>
                <footnoteId id="F1"/>
            </securityTitle>
            <transactionDate>
                <value>{date}</value>
            </transactionDate>
            <transactionCoding>
                <transactionFormType>4</transactionFormType>
                <transactionCode>S</transactionCode>
                <equitySwapInvolved>false</equitySwapInvolved>
            </transactionCoding>
            <transactionAmounts>
                <transactionShares>
                    <value>{shares}</value>
                </transactionShares>
                <transactionPricePerShare>
                    <value>{price}</value>
                </transactionPricePerShare>
                <transactionAcquiredDisposedCode>
                    <value>D</value>
                </transactionAcquiredDisposedCode>
            </transactionAmounts>
            <ownershipNature>
                <directOrIndirectOwnership>
                    <value>D</value>
                </directOrIndirectOwnership>
            </ownershipNature>
        </nonDerivativeTransaction>
    </nonDerivativeTable>
</ownershipDocument>
"""

XSL_VIEW = ("<!DOCTYPE html PUBLIC \"-//W3C//DTD HTML 4.01 Transitional//EN\">"
            "<html><head><title>SEC FORM 4</title></head><body>rendered"
            "</body></html>")


def _recent(rows: list[tuple]) -> dict:
    keys = ["accessionNumber", "filingDate", "reportDate", "form",
            "primaryDocument"]
    return {"cik": "0000320193", "name": "Apple Inc.", "filings": {
        "recent": {k: [r[i] for r in rows] for i, k in enumerate(keys)}}}


def make_form4():
    # window = 90 days before the frozen clock (>= 2026-08-19); f3 is
    # already in the file (not fetched again), f_old predates the window,
    # the XSL view of f1 must never be requested (it is HTML)
    s = Scn("form4", "ext", "form4")
    universe_seed(s)
    base = "https://www.sec.gov/Archives/edgar/data/320193"
    sub = _recent([
        ("0001140361-26-043484", "2026-11-12", "2026-11-10", "4",
         "xslF345X06/form4.xml"),
        ("0000320193-26-000026", "2026-11-03", "2026-09-26", "10-K",
         "aapl-20260926.htm"),
        ("0001140361-26-042149", "2026-11-05", "2026-11-03", "4",
         "xslF345X06/form4.xml"),
        ("0001140361-26-041201", "2026-10-29", "2026-10-27", "4",
         "xslF345X06/form4.xml"),
        ("0001140361-26-030001", "2026-08-01", "2026-07-30", "4",
         "xslF345X06/form4.xml")])
    s.route("https://data.sec.gov/submissions/CIK0000320193.json",
            s.payload("sub_AAPL.json", json.dumps(sub)))
    s.route(f"{base}/000114036126043484/form4.xml",
            s.payload("f1.xml", FORM4_XML.format(
                date="2026-11-10", name="Doe Jane", title="SVP, GC",
                director="false", officer="true", shares="2399",
                price="351.36")))
    s.route(f"{base}/000114036126043484/xslF345X06/form4.xml",
            s.payload("f1_xsl.html", XSL_VIEW))
    s.route(f"{base}/000114036126042149/form4.xml",
            s.payload("f2.xml", FORM4_XML.format(
                date="2026-11-03", name="Roe Rick", title="",
                director="1", officer="0", shares="2500", price="")))
    sub_b = _recent([("0001067983-26-000001", "2026-11-14", "2026-09-30",
                      "13F-HR", "xslForm13F_X02/primary_doc.xml")])
    s.route("https://data.sec.gov/submissions/CIK0001067983.json",
            s.payload("sub_BRK.json", json.dumps(sub_b)))
    s.route("https://data.sec.gov/submissions/CIK0000789019.json",
            s.payload("sub_MSFT.json", json.dumps(_recent([]))))
    s.seed("fundamentals/form4_transactions.parquet", pd.DataFrame([{
        "ticker": "AAPL", "insider_name": "Poe Pat", "is_director": False,
        "is_officer": True, "officer_title": "CFO",
        "security_title": "Common Stock", "transaction_date": "2026-10-27",
        "acquired_disposed": "D", "shares": 100.0, "price": 343.36,
        "direct_or_indirect": "D", "period_of_report": "2026-10-27",
        "accession": "000114036126041201", "filing_date": "2026-10-29"}]))
    s.save()


INFOTABLE_NS = "http://www.sec.gov/edgar/document/thirteenf/informationtable"


def _infotable(rows) -> str:
    body = "".join(
        f"  <infoTable>\n    <nameOfIssuer>{n}</nameOfIssuer>\n"
        f"    <titleOfClass>COM</titleOfClass>\n    <cusip>{c}</cusip>\n"
        + (f"    <value>{v:.0f}</value>\n" if v is not None else "")
        + f"    <shrsOrPrnAmt><sshPrnamt>{sh:.0f}</sshPrnamt>"
        f"<sshPrnamtType>{typ}</sshPrnamtType></shrsOrPrnAmt>\n"
        "    <investmentDiscretion>SOLE</investmentDiscretion>\n"
        "  </infoTable>\n" for c, n, v, sh, typ in rows)
    return (f'<?xml version="1.0" ?>\n<informationTable xmlns="{INFOTABLE_NS}"'
            f' xmlns:n1="{INFOTABLE_NS}">\n{body}</informationTable>\n')


def _index(acc: str, info: str, size: int) -> str:
    items = [{"last-modified": "2026-11-16 15:04:09", "name": n,
              "type": "text.gif", "size": sz} for n, sz in [
                  (f"{acc}-index-headers.html", ""), (f"{acc}-index.html", ""),
                  (f"{acc}.txt", ""), (info, str(size)),
                  ("primary_doc.xml", "3666")]]
    return json.dumps({"directory": {"item": items, "name": acc}})


def make_thirteenf():
    # T Rowe-style filer reporting <value> in thousands, a State Street-
    # style one in dollars (implied AAPL price 333.02 either way); the
    # newest filing is an amendment of an old quarter (skipped); Vanguard
    # files 13F-NT only (no information table)
    s = Scn("thirteenf", "ext", "thirteenf", cfg={
        "ext_data.thirteenf.institution_ciks": {
            80255: "TRowePrice", 93751: "StateStreet", 102909: "Vanguard"}})
    sub = _recent([
        ("0000080255-26-000801", "2026-11-17", "2025-03-31", "13F-HR/A",
         "xslForm13F_X02/primary_doc.xml"),
        ("0000080255-26-000736", "2026-11-16", "2026-09-30", "13F-HR",
         "xslForm13F_X02/primary_doc.xml"),
        ("0000080255-26-000700", "2026-11-10", "", "SC 13G/A", "a.htm"),
        ("0000080255-26-000519", "2026-08-14", "2026-06-30", "13F-HR",
         "xslForm13F_X02/primary_doc.xml")])
    s.route("https://data.sec.gov/submissions/CIK0000080255.json",
            s.payload("sub_trp.json", json.dumps(sub)))
    base = "https://www.sec.gov/Archives/edgar/data/80255/000008025526000736"
    info = _infotable([("037833100", "APPLE INC", 52042600, 156274684, "SH"),
                       ("000360206", "AAON INC", 15655, 189160, "SH"),
                       ("88160RAG6", "TESLA INC NOTE", 1200, 1000000, "PRN")])
    s.route(f"{base}/index.json", s.payload(
        "index_trp.json", _index("0000080255-26-000736", "infotable.xml",
                                 len(info))))
    s.route(f"{base}/infotable.xml", s.payload("info_trp.xml", info))
    sub_s = _recent([("0000093751-26-000747", "2026-11-12", "2026-09-30",
                      "13F-HR", "xslForm13F_X02/primary_doc.xml")])
    s.route("https://data.sec.gov/submissions/CIK0000093751.json",
            s.payload("sub_stt.json", json.dumps(sub_s)))
    base = "https://www.sec.gov/Archives/edgar/data/93751/000009375126000747"
    info = _infotable([("037833100", "APPLE INC", 207307374199, 622507478,
                        "SH"),
                       ("594918104", "MICROSOFT CORP", None, 4.1e8, "SH")])
    s.route(f"{base}/index.json", s.payload(
        "index_stt.json", _index("0000093751-26-000747",
                                 "XML_Infotable.xml", len(info))))
    s.route(f"{base}/XML_Infotable.xml", s.payload("info_stt.xml", info))
    sub_v = _recent([("0000102909-26-002727", "2026-11-13", "2026-09-30",
                      "13F-NT", "xslForm13F_X02/primary_doc.xml")])
    s.route("https://data.sec.gov/submissions/CIK0000102909.json",
            s.payload("sub_vg.json", json.dumps(sub_v)))
    s.save()


def make_french_ind():
    s = Scn("french_ind", "ext", "french_ind")
    fi = rd("ext/french_industries_daily.parquet").tail(8).reset_index(
        drop=True)
    names = [f"Ind{j:02d}" for j in range(1, 50)]
    def block(title, scale):
        out = [f"  {title}", "," + ",".join(f"{n:<5}" for n in names)]
        for i, r in fi.iterrows():
            vals = [r[f"ind49_{j:02d}"] * 100 * scale for j in range(1, 50)]
            if i == 2:
                vals[10] = -99.99
            out.append(f"{r['date']:%Y%m%d}," + ",".join(
                "-99.99" if v == -99.99 or pd.isna(v) else f"{v:7.2f}"
                for v in vals))
        return out
    lines = (["This file was created by CMPT_IND_RETS_DAILY using the "
              "202609 CRSP database.", ""]
             + block("Average Value Weighted Returns -- Daily", 1.0)
             + [""] + block("Average Equal Weighted Returns -- Daily", 1.3)
             + [""])
    stem = "49_Industry_Portfolios_daily"
    s.route(f"{FRENCH}/{stem}_CSV.zip", s.payload(
        f"{stem}_CSV.zip", zipped(f"{stem}.CSV", "\r\n".join(lines))))
    s.save()


def make_globalq():
    s = Scn("globalq", "ext", "globalq")
    gq = CFG["ext_data"]["globalq"]
    base = gq["base_url"].rstrip("/")
    g = rd("ext/globalq_factors.parquet")
    d = g[g["frequency"] == "daily"].pivot(
        index="date", columns="factor_id", values="ret").tail(10) * 100
    lines = ["DATE,R_F,R_MKT,R_ME,R_IA,R_ROE,R_EG"]
    for dt, r in d.iterrows():
        lines.append(f"{dt:%Y%m%d},0.016," + ",".join(
            f"{r[c]:.6f}" for c in ("gq_r_mkt", "gq_r_me", "gq_r_ia",
                                    "gq_r_roe", "gq_r_eg")))
    s.route(f"{base}/{gq['daily_template'].format(y=2025)}",
            s.payload("daily_2025.csv", "\n".join(lines) + "\n"))
    m = g[g["frequency"] == "monthly"].pivot(
        index="date", columns="factor_id", values="ret").tail(6) * 100
    lines = ["year,month,R_F,R_MKT,R_ME,R_IA,R_ROE,R_EG"]
    for dt, r in m.iterrows():
        lines.append(f"{dt.year},{dt.month},0.35," + ",".join(
            f"{r[c]:.6f}" for c in ("gq_r_mkt", "gq_r_me", "gq_r_ia",
                                    "gq_r_roe", "gq_r_eg")))
    s.route(f"{base}/{gq['monthly_template'].format(y=2025)}",
            s.payload("monthly_2025.csv", "\n".join(lines) + "\n"))
    s.save()


def make_finra():
    # live API field names (2026: symbolCode, currentShortPositionQuantity,
    # ...); class shares are queried with a dot (BRK.B) and an empty
    # answer is HTTP 204
    s = Scn("finra_si", "ext", "finra_si")
    universe_seed(s)
    url = ("https://api.finra.org/data/group/otcMarket/name/"
           "consolidatedShortInterest")

    def rows(t, n, name):
        return [{"stockSplitFlag": None,
                 "previousShortPositionQuantity": 1000 * (m + n - 1),
                 "averageDailyVolumeQuantity": 50000 + m,
                 "issueName": name,
                 "currentShortPositionQuantity": 1000 * (m + n),
                 "changePreviousNumber": 1000,
                 "accountingYearMonthNumber": int(f"2026{m:02d}15"),
                 "settlementDate": f"2026-{m:02d}-15",
                 "marketClassCode": "NNM", "symbolCode": t,
                 "daysToCoverQuantity": 1.5 + m / 10,
                 "issuerServicesGroupExchangeCode": "R",
                 "revisionFlag": None, "changePercent": 1.0}
                for m in (7, 8, 9, 10)]
    s.route(url, method="POST", body_contains='"AAPL"',
            json=rows("AAPL", 1, "Apple Inc. Common Stock")
            + rows("AAPL", 1, "Apple Inc. Common Stock")[:1])
    s.route(url, method="POST", body_contains='"MSFT"', status=400,
            json={"statusCode": 400, "statusDescription": "Bad Request",
                  "message": "Unable to parse request body."})
    s.route(url, method="POST", body_contains='"BRK.B"', status=204,
            text="")
    s.route(url, method="POST", body_contains='"PG"',
            json=rows("PG", 2, "Procter & Gamble Company (The) Common Stock"))
    s.save()


CFTC_LEGACY_HEADER = (
    '"Market and Exchange Names","As of Date in Form YYMMDD",'
    '"As of Date in Form YYYY-MM-DD","CFTC Contract Market Code",'
    '"CFTC Market Code in Initials","CFTC Region Code","CFTC Commodity Code",'
    '"Open Interest (All)","Noncommercial Positions-Long (All)",'
    '"Noncommercial Positions-Short (All)",'
    '"Noncommercial Positions-Spreading (All)",'
    '"Commercial Positions-Long (All)","Commercial Positions-Short (All)",'
    '" Total Reportable Positions-Long (All)",'
    '"Total Reportable Positions-Short (All)",'
    '"Nonreportable Positions-Long (All)",'
    '"Nonreportable Positions-Short (All)"')
#: verbatim rows of deacot2025.zip/annual.txt (first 17 columns; the live
#: file has 129), plus a row whose date does not parse
CFTC_LEGACY_ROWS = """\
"WHEAT-SRW - CHICAGO BOARD OF TRADE",251230,2025-12-30,001602,CBT ,00,001 ,  488488,  132115,  203106,  151885,  175217,  105241,  459217,  460232,   29271,   28256
"WHEAT-SRW - CHICAGO BOARD OF TRADE",251223,2025-12-23,001602,CBT ,00,001 ,  486727,  134314,  206146,  143753,  178963,  106574,  457030,  456473,   29697,   30254
"E-MINI S&P 500 - CHICAGO MERCANTILE EXCHANGE",251230,2025-12-30,13874A,CME ,00,138 , 1936495,  224927,  319342,   48030, 1399156, 1429066, 1672113, 1796438,  264382,  140057
"E-MINI S&P 500 - CHICAGO MERCANTILE EXCHANGE",251223,2025-12-23,13874A,CME ,00,138 , 1911017,  240524,  322344,   25382, 1379290, 1429910, 1645196, 1777636,  265821,  133381
"BAD ROW",x,not-a-date,000000,X ,00,000 ,1,1,1,1,1,1,1,1,1,1
"""


def make_cftc():
    # the legacy futures-only report (deacot<year>.zip -> annual.txt, the
    # only one with (non)commercial long/short); an older year as a CSV
    # export with Socrata-style names; every other year 404 (not published)
    s = Scn("cftc", "ext", "cftc")
    text = CFTC_LEGACY_HEADER + "\n" + CFTC_LEGACY_ROWS
    s.route("https://www.cftc.gov/files/dea/history/deacot2025.zip",
            s.payload("2025.zip", zipped("annual.txt", text)))
    cols = ["Market_and_Exchange_Names", "As_of_Date_In_Form_YYMMDD",
            "Report_Date_as_YYYY-MM-DD", "CFTC_Contract_Market_Code",
            "Open_Interest_All", "NonComm_Positions_Long_All",
            "NonComm_Positions_Short_All", "Comm_Positions_Long_All",
            "Comm_Positions_Short_All"]
    recs = [["CRUDE OIL, LIGHT SWEET - NEW YORK MERCANTILE EXCHANGE",
             d[2:].replace("-", ""), d, "067651", 1000 + i, 10 + i, 20 + i,
             30 + i, 40 + i]
            for i, d in enumerate(["2024-09-03", "2024-09-10"])]
    s.route("https://www.cftc.gov/files/dea/history/deacot2024.zip",
            s.payload("2024.zip", zipped(
                "annual.csv", pd.DataFrame(recs, columns=cols)
                .to_csv(index=False))))
    s.save()


def _to_xls(xlsx: bytes, name: str) -> bytes:
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / f"{name}.xlsx"
        src.write_bytes(xlsx)
        subprocess.run(["soffice", "--headless", "--convert-to", "xls",
                        "--outdir", td, str(src)], check=True,
                       capture_output=True, timeout=180)
        return (Path(td) / f"{name}.xls").read_bytes()


def make_macro():
    import openpyxl

    s = Scn("macro_sentiment", "ext", "macro_sentiment")
    ms = rd("ext/macro_sentiment.parquet")
    epu = ms[ms["series"] == "epu_us_monthly"].tail(8)
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["Year", "Month", "News_Based_Policy_Uncert_Index"])
    for r in epu.itertuples():
        ws.append([r.date.year, r.date.month, float(r.value)])
    ws.append(["Source: Baker, Bloom and Davis", None, None])
    buf = io.BytesIO()
    wb.save(buf)
    s.route("https://www.policyuncertainty.com/media/"
            "US_Policy_Uncertainty_Data.xlsx", s.payload("epu.xlsx",
                                                         buf.getvalue()))
    gpr = ms[ms["series"] == "gpr_monthly"].tail(8)
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["month", "GPR", "GPRT", "GPRA"])
    for r in gpr.itertuples():
        ws.append([r.date.to_pydatetime(), float(r.value), 1.0, 2.0])
    buf = io.BytesIO()
    wb.save(buf)
    s.route("https://www.matteoiacoviello.com/gpr_files/data_gpr_export.xls",
            s.payload("gpr.xls", _to_xls(buf.getvalue(), "gpr")))
    sh = ms[ms["series"] == "shiller_sp500_level"].tail(12)
    cape = ms[ms["series"] == "shiller_cape"].set_index("date")["value"]
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Data"
    for i in range(7):
        ws.append([f"header junk line {i}"])
    ws.append(["Date", "P", "D", "E", "CPI", "Fraction", "Rate GS10",
               "Real Price", "CAPE"])
    for r in sh.itertuples():
        ws.append([float(f"{r.date.year}.{r.date.month:02d}"), float(r.value),
                   70.0, 200.0, 310.0, 2023.5, 4.1, float(r.value),
                   float(cape.get(r.date, np.nan))
                   if not pd.isna(cape.get(r.date, np.nan)) else None])
    ws2 = wb.create_sheet("Notes")
    ws2.append(["notes"])
    buf = io.BytesIO()
    wb.save(buf)
    s.route("http://www.econ.yale.edu/~shiller/data/ie_data.xls",
            s.payload("ie_data.xls", _to_xls(buf.getvalue(), "ie_data")))
    s.save()


def make_fomc():
    s = Scn("fomc", "ext", "fomc")
    cal = """<html><body>
<a href="/newsevents/pressreleases/monetary20260729a.htm">Statement</a>
<a href="/monetarypolicy/files/fomcminutes20260729.pdf">PDF</a>
<a href="/newsevents/pressreleases/monetary20260617a.htm">Statement</a>
<a href="/newsevents/pressreleases/fomcminutes20260617.htm">Minutes</a>
<a href="/newsevents/pressreleases/monetary20260617a.htm">dup</a>
<a href="/other/page.htm">x</a>
</body></html>"""
    s.route("https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm",
            s.payload("cal.html", cal))
    hist = """<html><body>
<a href="/monetarypolicy/files/FOMC20200129meeting.pdf">Transcript</a>
<a href="/newsevents/pressreleases/monetary20200129a.htm">Statement</a>
<a href="/monetarypolicy/files/fomcminutes20200129.pdf">Minutes</a>
</body></html>"""
    s.route("https://www.federalreserve.gov/monetarypolicy/"
            "fomc_historical_year.htm?year=2020", s.payload("2020.html", hist))
    s.save()


def make_pageviews():
    # company names -> articles via the MediaWiki API (one batch; redirect
    # followed, one title missing), then per-article monthly views from
    # 20150701 to the last complete month before the frozen clock;
    # Microsoft's article answers 404 (no views)
    s = Scn("pageviews", "ext", "pageviews")
    universe_seed(s)
    from urllib.parse import urlencode
    uni = rd("meta/universe.parquet").set_index("ticker").loc[UNIVERSE]
    import importlib
    sys.path.insert(0, str(REPO / "src"))
    wiki_title = importlib.import_module(
        "alpha_engine.extdata.sources_market").wiki_title
    titles = sorted({wiki_title(n) for n in uni["name"]})
    q = {"action": "query", "format": "json", "formatversion": "2",
         "redirects": "1", "titles": "|".join(titles)}
    t_apple, t_ms, t_brk, t_pg = (wiki_title(uni.loc[t, "name"])
                                  for t in UNIVERSE)
    answer = {"batchcomplete": True, "query": {
        "redirects": [{"from": t_brk, "to": "Berkshire Hathaway Inc."}],
        "pages": [{"pageid": 856, "ns": 0, "title": t_apple},
                  {"pageid": 19001, "ns": 0, "title": t_ms},
                  {"pageid": 4560, "ns": 0, "title": "Berkshire Hathaway Inc."},
                  {"ns": 0, "title": t_pg, "missing": True}]}}
    s.route("https://en.wikipedia.org/w/api.php?" + urlencode(q),
            json=answer)
    base = ("https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/"
            "en.wikipedia/all-access/user/{a}/monthly/20150701/20261031")

    def items(article, k):
        return {"items": [{"project": "en.wikipedia", "article": article,
                           "granularity": "monthly",
                           "timestamp": f"2026{m:02d}0100",
                           "access": "all-access", "agent": "user",
                           "views": k * m} for m in range(1, 11)]}
    from urllib.parse import quote
    s.route(base.format(a=quote(t_apple.replace(" ", "_"), safe="")),
            json=items("Apple_Inc.", 1000))
    s.route(base.format(a=quote("Berkshire_Hathaway_Inc.", safe="")),
            json=items("Berkshire_Hathaway_Inc.", 300))
    s.route(base.format(a=quote(t_ms.replace(" ", "_"), safe="")),
            status=404, json={"title": "Not found."})
    s.save()


def make_universe():
    s = Scn("universe", "universe", None)
    uni = rd("meta/universe.parquet").head(6)
    rows = "".join(
        f"<tr><td>{r.ticker.replace('-', '.')}</td><td>{r.name}</td>"
        f"<td>{r.gics_sector}</td><td>Sub {i}</td>"
        f"<td>{r.headquarters_location}</td><td>{r.date_added}</td>"
        f"<td>{r.cik:010d}</td><td>{r.founded}</td></tr>"
        for i, r in enumerate(uni.itertuples()))
    rows += ("<tr><td>BRK.B</td><td>Berkshire Hathaway</td><td>Financials"
             "</td><td>Multi</td><td>Omaha</td><td>2010-02-16</td>"
             "<td>0001067983</td><td>1839</td></tr>")
    html = ("<html><body><table class='wikitable' id='constituents'><tr>"
            "<th>Symbol</th><th>Security</th><th>GICS Sector</th>"
            "<th>GICS Sub-Industry</th><th>Headquarters Location</th>"
            "<th>Date added</th><th>CIK</th><th>Founded</th></tr>"
            f"{rows}</table><table><tr><th>Date</th><th>Added</th></tr>"
            "<tr><td>x</td><td>y</td></tr></table></body></html>")
    s.route(CFG["universe"]["sp500_url"], s.payload("sp500.html", html))
    s.save()


if __name__ == "__main__":
    makers = [v for k, v in sorted(globals().items())
              if k.startswith("make_") and callable(v)]
    only = set(sys.argv[1:])
    for fn in makers:
        if only and fn.__name__[5:] not in only:
            continue
        fn()
        print("ok", fn.__name__)
