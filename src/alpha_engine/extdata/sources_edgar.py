"""SEC EDGAR sources: XBRL company facts, shares outstanding (dei), Form 4
insider transactions, 13F institutional holdings.

SEC fair-use: declared UA with contact, <=10 req/s (0.15s spacing),
parse-and-drop raw JSON/XML (only curated parquet persisted; raw answers
go to the landing zone). Fetch policy lives in ``sources/{edgar,form4,
thirteenf}.yaml``; these builders walk the multi-stage EDGAR APIs through
the engine context (``ctx.get_*``).
"""

from __future__ import annotations

import contextlib
import io
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .core import parse_edgar_companyfacts, parse_form4_xml

logger = logging.getLogger(__name__)

DEFAULT_GAAP_TAGS = [
    "Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax",
    "NetIncomeLoss", "StockholdersEquity", "Assets", "Liabilities",
    "OperatingIncomeLoss", "EarningsPerShareDiluted",
    "CashAndCashEquivalentsAtCarryingValue",
    "DepreciationDepletionAndAmortization",
    "ResearchAndDevelopmentExpense", "CostOfGoodsAndServicesSold",
    "GrossProfit", "LongTermDebtNoncurrent", "Goodwill",
]
DEI_TAGS = ["EntityCommonStockSharesOutstanding"]

# Seed list of large institutional 13F-HR filers (CIK, verified against
# EDGAR 2026-11); extend via config ext_data.thirteenf.institution_ciks.
# BlackRock files as BlackRock, Inc. (2012383) since the 2024 reorganisation
# (the old 1364742 is now "BlackRock Finance", last 13F 2024-06-30);
# Vanguard (102909) files 13F-NT notices since 2026 (holdings reported by
# its advisers), so it has no information table to read.
DEFAULT_INSTITUTIONS = {
    2012383: "BlackRock", 93751: "State Street",
    80255: "T Rowe Price", 315066: "FMR (Fidelity)",
}


def ticker_cik_map(ctx) -> dict[str, int]:
    """Official SEC ticker->CIK mapping."""
    obj = json.loads(ctx.get_bytes(
        "https://www.sec.gov/files/company_tickers.json", endpoint="tickers"))
    out: dict[str, int] = {}
    for v in obj.values():
        out[str(v["ticker"]).upper()] = int(v["cik_str"])
    return out


def universe_ciks(ctx) -> tuple[list[str], dict[str, int]]:
    """Tickers to walk (``--symbols`` or the universe) and their CIKs.

    The universe snapshot carries each constituent's CIK (S&P list); the
    SEC ticker map (~1 MB) is only fetched for tickers it lacks. The walk
    used to default to EVERY SEC registrant (~10k tickers, mostly OTC
    foreign issuers without XBRL facts): a weekly run spent its budget on
    404s before reaching an index constituent."""
    from ..fetch.pipeline import universe_tickers
    from ..universe import load_universe

    want = universe_tickers(ctx, upper=True)
    ciks: dict[str, int] = {}
    try:
        uni = load_universe(ctx.cfg)
        if "cik" in uni.columns:
            for t, c in zip(uni["ticker"].str.upper(), uni["cik"]):
                with contextlib.suppress(TypeError, ValueError):
                    if pd.notna(c) and int(c) > 0:
                        ciks[t] = int(c)
    except FileNotFoundError:
        pass
    if any(t not in ciks for t in want):
        sec = ticker_cik_map(ctx)
        for t in want:
            if t not in ciks and t in sec:
                ciks[t] = sec[t]
    return want, ciks


def raw_form4_path(doc: str) -> str:
    """``primaryDocument`` of a Form 4 -> the raw XML inside the filing.
    EDGAR lists the XSL-rendered view (``xslF345X06/form4.xml``), which
    is HTML; the ownership XML is the same file name at the root."""
    doc = str(doc)
    head, _, tail = doc.rpartition("/")
    return tail if head.lower().startswith("xsl") else doc


SCHEMAS = {
    "companyfacts": ["ticker", "cik", "entity", "taxonomy", "tag", "end",
                     "start", "val", "accn", "fy", "fp", "form", "filed"],
    "form4": ["ticker", "insider_name", "is_director", "is_officer",
              "officer_title", "security_title", "transaction_date",
              "acquired_disposed", "shares", "price", "direct_or_indirect",
              "period_of_report"],
    "thirteenf": ["institution_cik", "institution_name", "period_of_report",
                  "cusip", "name_of_issuer", "shares", "value_usd"],
}


def build_companyfacts(ctx) -> pd.DataFrame:
    """Per-CIK companyfacts -> long curated frame (selected tags only).

    Incremental: a cached ticker keeps its rows until its newest
    ``filed`` is ``refresh_after_days`` old -- by then its next 10-Q/10-K
    is due, so it is fetched again (weekly until the filing lands); a
    failed or empty re-fetch keeps the cached rows."""
    tags_cfg = ctx.setting("gaap_tags") or DEFAULT_GAAP_TAGS
    keep_tags = {"us-gaap": list(tags_cfg), "dei": DEI_TAGS}
    refresh_days = int(ctx.setting("refresh_after_days", 80))
    out_path = ctx.out_path()
    want, cik_map = universe_ciks(ctx)
    existing = pd.DataFrame()
    if out_path.exists():
        try:
            old = pd.read_parquet(out_path)
            if not old.empty:
                existing = old[old["ticker"].isin(want)]
        except Exception:  # noqa: BLE001 - corrupt cache tolerated
            pass
    have: set[str] = set()
    if not existing.empty:
        last = pd.to_datetime(existing["filed"], errors="coerce") \
            .groupby(existing["ticker"]).max()
        cutoff = pd.Timestamp(datetime.now(timezone.utc).date()) - \
            pd.Timedelta(days=refresh_days)
        have = set(last[last >= cutoff].index)
    todo = [t for t in want if t not in have]
    logger.info("edgar companyfacts: %d current, %d to fetch",
                len(have), len(todo))
    fresh: dict[str, pd.DataFrame] = {}
    missing = []
    for i, t in enumerate(todo):
        cik = cik_map.get(t)
        if not cik:
            missing.append(t)
            continue
        url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
        try:
            raw = ctx.get_bytes(url, endpoint="companyfacts")
            if raw is None:            # 404: no XBRL facts for this CIK
                missing.append(t)
                ctx.item(True)
                continue
            got = parse_edgar_companyfacts(json.loads(raw), t, keep_tags)
            if not got.empty:
                fresh[t] = got
            ctx.item(True)
        except Exception as e:  # noqa: BLE001 - per-ticker tolerance
            ctx.item(False)
            logger.warning("companyfacts %s failed: %s", t, e)
        if (i + 1) % 50 == 0:
            logger.info("companyfacts progress %d/%d", i + 1, len(todo))
    frames = list(fresh.values())
    if not existing.empty:
        frames.insert(0, existing[~existing["ticker"].isin(list(fresh))])
    if missing:
        logger.info("companyfacts: no CIK / facts for %s", ", ".join(missing))
    frames = [f for f in frames if not f.empty]
    if not frames:
        raise RuntimeError("edgar companyfacts: nothing fetched")
    df = pd.concat(frames, ignore_index=True)
    # SEC answers cik as int or zero-padded text depending on the filer
    df["cik"] = pd.to_numeric(df["cik"], errors="coerce").astype("Int64")
    df["fy"] = pd.to_numeric(df["fy"], errors="coerce").astype("Int64")
    df["val"] = pd.to_numeric(df["val"], errors="coerce").astype("float64")
    return (df.dropna(subset=["end"])
              .drop_duplicates(
                subset=["ticker", "taxonomy", "tag", "end", "start",
                        "val", "form"])
              .sort_values(["ticker", "tag", "end"])
              .reset_index(drop=True))


def build_form4(ctx) -> pd.DataFrame:
    """Form 4 insider transactions per issuer, from the EDGAR submissions
    index: filings of the last ``lookback_days`` (at most ``max_filings``
    per issuer). Incremental by accession: filings already in the file
    are not fetched again; their rows are kept."""
    max_filings = int(ctx.setting("max_filings", 400))
    lookback = int(ctx.setting("lookback_days", 90))
    since = str((pd.Timestamp(datetime.now(timezone.utc).date())
                 - pd.Timedelta(days=lookback)).date())
    schema_cols = SCHEMAS["form4"]
    cols = ["accession", "filing_date"]
    want, cik_map = universe_ciks(ctx)
    out_path = ctx.out_path()
    frames: list[pd.DataFrame] = []
    seen: set[str] = set()
    if out_path.exists():
        try:
            old = pd.read_parquet(out_path)
            old = old[old["ticker"].isin(want)]
            if not old.empty and "accession" in old.columns:
                frames.append(old)
                seen = set(old["accession"].astype(str))
        except Exception:  # noqa: BLE001 - corrupt cache tolerated
            pass
    new_docs = bad_docs = 0
    for i, t in enumerate(want):
        cik = cik_map.get(t)
        if not cik:
            continue
        if ctx.run.stop("submissions"):
            break
        try:
            sub = json.loads(ctx.get_bytes(
                f"https://data.sec.gov/submissions/CIK{cik:010d}.json",
                endpoint="submissions"))
            rec = sub.get("filings", {}).get("recent", {})
            n = 0
            for form, accn, doc, fdate in zip(
                    rec.get("form", []), rec.get("accessionNumber", []),
                    rec.get("primaryDocument", []),
                    rec.get("filingDate", [])):
                if form != "4" or not accn or str(fdate) < since:
                    continue
                if n >= max_filings:
                    break
                doc = raw_form4_path(doc)
                if not doc.endswith(".xml"):
                    continue
                acc = accn.replace("-", "")
                n += 1
                if acc in seen:
                    continue
                xml_url = (f"https://www.sec.gov/Archives/edgar/data/"
                           f"{cik}/{acc}/{doc}")
                try:
                    raw = ctx.get_bytes(xml_url, endpoint="archives")
                    rows = parse_form4_xml(raw.decode("utf-8", "replace"), t)
                    rows["accession"] = acc
                    rows["filing_date"] = fdate
                    frames.append(rows)
                    seen.add(acc)
                    new_docs += 1
                except Exception as e:  # noqa: BLE001
                    bad_docs += 1
                    logger.debug("form4 doc %s failed: %s", acc, e)
            ctx.item(True)
        except Exception as e:  # noqa: BLE001 - per-ticker tolerance
            ctx.item(False)
            logger.warning("form4 %s failed: %s", t, e)
        if (i + 1) % 50 == 0:
            logger.info("form4 progress %d/%d", i + 1, len(want))
    logger.info("form4: %d new filings parsed, %d unreadable", new_docs,
                bad_docs)
    if not frames:
        raise RuntimeError("form4: nothing fetched")
    df = pd.concat(frames, ignore_index=True)
    return (df.drop_duplicates(subset=["ticker", "accession",
                                       "insider_name",
                                       "transaction_date", "shares"])
              .sort_values(["ticker", "filing_date"])
              .reset_index(drop=True)[schema_cols + cols])


def parse_infotable(xml_text: str) -> pd.DataFrame:
    """13F information table XML -> cusip, name, shares, value (USD).

    ``<value>`` is in dollars since 2023-01-03 but some filers still
    report thousands; a table whose median implied price (value / shares
    of share positions) is below $1 is read as thousands."""
    import xml.etree.ElementTree as ET

    ns = {"i": "http://www.sec.gov/edgar/document/thirteenf/informationtable"}
    root = ET.fromstring(xml_text)
    rows = []
    for it in root.findall(".//i:infoTable", ns):
        def _t(path: str) -> str | None:
            el = it.find(path, ns)
            return el.text.strip() if el is not None and el.text else None
        shares = _t("i:shrsOrPrnAmt/i:sshPrnamt")
        value = _t("i:value")
        rows.append({
            "cusip": _t("i:cusip"),
            "name_of_issuer": _t("i:nameOfIssuer"),
            "shares": float(shares) if shares else None,
            "value_usd": float(value) if value else None,
            "_sh": _t("i:shrsOrPrnAmt/i:sshPrnamtType") in (None, "SH"),
        })
    df = pd.DataFrame(rows, columns=["cusip", "name_of_issuer", "shares",
                                     "value_usd", "_sh"])
    px = (df["value_usd"] / df["shares"])[df["_sh"].astype(bool)
                                          & (df["shares"] > 0)]
    if len(px.dropna()) and px.median() < 1.0:
        df["value_usd"] = df["value_usd"] * 1000
    return df.drop(columns="_sh")


def _infotable_name(items: list[dict]) -> str | None:
    """The information-table XML of a 13F filing directory (file names
    are filer-chosen: ``infotable.xml``, ``BLK_13F_Q3.xml``, ...)."""
    xml = [it for it in items
           if str(it.get("name", "")).lower().endswith(".xml")
           and str(it.get("name", "")).lower() != "primary_doc.xml"]
    if not xml:
        return None
    named = [it for it in xml if "info" in str(it["name"]).lower()]
    pick = named or xml

    def size(it):
        try:
            return int(it.get("size") or 0)
        except (TypeError, ValueError):
            return 0
    return str(max(pick, key=size)["name"])


def latest_13f(rec: dict) -> tuple[str, str] | None:
    """(accession, period) of the newest original 13F-HR in a submissions
    ``recent`` block (amendments may restate old quarters)."""
    periods = rec.get("reportDate") or rec.get("periodOfReport") or []
    best = None
    for form, accn, prd, fdate in zip(rec.get("form", []),
                                      rec.get("accessionNumber", []),
                                      periods, rec.get("filingDate", [])):
        if form != "13F-HR" or not accn or not prd:
            continue
        key = (str(prd), str(fdate))
        if best is None or key > best[0]:
            best = (key, accn, str(prd))
    return None if best is None else (best[1], best[2])


def build_thirteenf(ctx) -> pd.DataFrame:
    """Latest 13F-HR holdings for configured institutions. NOTE: SEC offers
    no bulk free dump; we walk each institution's submissions for the
    newest 13F-HR information table."""
    inst = {int(k): v for k, v in (ctx.setting("institution_ciks")
                                   or DEFAULT_INSTITUTIONS).items()}
    frames = []
    for cik, name in inst.items():
        try:
            sub = json.loads(ctx.get_bytes(
                f"https://data.sec.gov/submissions/CIK{cik:010d}.json",
                endpoint="submissions"))
            hit = latest_13f(sub.get("filings", {}).get("recent", {}))
            if hit is None:
                logger.warning("13f %s (%d): no 13F-HR in its recent "
                               "filings", name, cik)
                ctx.item(False)
                continue
            acc_no, period = hit
            base = (f"https://www.sec.gov/Archives/edgar/data/{cik}/"
                    f"{acc_no.replace('-', '')}")
            idx = ctx.get_bytes(f"{base}/index.json", endpoint="archives")
            items = json.loads(idx).get("directory", {}).get("item", [])
            info = _infotable_name(items)
            if not info:
                logger.warning("13f %s: no information table in %s", name,
                               acc_no)
                ctx.item(False)
                continue
            raw = ctx.get_bytes(f"{base}/{info}", endpoint="archives")
            df = parse_infotable(raw.decode("utf-8", "replace"))
            df["institution_cik"] = cik
            df["institution_name"] = name
            df["period_of_report"] = period
            frames.append(df)
            ctx.item(True)
            logger.info("13f %s: %d rows (%s)", name, len(df), period)
        except Exception as e:  # noqa: BLE001 - per-institution tolerance
            ctx.item(False)
            logger.warning("13f %s failed: %s", name, e)
    if not frames:
        raise RuntimeError("thirteenf: nothing fetched")
    df = pd.concat(frames, ignore_index=True)
    df["institution_cik"] = df["institution_cik"].astype("int64")
    return (df[SCHEMAS["thirteenf"]]
            .sort_values(["period_of_report", "value_usd"],
                         ascending=[True, False])
            .reset_index(drop=True))


def _run(source: str, cfg: dict | None, tickers=None) -> Path:
    from ..fetch import run_source
    return Path(run_source(source, cfg, tickers=tickers).path)


def fetch_edgar_companyfacts(cfg: dict | None,
                             tickers: list[str] | None = None) -> Path:
    return _run("edgar", cfg, tickers)


def fetch_form4(cfg: dict | None,
                tickers: list[str] | None = None) -> Path:
    return _run("form4", cfg, tickers)


def fetch_thirteenf(cfg: dict | None) -> Path:
    return _run("thirteenf", cfg)


def read_bytes_for_test(data: bytes) -> io.BytesIO:  # pragma: no cover
    return io.BytesIO(data)
