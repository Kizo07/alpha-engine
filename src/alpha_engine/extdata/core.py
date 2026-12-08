"""Shared pure parsers + output dirs of the external-data layer.

Fetching (retry, rate limits, landing, guarded writes) is the fetch
engine's job (``alpha_engine.fetch``, ``sources/*.yaml``): a failed source
never raises past ``refresh_ext`` and never destroys an existing parquet.
"""

from __future__ import annotations

import io
import logging
import re
from pathlib import Path

import pandas as pd

from ..config import data_dir

logger = logging.getLogger(__name__)

_FRENCH_DATE = re.compile(r"^\s*(\d{8}|\d{4}-\d{2}-\d{2})\s*,")
_FRENCH_SENTINELS = {-99.99, -999}


def ext_dir(cfg: dict | None = None, name: str = "ext") -> Path:
    """Directory for extension-layer parquet outputs (data/<name>/)."""
    d = data_dir(cfg) / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def fundamentals_dir(cfg: dict | None = None) -> Path:
    return ext_dir(cfg, "fundamentals")


def meta_out_dir(cfg: dict | None = None) -> Path:
    return ext_dir(cfg, "meta")


def parse_cboe_history_csv(text: str, series: str) -> pd.DataFrame:
    """Normalize one CBOE daily-index history CSV to (series, date, close)."""
    df = pd.read_csv(io.StringIO(text))
    df.columns = [str(c).strip().lower() for c in df.columns]
    date_col = next((c for c in df.columns if c in ("date", "effective date")),
                    None)
    if date_col is None:
        raise ValueError(f"cboe {series}: no date column; has {list(df.columns)}")
    close_col = next((c for c in df.columns
                      if c in ("close", f"{series.lower()} close",
                               "index value", f"{series.lower()}")),
                     None)
    if close_col is None:  # fall back to first column containing 'close'
        cands = [c for c in df.columns if "close" in c]
        if not cands:
            raise ValueError(f"cboe {series}: no close column")
        close_col = cands[0]
    out = pd.DataFrame({
        "series": series,
        "date": pd.to_datetime(df[date_col], format="mixed"),
        "value": pd.to_numeric(df[close_col], errors="coerce"),
    }).dropna().drop_duplicates("date").sort_values("date").reset_index(drop=True)
    return out


def parse_french_industries_csv(text: str, n_industries: int) -> pd.DataFrame:
    """Parse one Ken French industry-portfolio CSV (value-weighted, % units)
    into wide (date, ind_01..ind_NN) decimal-return columns."""
    lines = text.splitlines()
    start = next(i for i, ln in enumerate(lines) if _FRENCH_DATE.match(ln))
    header = [h.strip() for h in lines[start - 1].split(",")]
    while header and header[0] == "":
        header.pop(0)
    if len(header) != n_industries + 1:
        # vendor sometimes pads trailing unnamed cells
        header = [h for h in header if h != ""][:n_industries]
    body = [[c.strip() for c in ln.split(",")]
            for ln in lines[start:] if _FRENCH_DATE.match(ln)]
    width = len(body[0]) if body else 1  # fields per row incl. the date cell
    df = pd.DataFrame(body, columns=[f"f{j}" for j in range(width)])
    for j in range(width, n_industries + 1):  # pad missing industry cells
        df[f"f{j}"] = ""
    df["date"] = pd.to_datetime(df["f0"], format="mixed")
    out = df[["date"]]
    for i in range(n_industries):
        col = pd.to_numeric(df[f"f{i+1}"], errors="coerce")
        col = col.mask(col.isin(list(_FRENCH_SENTINELS)))
        out[f"ind_{i+1:02d}"] = col / 100.0
    ret_cols = [c for c in out.columns if c != "date"]
    return out[out[ret_cols].notna().any(axis=1)] \
        .drop_duplicates("date").sort_values("date").reset_index(drop=True)


def parse_globalq_csv(text: str, year: int) -> pd.DataFrame:
    """Parse one global-q.org factor CSV (percent units) to long
    (date, factor_id, ret) with gq_ prefixed ids. Handles both layouts:
    a DATE column, or separate year/month columns."""
    df = pd.read_csv(io.StringIO(text))
    df.columns = [str(c).strip() for c in df.columns]
    lower = {c.lower(): c for c in df.columns}
    if "date" in lower or "dates" in lower:
        src = lower.get("date", lower.get("dates"))
        raw_dates = df[src]
        if pd.api.types.is_numeric_dtype(raw_dates) \
                or raw_dates.astype(str).str.fullmatch(r"\d{8}").all():
            # Integer YYYYMMDD (e.g. 19670103). format="mixed" would interpret
            # these as nanoseconds-since-epoch (all -> 1970-01-01).
            df["date"] = pd.to_datetime(
                raw_dates.astype("Int64").astype(str),
                format="%Y%m%d", errors="coerce")
        else:
            df["date"] = pd.to_datetime(raw_dates, format="mixed")
    elif "year" in lower and "month" in lower:
        yy = pd.to_numeric(df[lower["year"]], errors="coerce").astype("Int64")
        mm = pd.to_numeric(df[lower["month"]], errors="coerce").astype("Int64")
        df["date"] = pd.to_datetime(
            dict(year=yy, month=mm, day=pd.Series(1, index=df.index)),
            errors="coerce")
    else:
        raise ValueError(f"globalq {year}: no date/year-month columns; "
                         f"has {list(df.columns)}")
    frames = []
    for c in df.columns:
        cl = c.lower()
        if c == "date" or cl in ("date", "dates", "year", "month"):
            continue
        name = re.sub(r"[^a-z0-9]+", "_", cl).strip("_")
        if not name or name.startswith("r_f"):  # literal rf-dup column
            continue
        vals = pd.to_numeric(df[c], errors="coerce")
        frames.append(pd.DataFrame({
            "date": df["date"], "factor_id": f"gq_{name}", "ret": vals / 100.0}))
    out = pd.concat(frames, ignore_index=True).dropna(subset=["ret"])
    return out.sort_values(["factor_id", "date"]).reset_index(drop=True)


def parse_edgar_companyfacts(obj: dict, ticker: str,
                             keep_tags: dict[str, list[str]]) -> pd.DataFrame:
    """Flatten an SEC companyfacts JSON to long rows restricted to keep_tags
    ({taxonomy: [tag, ...]}). Rows: ticker,cik,taxonomy,tag,end,start,val,
    accn,fy,fp,form,filed."""
    rows: list[dict] = []
    cik = obj.get("cik")
    ent = obj.get("entityName")
    for tax, tags in keep_tags.items():
        facts = obj.get("facts", {}).get(tax, {})
        for tag in tags:
            unit_map = facts.get(tag, {}).get("units", {})
            for _unit, items in unit_map.items():
                for it in items:
                    rows.append({
                        "ticker": ticker, "cik": cik, "entity": ent,
                        "taxonomy": tax, "tag": tag,
                        "end": it.get("end"), "start": it.get("start"),
                        "val": it.get("val"), "accn": it.get("accn"),
                        "fy": it.get("fy"), "fp": it.get("fp"),
                        "form": it.get("form"), "filed": it.get("filed"),
                    })
    df = pd.DataFrame(rows, columns=[
        "ticker", "cik", "entity", "taxonomy", "tag", "end", "start",
        "val", "accn", "fy", "fp", "form", "filed"])
    return df.drop_duplicates(
        subset=["ticker", "taxonomy", "tag", "end", "start", "val", "form"])


def parse_form4_xml(xml_text: str, ticker: str) -> pd.DataFrame:
    """Extract non-derivative insider transactions from a Form 4 XML."""
    import xml.etree.ElementTree as ET

    root = ET.fromstring(xml_text)

    def _txt(node, path, default=None):
        el = node.find(path)
        return el.text.strip() if el is not None and el.text else default

    def _flag(node, path) -> bool:
        # the XML schema allows 1/0 and true/false; filers use both
        v = _txt(node, path) if node is not None else None
        return str(v).strip().lower() in ("1", "true")

    owner_el = root.find(".//reportingOwner/reportingOwnerId")
    rel_el = root.find(".//reportingOwner/reportingOwnerRelationship")
    owner = _txt(owner_el, "rptOwnerName") if owner_el is not None else None
    is_director = _flag(rel_el, "isDirector")
    is_officer = _flag(rel_el, "isOfficer")
    officer_title = _txt(rel_el, "officerTitle") if rel_el is not None else None
    filed = _txt(root, ".//periodOfReport")

    rows = []
    for tr in root.findall(".//nonDerivativeTable/nonDerivativeTransaction"):
        sec_title = _txt(tr, "securityTitle/value")
        tdate = _txt(tr, "transactionDate/value")
        ad = _txt(tr, "transactionAmounts/transactionAcquiredDisposedCode/value")
        shares = _txt(tr, "transactionAmounts/transactionShares/value")
        price = _txt(tr, "transactionAmounts/transactionPricePerShare/value")
        acq_owner = _txt(tr, "ownershipNature/directOrIndirectOwnership/value")
        rows.append({
            "ticker": ticker, "insider_name": owner,
            "is_director": bool(is_director), "is_officer": bool(is_officer),
            "officer_title": officer_title,
            "security_title": sec_title, "transaction_date": tdate,
            "acquired_disposed": ad,
            "shares": float(shares) if shares else None,
            "price": float(price) if price else None,
            "direct_or_indirect": acq_owner,
            "period_of_report": filed,
        })
    cols = ["ticker", "insider_name", "is_director", "is_officer",
            "officer_title", "security_title", "transaction_date",
            "acquired_disposed", "shares", "price", "direct_or_indirect",
            "period_of_report"]
    return pd.DataFrame(rows, columns=cols)


def parse_wayback_constituents(html: str, snapshot_ts: str) -> pd.DataFrame:
    """Extract the current S&P500 constituent tickers from one archived
    Wikipedia page render -> (snapshot_date, ticker)."""
    tables = pd.read_html(io.StringIO(html))
    sym_frame = None
    for t in tables:
        cols = {str(c).strip().lower() for c in t.columns}
        if any("symbol" in c or "ticker" in c for c in cols):
            sym_frame = t
            break
    if sym_frame is None:
        raise ValueError(f"wayback {snapshot_ts}: constituents table not found")
    sym_col = next(c for c in sym_frame.columns
                   if "symbol" in str(c).lower() or "ticker" in str(c).lower())
    tk = sym_frame[sym_col].astype(str).str.strip()
    tk = tk[tk.str.len().between(1, 6) & ~tk.str.contains("\n|nan", regex=True)]
    snap_date = pd.to_datetime(snapshot_ts[:8], format="%Y%m%d")
    return pd.DataFrame({"snapshot_date": snap_date, "ticker": tk.unique()})


def membership_intervals(long_df: pd.DataFrame) -> pd.DataFrame:
    """Collapse monthly (snapshot_date, ticker) observations into contiguous
    membership intervals (ticker, start, end). A gap > 400 days ends an
    interval."""
    out = []
    for tk, g in long_df.groupby("ticker"):
        dts = pd.DatetimeIndex(sorted(g["snapshot_date"].unique()))
        starts = [dts[0]]
        ends = []
        for prev, cur in zip(dts[:-1], dts[1:]):
            if (cur - prev).days > 400:
                ends.append(prev)
                starts.append(cur)
        ends.append(dts[-1])
        for s, e in zip(starts, ends):
            out.append({"ticker": tk, "start": s, "end": e})
    res = pd.DataFrame(out, columns=["ticker", "start", "end"])
    return res.sort_values(["start", "ticker"]).reset_index(drop=True)
