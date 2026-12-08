"""Market-adjacent external sources: FINRA short interest, CFTC COT,
earnings dates (yfinance), Wikimedia pageviews.

Fetching runs through the fetch engine (``sources/{finra_si,cftc,
earnings,pageviews}.yaml``); this module holds the pure parsers, the
FINRA and pageviews builders and the historical ``fetch_*`` entry
points."""

from __future__ import annotations

import io
import json
import logging
import re
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

import pandas as pd

logger = logging.getLogger(__name__)

FINRA_URL = "https://api.finra.org/data/group/otcMarket/name/{dataset}"


# ---------------------------------------------------------------- FINRA
def finra_symbol(ticker: str) -> str:
    """Universe ticker -> FINRA ``symbolCode`` (class shares use a dot)."""
    return ticker.upper().replace("-", ".")


def finra_si_query(ticker: str, months_back: int,
                   end=None) -> dict:
    end = end or datetime.now(timezone.utc).date()
    start = (pd.Timestamp(end) - pd.DateOffset(months=months_back)).date()
    return {
        "limit": 5000,
        "compareFilters": [{
            "fieldName": "symbolCode",
            "fieldValue": finra_symbol(ticker),
            "compareType": "EQUAL",
        }],
        "dateRangeFilters": [{
            "fieldName": "settlementDate",
            "startDate": str(start),
            "endDate": str(end),
        }],
    }


#: vendor field -> dataset column. The API renamed its fields (2026:
#: ``issueSymbolIdentifier`` -> ``symbolCode`` etc.; a filter on the old
#: name is a 400); both spellings are accepted.
_FINRA_COLS = {"symbolCode": "ticker",
               "issueSymbolIdentifier": "ticker",
               "settlementDate": "settlement_date",
               "currentShortPositionQuantity": "short_interest_shares",
               "shortInterestQuantity": "short_interest_shares",
               "daysToCoverQuantity": "days_to_cover",
               "daysToCover": "days_to_cover",
               "averageDailyVolumeQuantity": "avg_daily_volume",
               "averageDailyVolume": "avg_daily_volume"}


def parse_finra_si(rows: list, ticker: str | None = None) -> pd.DataFrame:
    """FINRA rows -> one row per settlement date. ``ticker`` (the
    universe spelling, e.g. ``BRK-B``) replaces the vendor symbol so the
    dataset joins on the universe's tickers."""
    df = pd.DataFrame(rows or [])
    if df.empty:
        return df
    df = df.rename(columns={k: v for k, v in _FINRA_COLS.items()
                            if k in df.columns})
    df = df.loc[:, ~df.columns.duplicated()]
    if ticker is not None:
        df["ticker"] = ticker
    keep = [c for c in ("ticker", "settlement_date", "short_interest_shares",
                        "days_to_cover", "avg_daily_volume")
            if c in df.columns]
    df = df[keep]
    df["settlement_date"] = pd.to_datetime(df["settlement_date"])
    for c in keep[2:]:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")
    return df.drop_duplicates("settlement_date").sort_values("settlement_date")


def build_finra_short_interest(ctx) -> pd.DataFrame:
    """Bi-monthly consolidated equity short interest per ticker via the
    FINRA public API (POST query per ticker; 204 = no rows)."""
    from ..fetch.pipeline import universe_tickers

    months_back = int(ctx.setting("months_back", 36))
    url = FINRA_URL.format(dataset=ctx.setting("dataset"))
    want = universe_tickers(ctx, upper=True)
    frames = []
    empty = 0
    for i, t in enumerate(want):
        try:
            raw = ctx.get_bytes(url, method="POST", endpoint="finra",
                                json_body=finra_si_query(t, months_back))
            rows = json.loads(raw) if raw and raw.strip() else []
            df = parse_finra_si(rows, t)
            if df.empty:
                empty += 1
            else:
                frames.append(df)
            ctx.item(True)
        except Exception as e:  # noqa: BLE001 - per-ticker tolerance
            ctx.item(False)
            logger.warning("finra si %s failed: %s", t, e)
        if (i + 1) % 100 == 0:
            logger.info("finra si progress %d/%d", i + 1, len(want))
    if empty:
        logger.info("finra si: %d of %d tickers without rows", empty,
                    len(want))
    if not frames:
        raise RuntimeError("finra_short_interest: nothing fetched")
    df = pd.concat(frames, ignore_index=True)
    return df.sort_values(["ticker", "settlement_date"]).reset_index(
        drop=True)


# ---------------------------------------------------------------- CFTC
_CFTC_KEEP = [
    "market_and_exchange_names", "cftc_contract_market_code",
    "open_interest_all",
    "noncomm_positions_long_all", "noncomm_positions_short_all",
    "comm_positions_long_all", "comm_positions_short_all",
]
#: normalised vendor header -> dataset column. The legacy COT text files
#: (``deacot<year>.zip`` -> ``annual.txt``) spell headers out
#: ("Noncommercial Positions-Long (All)"); the Socrata/CSV exports use
#: ``NonComm_Positions_Long_All``; both normalise onto the dataset names.
_CFTC_ALIAS = {
    "noncommercial_positions_long_all": "noncomm_positions_long_all",
    "noncommercial_positions_short_all": "noncomm_positions_short_all",
    "commercial_positions_long_all": "comm_positions_long_all",
    "commercial_positions_short_all": "comm_positions_short_all",
    "as_of_date_in_form_yyyy_mm_dd": "report_date",
    "report_date_as_yyyy_mm_dd": "report_date",
}


def _cftc_col(name: str) -> str:
    k = re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")
    return _CFTC_ALIAS.get(k, k)


def parse_cftc_zip(raw: bytes) -> pd.DataFrame:
    """One yearly COT zip -> the kept columns + ``report_date`` (text).
    Reads the archive's single ``.txt`` (vendor) or ``.csv`` member; the
    contract code stays text (leading zeros)."""
    zf = zipfile.ZipFile(io.BytesIO(raw))
    name = next(n for n in zf.namelist()
                if n.lower().endswith((".txt", ".csv")))
    year_df = pd.read_csv(io.BytesIO(zf.read(name)), dtype=str,
                          skipinitialspace=True, low_memory=False)
    year_df.columns = [_cftc_col(c) for c in year_df.columns]
    year_df = year_df.loc[:, ~year_df.columns.duplicated()]
    out = year_df.reindex(columns=_CFTC_KEEP + ["report_date"])
    for c in ("market_and_exchange_names", "cftc_contract_market_code",
              "report_date"):
        out[c] = out[c].astype("string").str.strip().astype(object)
    for c in _CFTC_KEEP[2:]:
        out[c] = pd.to_numeric(out[c], errors="coerce").astype("float64")
    return out


def finalize_cftc(df: pd.DataFrame) -> pd.DataFrame:
    df["report_date"] = pd.to_datetime(df.pop("report_date"),
                                       format="%Y-%m-%d", errors="coerce")
    return (df.dropna(subset=["report_date", "market_and_exchange_names"])
              .drop_duplicates(subset=["cftc_contract_market_code",
                                       "market_and_exchange_names",
                                       "report_date"])
              .sort_values(["market_and_exchange_names", "report_date"])
              .reset_index(drop=True))


# ---------------------------------------------------------------- earnings
def parse_earnings_dates(edf, ticker: str) -> list[dict] | None:
    """yfinance ``get_earnings_dates`` frame -> row dicts (None if empty)."""
    if edf is None or len(edf) == 0:
        return None
    d = edf.reset_index()
    d.columns = [str(c) for c in d.columns]
    dtcol = d.columns[0]
    rows = []
    for _, r in d.iterrows():
        rows.append({
            "ticker": ticker,
            "earnings_date": pd.Timestamp(r[dtcol]).tz_localize(None),
            "eps_estimate": pd.to_numeric(
                r.get("EPS Estimate"), errors="coerce"),
            "reported_eps": pd.to_numeric(
                r.get("Reported EPS"), errors="coerce"),
            "surprise_pct": pd.to_numeric(
                r.get("Surprise(%)"), errors="coerce"),
        })
    return rows


# ---------------------------------------------------------------- pageviews
PAGEVIEWS_URL = ("https://wikimedia.org/api/rest_v1/metrics/pageviews/"
                 "per-article/en.wikipedia/all-access/user/{article}/monthly/"
                 "{start}/{end}")
WIKI_API = "https://en.wikipedia.org/w/api.php"


def parse_pageviews(obj: dict, ticker: str) -> pd.DataFrame | None:
    items = (obj or {}).get("items", [])
    if not items:
        return None
    return pd.DataFrame({
        "ticker": ticker,
        "month": pd.to_datetime([it["timestamp"][:6] for it in items],
                                format="%Y%m"),
        "views": [int(it.get("views", 0)) for it in items],
    })


def wiki_title(name: str) -> str:
    """S&P list "Security" name -> the likely article title:
    ``Alphabet Inc. (Class A)`` -> ``Alphabet Inc.``, ``Home Depot (The)``
    -> ``The Home Depot``, ``Lilly (Eli)`` -> ``Eli Lilly``."""
    t = re.sub(r"\s*\((?:Class|Series) [A-Z]\)\s*$", "", str(name).strip())
    m = re.match(r"^(.*\S)\s*\(([^()]+)\)$", t)
    if m:
        t = f"{m.group(2)} {m.group(1)}"
    return t


def parse_wiki_titles(obj: dict) -> dict[str, str | None]:
    """``action=query&redirects`` answer -> {asked title: article or None
    (missing / invalid)}."""
    q = (obj or {}).get("query", {})
    hop = {}
    for key in ("normalized", "redirects"):
        for r in q.get(key, []) or []:
            hop[r["from"]] = r["to"]
    pages = {p["title"]: not (p.get("missing") or p.get("invalid"))
             for p in q.get("pages", []) or []}
    out = {}
    for asked in list(hop) + list(pages):
        t, seen = asked, set()
        while t in hop and t not in seen:
            seen.add(t)
            t = hop[t]
        out[asked] = t if pages.get(t) else None
    return out


def _yyyymmdd(v: str) -> str:
    v = str(v).replace("-", "")
    return v + "01" if len(v) == 6 else v[:8]


def build_pageviews(ctx) -> pd.DataFrame:
    """Monthly pageviews of each universe company's Wikipedia ARTICLE.

    The ticker itself (``/AAPL``) is at best a redirect page whose own
    views are ~0.1 % of the article's; the universe's company name is
    resolved to the article through the MediaWiki API (redirects
    followed, 50 titles per request). Complete months only."""
    from ..fetch.pipeline import universe_tickers
    from ..universe import load_universe

    want = universe_tickers(ctx, upper=True)
    try:
        uni = load_universe(ctx.cfg)
        names = dict(zip(uni["ticker"].str.upper(), uni["name"]))
    except Exception:  # noqa: BLE001 - no universe: fall back to tickers
        names = {}
    asked = {t: wiki_title(names[t]) if isinstance(names.get(t), str)
             and names[t].strip() else t for t in want}
    resolved: dict[str, str | None] = {}
    uniq = sorted(set(asked.values()))
    for i in range(0, len(uniq), 50):
        batch = uniq[i:i + 50]
        try:
            obj = ctx.get_json(WIKI_API, endpoint="titles", params={
                "action": "query", "format": "json", "formatversion": "2",
                "redirects": "1", "titles": "|".join(batch)})
            resolved.update(parse_wiki_titles(obj))
        except Exception as e:  # noqa: BLE001 - unresolved: asked title
            logger.warning("pageviews title batch failed: %s", e)
            resolved.update({b: b for b in batch})
    start = _yyyymmdd(ctx.setting("start", "20150701"))
    end = ctx.setting("end")
    if end:
        end = _yyyymmdd(end)
    else:   # last day of the previous month: no partial month
        today = datetime.now(timezone.utc).date()
        end = (pd.Timestamp(today.replace(day=1)) - pd.Timedelta(days=1)
               ).strftime("%Y%m%d")
    frames, missing = [], []
    for t in want:
        article = resolved.get(asked[t], asked[t])
        if not article:
            missing.append(t)
            continue
        url = PAGEVIEWS_URL.format(
            article=quote(article.replace(" ", "_"), safe=""),
            start=start, end=end)
        try:
            df = parse_pageviews(ctx.get_json(url, endpoint="pageviews"), t)
            if df is not None:
                frames.append(df)
            ctx.item(True)
        except Exception as e:  # noqa: BLE001 - per-ticker tolerance
            ctx.item(False)
            logger.warning("pageviews %s (%s) failed: %s", t, article, e)
    if missing:
        logger.info("pageviews: no article for %d tickers: %s",
                    len(missing), ", ".join(missing[:20]))
    if not frames:
        raise RuntimeError("pageviews_monthly: nothing fetched")
    df = pd.concat(frames, ignore_index=True)
    return df.sort_values(["ticker", "month"]).reset_index(drop=True)


# ---------------------------------------------------------------- entry points
def _run(source: str, cfg: dict | None, tickers=None) -> Path:
    from ..fetch import run_source
    return Path(run_source(source, cfg, tickers=tickers).path)


def fetch_finra_short_interest(cfg: dict | None,
                               tickers: list[str] | None = None) -> Path:
    return _run("finra_si", cfg, tickers)


def fetch_cftc_cot(cfg: dict | None) -> Path:
    return _run("cftc", cfg)


def fetch_earnings_dates(cfg: dict | None,
                         tickers: list[str] | None = None) -> Path:
    return _run("earnings", cfg, tickers)


def fetch_pageviews(cfg: dict | None,
                    tickers: list[str] | None = None) -> Path:
    return _run("pageviews", cfg, tickers)
