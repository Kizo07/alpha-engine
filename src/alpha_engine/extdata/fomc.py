"""FOMC meeting calendar + document links scraped from federalreserve.gov
calendars (2015+ pages; historical years via fomc_historical_year.htm).

Fetching is declarative (``sources/fomc.yaml``); this module holds the
pure page parser and the historical entry point."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

_BASE = "https://www.federalreserve.gov"
_DOC_RE = re.compile(
    r"href=\"(/newsevents/pressreleases/(?:monetary|fomcminutes)?"
    r"(?P<date>\d{8})[a-z]?\.htm)\""
    r"|href=\"(/monetarypolicy/files/fomcminutes(?P<minidate>\d{8})\.pdf)\""
    r"|href=\"(/monetarypolicy/files/FOMC(?P<pdfdate>\d{8})meeting\.pdf)\"")


def parse_fomc_html(html: str) -> pd.DataFrame:
    """Rows: meeting_date, doc_type (statement|minutes|transcript_pdf), url."""
    rows = []
    for m in _DOC_RE.finditer(html):
        href = m.group(1) or m.group(3) or m.group(4)
        if not href:
            continue
        if "fomcminutes" in href and href.endswith(".pdf"):
            d8, kind = m.group("minidate"), "minutes"
        elif href.startswith("/monetarypolicy/files/"):
            d8, kind = m.group("pdfdate"), "transcript_pdf"
        else:
            d8 = m.group("date")
            kind = "minutes" if "fomcminutes" in href else "statement"
        rows.append({
            "meeting_date": pd.to_datetime(d8, format="%Y%m%d"),
            "doc_type": kind,
            "url": _BASE + href,
        })
    return pd.DataFrame(rows, columns=["meeting_date", "doc_type", "url"])


def fetch_fomc_calendar(cfg: dict | None) -> Path:
    """Current-year calendars plus configured historical years."""
    from ..fetch import run_source
    return Path(run_source("fomc", cfg).path)
