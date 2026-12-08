"""Factor-style external sources: French industries, global-q, CBOE vol
indices, macro/sentiment indices.

Fetching is declarative (``sources/{french_ind,globalq,cboe,
macro_sentiment}.yaml``); this module holds their pure parsers and the
historical ``fetch_*`` entry points."""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd

from .core import parse_french_industries_csv

INDUSTRY_FILES = {  # n_industries -> zip filename (value-weighted daily)
    n: f"{n}_Industry_Portfolios_daily_CSV.zip"
    for n in (5, 10, 12, 17, 30, 38, 48, 49)
}

CBOE_INDICES = ["VIX", "VIX3M", "VVIX", "SKEW", "OVX"]


def parse_french_industries_named(text: str, n_industries: int
                                  ) -> pd.DataFrame:
    """One industry file -> ``date, ind<N>_01..`` (grouping-prefixed)."""
    n = int(n_industries)
    df = parse_french_industries_csv(text, n)
    ren = {c: f"ind{n}_{c.split('_')[1]}" for c in df.columns if c != "date"}
    return df.rename(columns=ren)


def merge_on_date(frames: list[pd.DataFrame]) -> pd.DataFrame:
    merged = frames[0]
    for df in frames[1:]:
        merged = merged.merge(df, on="date", how="outer")
    return merged


def parse_epu_xlsx(raw: bytes) -> pd.DataFrame:
    """EPU monthly US (policyuncertainty.com workbook)."""
    df = pd.read_excel(io.BytesIO(raw), sheet_name=0)
    df.columns = [str(c).strip().lower() for c in df.columns]
    yr = next(c for c in df.columns if c in ("year", "yr"))
    mn = next(c for c in df.columns if c in ("month", "m"))
    val = next(c for c in df.columns if "policy_uncert" in c)
    # vendor puts a source-attribution paragraph above/below the data
    keep = pd.to_numeric(df[yr], errors="coerce").notna() \
        & pd.to_numeric(df[mn], errors="coerce").notna()
    df = df[keep]
    d = pd.to_datetime(dict(year=df[yr].astype(int),
                            month=df[mn].astype(int), day=1))
    return pd.DataFrame({"series": "epu_us_monthly", "date": d,
                         "value": pd.to_numeric(df[val], errors="coerce")})


def parse_gpr_xls(raw: bytes) -> pd.DataFrame:
    """Geopolitical risk index (matteoiacoviello.com export)."""
    df = pd.read_excel(io.BytesIO(raw), engine="xlrd")
    df.columns = [str(c).strip().lower() for c in df.columns]
    mc = next(c for c in df.columns if c in ("month", "date"))
    gprc = next(c for c in df.columns if c == "gpr")
    d = pd.to_datetime(df[mc], format="%Y%m", errors="coerce").fillna(
        pd.to_datetime(df[mc], errors="coerce"))
    return pd.DataFrame({"series": "gpr_monthly", "date": d,
                         "value": pd.to_numeric(df[gprc], errors="coerce")})


def parse_shiller_xls(raw: bytes) -> pd.DataFrame:
    """Shiller ie_data.xls: S&P level + CAPE, monthly."""
    df = pd.read_excel(io.BytesIO(raw), sheet_name="Data",
                       engine="xlrd", skiprows=7)
    df.columns = [str(c).strip() for c in df.columns]
    datec = next(c for c in df.columns if str(c).startswith("Date"))
    capec = next((c for c in df.columns
                  if str(c).upper().startswith("CAPE")), None)
    pc = next(c for c in df.columns if str(c).strip() == "P")
    raw_dates = df[datec].astype(str).str.strip()
    ok = raw_dates.str.match(r"^\d{4}\.\d{1,2}$", na=False)
    yy = raw_dates[ok].str.split(".", expand=True).astype(int)
    d = pd.to_datetime(dict(year=yy[0], month=yy[1], day=1))
    out = pd.DataFrame({
        "series": "shiller_sp500_level", "date": d,
        "value": pd.to_numeric(df.loc[ok, pc], errors="coerce")})
    if capec:
        out = pd.concat([out, pd.DataFrame({
            "series": "shiller_cape", "date": d,
            "value": pd.to_numeric(df.loc[ok, capec],
                                   errors="coerce")})],
                        ignore_index=True)
    return out


def _run(source: str, cfg: dict | None) -> Path:
    from ..fetch import run_source
    return Path(run_source(source, cfg).path)


def fetch_french_industries(cfg: dict | None = None) -> Path:
    """Ken French industry portfolios, value-weighted daily decimal returns.
    Wide output: date, ind<N>_01.. for each configured grouping."""
    return _run("french_ind", cfg)


def fetch_globalq(cfg: dict | None = None) -> Path:
    """Hou-Xue-Zhang q-factor + mispricing factors from global-q.org."""
    return _run("globalq", cfg)


def fetch_cboe_vol(cfg: dict | None = None) -> Path:
    """CBOE index daily closes (VIX, VIX3M, VVIX, SKEW, OVX)."""
    return _run("cboe", cfg)


def fetch_macro_sentiment(cfg: dict | None = None) -> Path:
    """EPU monthly US, Geopolitical Risk, Shiller CAPE -> long."""
    return _run("macro_sentiment", cfg)
