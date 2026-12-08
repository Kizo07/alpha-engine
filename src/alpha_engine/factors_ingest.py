"""Factor & macro data ingestion (French, Treasury, FRED, AQR, JKP,
benchmarks, thematic).

v2 P4: fetching is declarative (``sources/{ff,ust,fred,aqr,jkp,benchmarks,
thematic}.yaml``) and runs through the one fetch engine
(:mod:`alpha_engine.fetch`: retry/breaker, rate limit, budget, landing
zone, guarded writes, severity). This module keeps the pure parsers, the
thematic builder and the historical ``fetch_*`` / ``refresh_factors``
entry points. See FACTORS_INGEST_PLAN.md and docs/SOURCES.md.
"""
from __future__ import annotations

import io
import logging
import re
from pathlib import Path

import pandas as pd

from .config import data_dir
from .factors_thematic import (SINGLE_ETF, construct_single_excess,
                               construct_theme_basket, load_universe)
from .ingest import download_yahoo

logger = logging.getLogger(__name__)

FF_COLUMNS = ["mkt_rf", "smb", "hml", "rmw", "cma", "rf", "mom", "st_rev", "lt_rev"]
UST_COLUMNS = {
    "1 Mo": "y_1m", "2 Mo": "y_2m", "3 Mo": "y_3m", "4 Mo": "y_4m",
    "6 Mo": "y_6m", "1 Yr": "y_1y", "2 Yr": "y_2y", "3 Yr": "y_3y",
    "5 Yr": "y_5y", "7 Yr": "y_7y", "10 Yr": "y_10y", "20 Yr": "y_20y",
    "30 Yr": "y_30y",
}

_FRENCH_SENTINELS = (-99.99, -999, -99.9900, -999.0000)


def factors_dir(cfg: dict | None = None) -> Path:
    return data_dir(cfg) / "factors"


# ---------------------------------------------------------------- parsers

_FRENCH_DATE = re.compile(r"^\s*(?:\d{4}-\d{2}-\d{2}|\d{8}),")


def parse_french_csv(text: str, rename: dict[str, str]) -> pd.DataFrame:
    """Parse one French daily-factors CSV: junk header, unnamed date col,
    whitespace-padded headers, YYYYMMDD or ISO dates, -99.99/-999 sentinels,
    percent units."""
    lines = text.splitlines()
    start = next(i for i, ln in enumerate(lines) if _FRENCH_DATE.match(ln))
    header = [h.strip() for h in lines[start - 1].split(",")]
    while header and header[0] == "":  # vendor quirk: leading unnamed cell(s)
        header.pop(0)
    header = ["date", *header]
    body = [[c.strip() for c in ln.split(",")]
            for ln in lines[start:] if _FRENCH_DATE.match(ln)]
    df = pd.DataFrame(body, columns=header)
    df["date"] = pd.to_datetime(df["date"], format="mixed")
    out = df[["date"]]
    for vendor, ours in rename.items():
        if vendor not in df.columns:
            raise ValueError(f"french file missing column {vendor!r}; has {header}")
        col = pd.to_numeric(df[vendor], errors="coerce")
        col = col.mask(col.isin(_FRENCH_SENTINELS))
        out[ours] = col
    return out.drop_duplicates("date").sort_values("date").reset_index(drop=True)


def parse_ust_csv(text: str) -> pd.DataFrame:
    """Treasury daily yield curve CSV: MM/DD/YYYY dates, wide pct yields,
    header detected by content ('Date' in first cell)."""
    lines = text.splitlines()
    hidx = next(i for i, ln in enumerate(lines)
                if ln.lower().startswith('"date') or ln.lower().startswith("date"))
    header = [h.strip().strip('"') for h in lines[hidx].split(",")]
    body = [[c.strip().strip('"') for c in ln.split(",")]
            for ln in lines[hidx + 1:] if ln.strip()]
    body = [r + [""] * (len(header) - len(r)) if len(r) < len(header) else r
            for r in body]  # pad ragged rows
    df = pd.DataFrame(body)
    df = df.iloc[:, :len(header)]
    df.columns = header
    df["date"] = pd.to_datetime(df["Date"])
    out = df[["date"]]
    for vendor, ours in UST_COLUMNS.items():
        if vendor in df.columns:
            out[ours] = pd.to_numeric(df[vendor], errors="coerce")
        else:
            out[ours] = float("nan")
    return out.drop_duplicates("date").sort_values("date").reset_index(drop=True)


def parse_fred_csv(text: str, series_id: str) -> pd.DataFrame:
    lines = [ln for ln in text.splitlines() if ln.strip()]
    header = lines[0].split(",")
    df = pd.DataFrame([ln.split(",") for ln in lines[1:]])
    df = df.iloc[:, :len(header)]
    df.columns = [h.strip() for h in header]
    date_col = "observation_date" if "observation_date" in df.columns else header[0]
    df["date"] = pd.to_datetime(df[date_col])
    val = pd.to_numeric(df[header[1] if len(header) > 1 else 1], errors="coerce")
    val = val.mask(val == -999999999999)  # fred uses dots normally; numeric guard
    return pd.DataFrame({"series": series_id, "date": df["date"], "value": val})


def parse_jkp_csv(text: str) -> pd.DataFrame:
    """JKP long CSV, verbatim vendor schema:
    location,name,freq,weighting,n_factors,date,ret (decimal returns)."""
    df = pd.read_csv(io.StringIO(text))
    df.columns = [c.strip() for c in df.columns]
    df["date"] = pd.to_datetime(df["date"])
    df["ret"] = pd.to_numeric(df["ret"], errors="coerce")
    return df


def parse_aqr_sheet(buf: bytes, factor_id: str) -> pd.DataFrame:
    """Parse one AQR monthly factor workbook: find the sheet whose first
    column header is DATE (skips cover/readme sheets); keep the USA column
    only (decimal returns, MM/DD/YYYY dates)."""
    import openpyxl
    wb = openpyxl.load_workbook(io.BytesIO(buf), data_only=True, read_only=True)
    grid = None
    for sheet in wb.worksheets:
        rows = list(sheet.iter_rows(values_only=True))
        hidx = next((i for i, row in enumerate(rows)
                     if row and isinstance(row[0], str)
                     and row[0].strip().upper() == "DATE"), None)
        if hidx is not None:
            grid, hidx = rows, hidx
            break
    if grid is None:
        raise ValueError(f"AQR workbook {factor_id}: no sheet with a DATE header row")
    header = [str(c).strip() if c is not None else "" for c in grid[hidx]]
    if "USA" not in header:
        raise ValueError(f"AQR sheet has no USA column; columns={header[:30]}")
    usa_i = header.index("USA")
    recs = []
    for row in grid[hidx + 1:]:
        if row and row[0] is not None and row[usa_i] is not None:
            try:
                recs.append((pd.to_datetime(row[0]), float(row[usa_i])))
            except (ValueError, TypeError):
                continue
    df = pd.DataFrame(recs, columns=["date", "ret"])
    df.insert(0, "factor_id", factor_id)
    return df.drop_duplicates(["date"]).sort_values("date").reset_index(drop=True)


# ---------------------------------------------------------------- thematic
# Coder-B surface. Construction math lives in factors_thematic (Coder A);
# this section is ingest plumbing only: yfinance closes + AUM snapshots,
# risk-free alignment, percent scaling, parquet write.

#: raw parquet factor columns (PERCENT units, house FF convention)
THEMATIC_COLUMNS = ["ai_theme", "ai_infra", "oil_px", "oil_eq"]
#: active-constituent count columns (parallel to THEMATIC_COLUMNS)
THEMATIC_COUNT_COLUMNS = ["ai_theme_n", "ai_infra_n", "oil_px_n", "oil_eq_n"]
#: basket factors and the universe bucket feeding each one
THEMATIC_BASKETS = {"ai_theme": "theme", "oil_px": "oil_px"}

#: max calendar days the thematic rf may be forward-filled past the FF
#: daily endpoint (vendor-lag tolerance before loud failure)
_RF_FFILL_CAP_DAYS = 45


def parse_yahoo_closes(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Wide close panel from ``{ticker: download_yahoo-style frame}``.

    Prefers ``adj_close`` (total-return basis), falls back to ``close``.
    Accepts a DatetimeIndex or a ``date`` column; dedupes (keep last),
    sorts, unions all tickers on the date axis. Pure/OFFLINE-testable.
    """
    series = {}
    for ticker, df in frames.items():
        if df is None or len(df) == 0:
            continue
        col = ("adj_close" if "adj_close" in df.columns
               and df["adj_close"].notna().any() else "close")
        if col not in df.columns:
            continue
        if "date" in df.columns and not isinstance(df.index, pd.DatetimeIndex):
            df = df.set_index(pd.to_datetime(df["date"]))
        idx = pd.to_datetime(df.index).tz_localize(None)
        s = pd.Series(pd.to_numeric(df[col], errors="coerce").to_numpy(),
                      index=idx, name=ticker)
        s = s[~s.index.duplicated(keep="last")].sort_index()
        series[ticker] = s
    if not series:
        return pd.DataFrame()
    return pd.concat(series, axis=1).sort_index()


def _yahoo_total_assets(ticker: str, ctx=None) -> float:
    """Current AUM snapshot for one ETF via yfinance (NaN on any failure)."""
    try:
        if ctx is None:
            from .fetch.engine import adhoc_context
            ctx = adhoc_context("thematic")
        val = (ctx.yf(ticker, "info") or {}).get("totalAssets")
        return float(val) if val is not None else float("nan")
    except Exception as e:  # noqa: BLE001 - per-ticker tolerance
        logger.warning("thematic AUM %s unavailable: %s", ticker, e)
        return float("nan")


def _thematic_risk_free(index: pd.DatetimeIndex,
                        cfg: dict | None) -> pd.Series:
    """Daily decimal risk-free aligned to ``index``.

    Reads the FF parquet's ``rf`` (percent) — the upstream file behind
    ``marts.risk_free_daily``, i.e. the engine's source of truth, not a
    second FRED pull. FF daily publishes with a vendor lag (weeks); ETF
    closes extend past it daily. To keep the factor tail live during that
    lag the LAST observed daily rf is forward-filled, capped at
    ``_RF_FFULL_CAP_DAYS`` calendar days past the FF endpoint (further
    than that and the fetch fails loudly rather than fabricating rates);
    ``uncovered`` counts the tail days carried this way. Raises when the
    FF source is missing/unreadable or shares no dates with ``index`` —
    never silently degrades to rf=0.
    """
    try:
        ff = pd.read_parquet(factors_dir(cfg) / "ff_factors_daily.parquet",
                             columns=["date", "rf"])
    except Exception as e:  # noqa: BLE001 - hard-fail, no silent fallback
        raise RuntimeError(
            "thematic rf source unavailable: data/factors/"
            f"ff_factors_daily.parquet ({e}); run the ff refresh first"
        ) from e
    rf = pd.Series(pd.to_numeric(ff["rf"], errors="coerce").to_numpy() / 100.0,
                   index=pd.to_datetime(ff["date"]))
    rf = rf.dropna()
    rf = rf[~rf.index.duplicated(keep="last")].sort_index()
    if rf.empty:
        raise RuntimeError("thematic rf source empty: ff_factors_daily has "
                           "no usable rf rows")
    reindexed = rf.reindex(index)
    uncovered = int(reindexed.isna().sum())
    if uncovered == len(index) and index[-1] < rf.index[0]:
        raise RuntimeError("no rf overlap with thematic dates")
    if uncovered:
        last = rf.index[-1]
        horizon = (index[-1] - last).days
        if horizon > _RF_FFILL_CAP_DAYS:
            raise RuntimeError(
                f"thematic rf tail gap {horizon}d exceeds "
                f"{_RF_FFILL_CAP_DAYS}d cap (ff ends {last.date()}); "
                "refresh ff_factors_daily before thematic")
        logger.warning(
            "thematic rf: FF daily ends %s; forward-filling last rate "
            "over %d tail day(s) (cap %dd)", last.date(), uncovered,
            _RF_FFILL_CAP_DAYS)
        # NOTE: ffill() alone cannot seed a fully-NaN tail (nothing to carry
        # forward), so seed it explicitly with the last observed daily rate.
        reindexed = reindexed.fillna(rf.iloc[-1])
    return reindexed


def _single_active_count(returns: pd.DataFrame, universe: pd.DataFrame,
                         ticker: str, alt: str | None) -> pd.Series:
    """0/1 count of contributing ETFs for a single-excess factor.

    Mirrors ``construct_single_excess`` fallback: 1 when the primary (or,
    where the primary is invalid, the alt) has a post-inception valid
    return, else 0.
    """
    n = pd.Series(0, index=returns.index)
    for t in (ticker, alt):
        if t and t in returns.columns and t in universe.index:
            start = universe.loc[t, "first_return_date"]
            valid = (returns.index >= start) & returns[t].notna()
            n = n | valid
    return n.astype(int)


def build_thematic(ctx) -> pd.DataFrame:
    """Source builder (``sources/thematic.yaml``): yfinance ETF closes + AUM
    snapshots -> thematic factor frame.

    Construction (weights, excess vs rf, inception discipline) is delegated
    to :mod:`alpha_engine.factors_thematic` (``load_universe``,
    ``construct_theme_basket``, ``construct_single_excess``); this builder
    only assembles inputs and scales outputs. Raw parquet stores PERCENT
    (house FF convention; staging converts to decimals) with ``*_n``
    active-constituent counts. Columns::

        date, ai_theme, ai_infra, oil_px, oil_eq,
        ai_theme_n, ai_infra_n, oil_px_n, oil_eq_n
    """
    cfg = ctx.cfg
    cols = ["date", *THEMATIC_COLUMNS, *THEMATIC_COUNT_COLUMNS]
    universe = load_universe()
    tickers = [t for t in universe.index
               if universe.loc[t, "bucket"] != "excluded"]
    frames = {}
    for t in tickers:
        try:
            frames[t] = download_yahoo(t, ctx=ctx)
            ctx.item(True)
        except Exception as e:  # noqa: BLE001 - per-ticker tolerance
            ctx.item(False)
            logger.warning("thematic %s skipped: %s", t, e)
    closes = parse_yahoo_closes(frames)
    if closes.empty:
        return pd.DataFrame(columns=cols)
    rets = closes.pct_change()  # daily decimal returns
    aum = pd.DataFrame({t: _yahoo_total_assets(t, ctx)
                        for t in closes.columns}, index=closes.index)
    rf = _thematic_risk_free(closes.index, cfg)
    out = pd.DataFrame({"date": closes.index})
    for factor, bucket in THEMATIC_BASKETS.items():
        res = construct_theme_basket(rets, aum, rf, universe, bucket)
        out[factor] = res["factor"].to_numpy() * 100.0
        out[f"{factor}_n"] = res["n_active"].to_numpy()
    for factor, (primary, alt) in SINGLE_ETF.items():
        s = construct_single_excess(rets, rf, universe, primary, alt)
        out[factor] = s.to_numpy() * 100.0
        out[f"{factor}_n"] = _single_active_count(
            rets, universe, primary, alt).to_numpy()
    logger.info("thematic: %d rows %s..%s", len(out),
                out["date"].iloc[0].date(), out["date"].iloc[-1].date())
    return out[cols].sort_values("date").reset_index(drop=True)


def merge_french_frames(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Outer-merge the French files on date (3F/5F overlap is checked and
    the duplicate columns dropped), in house column order."""
    merged = frames[0]
    for f in frames[1:]:
        overlap = [c for c in f.columns if c in merged.columns and c != "date"]
        if overlap:
            both = merged.merge(f, on="date", suffixes=("_a", "_b"))
            for c in overlap:
                diff = (both[f"{c}_a"] - both[f"{c}_b"]).abs().max()
                if pd.notna(diff) and diff > 1e-9:
                    logger.warning("french overlap mismatch on %s: max %f", c, diff)
            f = f.drop(columns=overlap)
        merged = merged.merge(f, on="date", how="outer")
    return (merged[["date", *FF_COLUMNS]].sort_values("date")
            .reset_index(drop=True))


# ---------------------------------------------------------------- entry points
# Historical per-source functions (dataset specs name them as ingest tools;
# other projects import them): each runs its source spec through the engine.

def _run(source: str, cfg: dict | None) -> Path:
    from .fetch import run_source
    return Path(run_source(source, cfg).path)


def fetch_french(cfg: dict | None = None) -> Path:
    return _run("ff", cfg)


def fetch_ust(cfg: dict | None = None) -> Path:
    return _run("ust", cfg)


def fetch_fred(cfg: dict | None = None) -> Path:
    return _run("fred", cfg)


def fetch_aqr(cfg: dict | None = None) -> Path:
    return _run("aqr", cfg)


def fetch_jkp(cfg: dict | None = None) -> Path:
    return _run("jkp", cfg)


def ingest_benchmarks(cfg: dict | None = None) -> Path:
    return _run("benchmarks", cfg)


def fetch_thematic(cfg: dict | None = None) -> Path:
    return _run("thematic", cfg)


def refresh_factors(cfg: dict | None = None,
                    sources: list[str] | None = None) -> dict:
    """Run the factor sources (``sources/*.yaml``, group ``factors``) with
    per-source tolerance; ``{name: {"ok", "path"|"error"}}`` as before."""
    from .fetch import run_sources
    res = run_sources("factors", cfg, sources=sources, unknown="ignore")
    return {k: v.legacy() for k, v in res.items()}
