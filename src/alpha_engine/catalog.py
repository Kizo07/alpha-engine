from __future__ import annotations

import duckdb
import pandas as pd

from .config import catalog_path, data_dir, meta_dir, prices_dir, resolve_config
from .perf import tune_duckdb_connection

_TICKER_LIST = "SELECT unnest(CAST(? AS VARCHAR[]))"

# Calendar read defence (roadmap 0.2): the raw `prices` view reads the
# per-ticker parquets directly, bypassing the dbt `stg_prices` gate
# (dbt_alpha/models/staging/stg_prices.sql:20-22). Every price read
# below therefore repeats the same weekday predicate so backtest
# matrices never see a vendor weekend bar even if a parquet is
# tainted; once ingest gates hold this filter is a no-op. The vendor
# bad-print filter needs no repeat: it lives in the `prices` view itself
# (datasets/raw/prices.yaml origin.bad_prints).
_WEEKDAY = "extract(dow from cast(date as date)) not in (0, 6)"


def connect(cfg: dict | None = None, read_only: bool = False):
    """Open the catalog. Read paths must use read_only=True (DuckDB allows a
    single read-write process per file; dbt/build is the sole writer)."""
    from .store import connect_catalog
    return connect_catalog(catalog_path(cfg), read_only=read_only)


def _connect_ro(cfg: dict | None):
    """Read-only connection tuned for this machine, or None when the store
    is missing/locked (reads degrade gracefully).

    Opens the pinned/current snapshot's catalog (``store.catalog_db``);
    snapshots are immutable, so a concurrent build never blocks or
    degrades it. Legacy ``data/catalog.db`` before the first snapshot."""
    from .store import catalog_db, connect_catalog
    path = catalog_db(cfg)
    if not path.exists():
        return None
    try:
        con = connect_catalog(path)
        tune_duckdb_connection(con, cfg)
        return con
    except duckdb.Error:
        return None


def build_views(cfg: dict | None = None) -> dict | None:
    """Publish freshly ingested data to readers (write path).

    Snapshot mode (default): build a new snapshot (views + dbt + panels)
    and flip ``current``; returns the build result. Legacy mode
    (``storage.snapshots.enabled: false``): recreate the raw views in
    ``data/catalog.db`` in place."""
    from .datasets import create_raw_views, snapshots_enabled
    if snapshots_enabled(cfg):
        from .store import publish
        return publish(cfg)
    create_raw_views(cfg)
    return None


def panel_engine(cfg: dict | None = None) -> str:
    """Engine used to build wide price panels ('polars' | 'pandas').

    Configured under performance.panel_engine (default polars); silently
    downgrades to pandas when polars is not installed. Override per-process
    with ALPHA_ENGINE_PANEL_ENGINE."""
    import os
    cfg = resolve_config(cfg)
    eng = os.environ.get("ALPHA_ENGINE_PANEL_ENGINE") or \
        (cfg.get("performance") or {}).get("panel_engine", "polars")
    if eng != "pandas":
        try:
            import polars  # noqa: F401
        except ImportError:
            return "pandas"
    return eng


def _wide_from_db(con, value_col: str, tickers: list[str],
                  start: str | None, end: str | None,
                  ffill: bool, drop_allna: bool) -> pd.DataFrame | None:
    """duckdb -> arrow -> polars pivot (+ffill) -> pandas fast path.

    Produces the same wide frame as the legacy fetchdf+pivot route
    (sorted date index named 'date', alphabetically sorted ticker columns);
    returns None when the query has no rows."""
    import polars as pl

    q = f"""
        SELECT date, ticker, {value_col} FROM prices
        WHERE ticker IN ({_TICKER_LIST}) AND {_WEEKDAY}
    """
    params: list = [list(tickers)]
    if start:
        q += " AND date >= CAST(? AS DATE)"
        params.append(start)
    if end:
        q += " AND date <= CAST(? AS DATE)"
        params.append(end)
    tbl = con.execute(q, params).to_arrow_table()
    if tbl.num_rows == 0:
        return None
    long = pl.from_arrow(tbl).sort("date")
    wide = long.pivot(on="ticker", index="date", values=value_col)
    if ffill:
        wide = wide.with_columns(pl.all().forward_fill())
    out = wide.to_pandas().set_index("date")[lambda d: sorted(d.columns)]
    if drop_allna:
        out = out.dropna(how="all")
    return out


def _effective_end(end):
    from .store import effective_end
    return effective_end(end)


def _panel_matrix(field: str, tickers, start, end, cfg) -> pd.DataFrame | None:
    """Snapshot panel read (mmap; same frame as the SQL pivot), or None
    when no panel store is available / the bounds are not plain dates
    (the SQL path then answers, with its own error semantics)."""
    from .store import wide_matrix
    try:
        wide = wide_matrix(field, list(tickers), start, end, cfg)
    except Exception:  # noqa: BLE001 - LookupError / unparsable bound
        return None
    return pd.DataFrame() if wide is None else wide


def adj_close_matrix(tickers: list[str], start: str | None = None,
                     end: str | None = None, cfg: dict | None = None) -> pd.DataFrame:
    cfg = resolve_config(cfg)
    end = _effective_end(end)   # AsOf look-ahead guard
    wide = _panel_matrix("adj_close", tickers, start, end, cfg)
    if wide is not None:
        return wide
    con = _connect_ro(cfg)
    if con is None:
        return pd.DataFrame()
    try:
        if panel_engine(cfg) == "polars":
            try:
                wide = _wide_from_db(con, "adj_close", tickers, start, end,
                                     ffill=False, drop_allna=True)
                if wide is not None:
                    return wide
                return pd.DataFrame()
            except Exception:
                pass  # degrade to the pandas path
        q = f"""
            SELECT date, ticker, adj_close FROM prices
            WHERE ticker IN ({_TICKER_LIST}) AND {_WEEKDAY}
        """
        params: list = [list(tickers)]
        if start:
            q += " AND date >= CAST(? AS DATE)"
            params.append(start)
        if end:
            q += " AND date <= CAST(? AS DATE)"
            params.append(end)
        df = con.execute(q, params).fetchdf()
    finally:
        con.close()
    if df.empty:
        return pd.DataFrame()
    wide = df.pivot(index="date", columns="ticker", values="adj_close")
    return wide.dropna(how="all")


def close_matrix(tickers: list[str], start: str | None = None,
                 end: str | None = None, cfg: dict | None = None) -> pd.DataFrame:
    cfg = resolve_config(cfg)
    end = _effective_end(end)   # AsOf look-ahead guard
    wide = _panel_matrix("close", tickers, start, end, cfg)
    if wide is not None:
        return wide
    con = _connect_ro(cfg)
    if con is None:
        return pd.DataFrame()
    try:
        if panel_engine(cfg) == "polars":
            try:
                wide = _wide_from_db(con, "close", tickers, start, end,
                                     ffill=False, drop_allna=True)
                if wide is not None:
                    return wide
                return pd.DataFrame()
            except Exception:
                pass  # degrade to the pandas path
        q = f"""
            SELECT date, ticker, close FROM prices
            WHERE ticker IN ({_TICKER_LIST}) AND {_WEEKDAY}
        """
        params: list = [list(tickers)]
        if start:
            q += " AND date >= CAST(? AS DATE)"
            params.append(start)
        if end:
            q += " AND date <= CAST(? AS DATE)"
            params.append(end)
        df = con.execute(q, params).fetchdf()
    finally:
        con.close()
    if df.empty:
        return pd.DataFrame()
    return df.pivot(index="date", columns="ticker", values="close").dropna(how="all")


def store_min_date(cfg: dict | None = None) -> str | None:
    """First date in the price store (ISO), None when unavailable."""
    con = _connect_ro(cfg)
    if con is None:
        return None
    try:
        v = con.execute("SELECT MIN(date) FROM prices").fetchone()[0]
    except duckdb.Error:
        return None
    finally:
        con.close()
    return None if v is None else str(pd.Timestamp(v).date())


def latest_quotes(tickers: list[str], cfg: dict | None = None) -> pd.DataFrame:
    """Latest quote per ticker: marts.quotes_latest first, raw view fallback."""
    cfg = resolve_config(cfg)
    con = _connect_ro(cfg)
    if con is None:
        return pd.DataFrame()
    try:
        try:
            q = f"""
                SELECT ticker, date, close, adj_close, volume
                FROM marts.quotes_latest
                WHERE ticker IN ({_TICKER_LIST})
                ORDER BY ticker
            """
            df = con.execute(q, [list(tickers)]).fetchdf()
            if not df.empty:
                return df
        except duckdb.Error:
            pass  # marts not built yet - fall back to raw
        q = f"""
            WITH ranked AS (
                SELECT *, ROW_NUMBER() OVER (PARTITION BY ticker ORDER BY date DESC) rn
                FROM prices WHERE ticker IN ({_TICKER_LIST}) AND {_WEEKDAY}
            )
            SELECT ticker, date, close, adj_close, volume FROM ranked WHERE rn = 1
            ORDER BY ticker
        """
        return con.execute(q, [list(tickers)]).fetchdf()
    finally:
        con.close()


def price_history(ticker: str, start: str | None = None, end: str | None = None,
                  cfg: dict | None = None) -> pd.DataFrame:
    cfg = resolve_config(cfg)
    end = _effective_end(end)   # AsOf look-ahead guard
    con = _connect_ro(cfg)
    if con is None:
        return pd.DataFrame()
    try:
        q = f"SELECT * FROM prices WHERE ticker = ? AND {_WEEKDAY}"
        params: list = [ticker]
        if start:
            q += " AND date >= CAST(? AS DATE)"
            params.append(start)
        if end:
            q += " AND date <= CAST(? AS DATE)"
            params.append(end)
        q += " ORDER BY date"
        return con.execute(q, params).fetchdf()
    finally:
        con.close()


def get_risk_free(start: str | None = None, end: str | None = None,
                  monthly: bool = False,
                  cfg: dict | None = None) -> pd.Series | None:
    """Per-period risk-free rate (decimal) from marts.risk_free_{daily,monthly};
    None when the mart is missing (dbt not run) or the store is locked."""
    cfg = resolve_config(cfg)
    end = _effective_end(end)   # AsOf look-ahead guard
    con = _connect_ro(cfg)
    if con is None:
        return None
    rel = "marts.risk_free_monthly" if monthly else "marts.risk_free_daily"
    try:
        q = f"SELECT date, rf FROM {rel}"
        params: list = []
        if start:
            q += " WHERE date >= CAST(? AS DATE)"
            params.append(start)
        if end:
            q += " AND date <= CAST(? AS DATE)" if start else " WHERE date <= CAST(? AS DATE)"
            params.append(end)
        df = con.execute(q, params).fetchdf()
    except duckdb.Error:
        return None
    finally:
        con.close()
    if df.empty:
        return None
    s = df.set_index("date")["rf"]
    s.index = pd.to_datetime(s.index)
    return s


def get_factor_history(factor_ids: list[str], start: str | None = None,
                       end: str | None = None,
                       cfg: dict | None = None) -> pd.DataFrame:
    """Long-format factor returns from marts.factors_daily (daily + monthly)."""
    cfg = resolve_config(cfg)
    end = _effective_end(end)   # AsOf look-ahead guard
    con = _connect_ro(cfg)
    if con is None:
        return pd.DataFrame()
    try:
        q = f"""
            SELECT date, factor_id, ret, frequency, source
            FROM marts.factors_daily
            WHERE factor_id IN ({_TICKER_LIST})
        """
        params: list = [list(factor_ids)]
        if start:
            q += " AND date >= CAST(? AS DATE)"
            params.append(start)
        if end:
            q += " AND date <= CAST(? AS DATE)"
            params.append(end)
        return con.execute(q, params).fetchdf()
    except duckdb.Error:
        return pd.DataFrame()
    finally:
        con.close()


def catalog_summary(cfg: dict | None = None) -> dict:
    from .store import read_root
    cfg = resolve_config(cfg)
    rroot = read_root(cfg)
    pdir = rroot / "prices" if rroot != data_dir(cfg) else prices_dir(cfg)
    uni_path = rroot / "meta" / "universe.parquet"
    uni = pd.read_parquet(uni_path) if uni_path.exists() else pd.DataFrame()
    if not any(pdir.glob("*.parquet")):
        return {
            "tickers": 0,
            "min_date": None,
            "max_date": None,
            "rows": 0,
            "universe_tickers": len(uni),
            "data_dir": str(data_dir(cfg)),
        }
    con = _connect_ro(cfg)
    if con is None:
        raise RuntimeError(
            "price parquet exists but catalog.db is missing or locked; "
            "run `alpha-engine build` (no concurrent dbt/MCP writes)")
    try:
        n_tickers = con.execute("SELECT COUNT(DISTINCT ticker) FROM prices").fetchone()[0]
        rng = con.execute("SELECT MIN(date), MAX(date), COUNT(*) FROM prices").fetchone()
    finally:
        con.close()
    return {
        "tickers": n_tickers,
        "min_date": str(rng[0]),
        "max_date": str(rng[1]),
        "rows": rng[2],
        "universe_tickers": len(uni),
        "data_dir": str(data_dir(cfg)),
    }


# Thresholds (warn_after, days) mirroring dbt_alpha/models/staging/schema.yml
_FRESHNESS_THRESHOLDS: dict[str, int] = {
    "prices": 4,
    "ust_yields_daily": 8,
    "cboe_vol_indices": 7,
    "ff_factors_daily": 45,
    "aqr_factors_monthly": 90,
    "jkp_factors_monthly": 400,
    "benchmarks": 4,
    "french_industries_daily": 45,
    "fred_series": 8,
    "earnings_dates": 120,
    "finra_short_interest": 45,
    "cftc_cot": 10,
    "macro_sentiment": 60,
    "fomc_calendar": 60,
    "pageviews_monthly": 60,
    "globalq_factors": 400,
    "thematic_factors_daily": 8,
}

_PARQUET_DIRS: dict[str, str] = {
    "prices": "prices/*.parquet",
    "benchmarks": "benchmarks/*.parquet",
    "ff_factors_daily": "factors/ff_factors_daily.parquet",
    "thematic_factors_daily": "factors/thematic_factors_daily.parquet",
    "aqr_factors_monthly": "factors/aqr_factors_monthly.parquet",
    "jkp_factors_monthly": "factors/jkp_factors_monthly.parquet",
    "ust_yields_daily": "factors/ust_yields_daily.parquet",
    "fred_series": "factors/fred_series.parquet",
    "cboe_vol_indices": "ext/cboe_vol_indices.parquet",
    "cftc_cot": "ext/cftc_cot.parquet",
    "earnings_dates": "ext/earnings_dates.parquet",
    "finra_short_interest": "ext/finra_short_interest.parquet",
    "fomc_calendar": "ext/fomc_calendar.parquet",
    "french_industries_daily": "ext/french_industries_daily.parquet",
    "globalq_factors": "ext/globalq_factors.parquet",
    "macro_sentiment": "ext/macro_sentiment.parquet",
    "pageviews_monthly": "ext/pageviews_monthly.parquet",
    "companyfacts": "fundamentals/companyfacts.parquet",
    "form4_transactions": "fundamentals/form4_transactions.parquet",
    "thirteenf_holdings": "fundamentals/thirteenf_holdings.parquet",
}

_MART_DATE_TABLES: tuple[str, ...] = (
    "marts.returns_daily",
    "marts.factors_daily",
    "marts.risk_free_daily",
)


def freshness_report(cfg: dict | None = None,
                     as_of: pd.Timestamp | None = None) -> dict:
    """Per-dataset staleness digest for agents and ops.

    Combines parquet max(date) (or file mtime when no date column is
    queryable) with dbt warn_after thresholds. Verdicts: OK (within
    threshold), STALE (beyond), EMPTY (no rows / no file). JSON-serializable.
    """
    import datetime as _dt
    import glob as _glob
    import json as _json
    import os as _os

    from .store import read_root
    cfg = resolve_config(cfg)
    root = read_root(cfg)
    today = (as_of or pd.Timestamp.now()).normalize()

    datasets: dict[str, dict] = {}

    def _max_date_from_parquet(path: str) -> pd.Timestamp | None:
        try:
            df = pd.read_parquet(path)
        except Exception:  # noqa: BLE001 - unreadable file
            return None
        if df.empty:
            return None
        if "date" in df.columns:
            return pd.to_datetime(df["date"]).max()
        if isinstance(df.index, pd.DatetimeIndex):
            # per-ticker price files store date as the parquet index
            return pd.Timestamp(df.index.max())
        return None

    for name, pattern in _PARQUET_DIRS.items():
        threshold = _FRESHNESS_THRESHOLDS.get(name)
        paths = sorted(_glob.glob(str(root / pattern)))
        if not paths:
            datasets[name] = {"latest": None, "days_stale": None,
                              "threshold": threshold, "verdict": "EMPTY"}
            continue
        if len(paths) == 1:
            latest = _max_date_from_parquet(paths[0])
        else:
            latest = None
            for p in paths:
                d = _max_date_from_parquet(p)
                if d is not None and (latest is None or d > latest):
                    latest = d
        if latest is None:
            # fall back to newest mtime (files without a date column)
            mtime = max(_os.path.getmtime(p) for p in paths)
            mt = pd.Timestamp(mtime, unit="s").normalize()
            datasets[name] = {
                "latest": str(mt.date()),
                "days_stale": int((today - mt).days),
                "threshold": threshold,
                "verdict": ("OK" if (today - mt).days
                            <= (threshold or 0) else "STALE"),
            }
            continue
        days = int((today - latest.normalize()).days)
        verdict = "OK" if days <= (threshold or 10_000) else "STALE"
        datasets[name] = {"latest": str(latest.date()), "days_stale": days,
                          "threshold": threshold, "verdict": verdict}

    # DuckDB marts (views over raw.parquet; cheap MAX queries)
    try:
        con = _connect_ro(cfg)
        try:
            for table in _MART_DATE_TABLES:
                short = table.split(".", 1)[1]
                try:
                    mx = con.execute(
                        f"SELECT MAX(date) FROM {table}").fetchone()[0]
                except duckdb.Error:
                    datasets[short] = {"latest": None, "days_stale": None,
                                       "threshold": None,
                                       "verdict": "EMPTY"}
                    continue
                if mx is None:
                    datasets[short] = {"latest": None, "days_stale": None,
                                       "threshold": None,
                                       "verdict": "EMPTY"}
                    continue
                latest = pd.Timestamp(mx)
                days = int((today - latest.normalize()).days)
                datasets[short] = {
                    "latest": str(latest.date()), "days_stale": days,
                    "threshold": _FRESHNESS_THRESHOLDS.get("prices"),
                    "verdict": "OK" if days <= 4 else "STALE",
                }
        finally:
            con.close()
    except duckdb.Error:
        pass  # catalog unavailable; parquet-derived entries still valid

    breaches = sorted(n for n, e in datasets.items()
                      if e["verdict"] == "STALE")
    n_stale = len(breaches)
    return {
        "as_of": str(today.date()),
        "datasets": datasets,
        "breaches": breaches,
        "summary": f"{n_stale} of {len(datasets)} datasets stale",
    }


def freshness_report_json(cfg: dict | None = None) -> str:
    """JSON string form of freshness_report (for MCP string-typed tools)."""
    import json as _json

    return _json.dumps(freshness_report(cfg), indent=1)
