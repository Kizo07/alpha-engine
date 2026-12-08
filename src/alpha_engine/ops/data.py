"""Data ops: status, instruments, prices, factors, LSE vendor data, PIT
rosters, cross-section, read-only SQL."""
from __future__ import annotations

import json

import pandas as pd

from ..core.ontology import (CrossSection, CrossSectionReturnsRequest,
                             EngineStatus, EngineStatusRequest, ErrorKind,
                             FactorHistory, GetFactorHistoryRequest,
                             GetLatestQuotesRequest,
                             GetLseFundamentalsRequest, GetLseHistoryRequest,
                             GetLseYieldsRequest, GetPriceHistoryRequest,
                             InstrumentRows, ListInstrumentsRequest,
                             LseFundamentals, LseHistory, LseYields,
                             MembersAsOf, OpError, PriceHistory, Quotes,
                             SqlRequest, SqlResult,
                             UniverseMembersAsOfRequest, fail, fail_json)
from ..core.registry import OpContext, op
from ._common import NO_LSE, lse_frame, lse_has_rows, members_payload

ALL = {"research", "spark", "admin"}


@op("get_factor_history", request=GetFactorHistoryRequest,
    response=FactorHistory, cost="light",
    example={"factors": "ff_mkt_rf,ff_smb", "limit": 3},
    brief="Factor returns (marts.factors_daily) for comma-separated "
          "factor_ids: ff_mkt_rf/smb/hml/rmw/cma/mom/st_rev/lt_rev, "
          "aqr_qmj_us/bab_us/hml_devil_us, jkp_<name>. AQR/JKP rows are "
          "month-end (frequency column).")
def get_factor_history(req: GetFactorHistoryRequest, ctx: OpContext) -> str:
    """Unified factor returns from marts.factors_daily for a comma-separated
    list of factor_ids (ff_mkt_rf, ff_smb, ff_hml, ff_rmw, ff_cma, ff_mom,
    ff_st_rev, ff_lt_rev, aqr_qmj_us, aqr_bab_us, aqr_hml_devil_us,
    jkp_<name> e.g. jkp_value, jkp_be_me). Daily factors have daily rows;
    AQR/JKP factors have month-end rows (frequency column marks them)."""
    from ..catalog import get_factor_history as _gfh
    ids = [s.strip().lower() for s in req.factors.split(",")
           if s.strip()][:50]
    if not ids:
        raise fail(ErrorKind.INVALID_PARAM, "Provide at least one factor_id.")
    df = _gfh(ids, start=req.start, end=req.end)
    if df.empty:
        raise fail(ErrorKind.NOT_FOUND,
                   "No factor data (marts not built or unknown ids). "
                   "Run `alpha-engine factors refresh` then "
                   "`alpha-engine build`.")
    df = df.sort_values(["factor_id", "date"]).groupby(
        "factor_id", group_keys=False).tail(
        max(1, min(req.limit, 5000))).copy()
    df["date"] = df["date"].astype(str)
    return df.to_json(orient="records", indent=2)


def status_payload(include_marts_freshness: bool = True,
                   cfg: dict | None = None) -> dict:
    """`engine_status` / CLI `status` body (the CLI omits marts and
    freshness). Freshness is measured against the real wall clock (the
    one legitimate clock read; `engine_status` is never cached)."""
    from .. import __version__
    from ..catalog import catalog_summary
    from ..config import check_storage_budget, resolve_config
    cfg = resolve_config(cfg)
    try:
        summary = catalog_summary(cfg)
    except Exception as e:
        if not include_marts_freshness:
            raise
        summary = {"error": str(e)}
    if not include_marts_freshness:
        return {"version": __version__, "catalog": summary,
                "storage": check_storage_budget(cfg)}
    try:
        from ..datasets import marts_summary
        marts = marts_summary(cfg)
    except Exception as e:
        marts = {"error": str(e)}
    try:
        from ..catalog import freshness_report
        fresh = freshness_report(cfg)
    except Exception as e:  # noqa: BLE001 - status must never hard-fail
        fresh = {"error": str(e), "breaches": [], "summary": "unavailable"}
    return {
        "version": __version__,
        "catalog": summary,
        "marts": marts,
        "storage": check_storage_budget(cfg),
        "freshness": fresh,
    }


@op("engine_status", request=EngineStatusRequest, response=EngineStatus,
    cost="light", cacheable=False, profiles=ALL,
    brief="Engine version, local data/marts summary, storage use and a "
          "per-dataset FRESHNESS digest (stale list). Call first.")
def engine_status(req: EngineStatusRequest, ctx: OpContext) -> str:
    """Overall engine status: version, local data summary, marts, storage budget use,
    plus a per-dataset FRESHNESS digest (latest date, days stale, threshold, verdict)
    with an explicit list of stale datasets. Call first; check freshness before
    trusting any numbers."""
    return json.dumps(status_payload(cfg=ctx.cfg), default=str, indent=2)


@op("list_instruments", request=ListInstrumentsRequest,
    response=InstrumentRows, cost="light",
    example={"query": "bank", "limit": 5})
def list_instruments(req: ListInstrumentsRequest, ctx: OpContext) -> str:
    """List tradable instruments (S&P500 universe) with name and sector.
    Optionally filter by ticker/name substring via `query`."""
    from ._common import require_universe
    uni = require_universe()
    query = req.query
    if query:
        mask = uni["ticker"].str.contains(query.upper(), na=False) | \
            uni["name"].str.contains(query, case=False, na=False)
        uni = uni[mask]
    out = uni[["ticker", "name", "gics_sector"]].head(req.limit)
    return out.to_json(orient="records", indent=2)


@op("get_price_history", request=GetPriceHistoryRequest,
    response=PriceHistory, cost="light",
    example={"symbol": "AAPL", "limit": 5})
def get_price_history(req: GetPriceHistoryRequest, ctx: OpContext) -> str:
    """Daily OHLCV history for one symbol (local data).
    start/end as YYYY-MM-DD. Returns the last `limit` rows."""
    from ..catalog import price_history
    df = price_history(req.symbol.strip().upper(), start=req.start,
                       end=req.end)
    if df.empty:
        raise fail(ErrorKind.NOT_FOUND, f"No local data for {req.symbol}.")
    df = df.tail(max(1, min(req.limit, 5000))).copy()
    df["date"] = df["date"].astype(str)
    return df.to_json(orient="records", indent=2)


@op("get_latest_quotes", request=GetLatestQuotesRequest, response=Quotes,
    cost="light", example={"symbols": "AAPL,MSFT"})
def get_latest_quotes(req: GetLatestQuotesRequest, ctx: OpContext) -> str:
    """Latest close/adj close/volume for a comma-separated list of symbols."""
    from ..catalog import latest_quotes
    ticks = [s.strip().upper() for s in req.symbols.split(",")
             if s.strip()][:500]
    df = latest_quotes(ticks)
    if df.empty:
        raise fail(ErrorKind.NOT_FOUND, "No local data for these symbols.")
    df = df.head(max(1, req.limit)).copy()
    df["date"] = df["date"].astype(str)
    return df.to_json(orient="records", indent=2)


@op("get_lse_history", request=GetLseHistoryRequest, response=LseHistory,
    cost="light", example={"symbol": "AAPL", "start": "2024-01-02",
                           "end": "2024-01-31"},
    brief="Vendor (LSE) daily OHLCV candles for any vendor symbol, back to "
          "2003. Last `limit` rows.")
def get_lse_history(req: GetLseHistoryRequest, ctx: OpContext) -> str:
    """Daily vendor (LSE) OHLCV candles for one symbol, full depth to 2003.

    Unlike get_price_history (S&P500/yfinance leg), this covers whatever the
    vendor carries. start/end as YYYY-MM-DD. Returns the last `limit` rows.
    """
    if not lse_has_rows("stocks_daily.parquet"):
        raise fail(ErrorKind.DATA_UNAVAILABLE, NO_LSE)
    sym = req.symbol.strip().upper()
    df = lse_frame("stocks_daily.parquet", "ticker", sym)
    if df.empty:
        raise fail(ErrorKind.NOT_FOUND, f"No LSE data for {req.symbol}.")
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    # Calendar read defence (roadmap 0.2): landing is gated at ingest,
    # but never serve a vendor weekend bar from a legacy parquet.
    df = df[df["date"].dt.weekday < 5]
    if req.start:
        df = df[df["date"] >= pd.Timestamp(req.start)]
    if req.end:
        df = df[df["date"] <= pd.Timestamp(req.end)]
    df = df.sort_values("date").tail(max(1, min(req.limit, 5000))).copy()
    df["date"] = df["date"].dt.strftime("%Y-%m-%d")
    return df.to_json(orient="records", indent=2)


@op("get_lse_yields", request=GetLseYieldsRequest, response=LseYields,
    cost="light", example={"symbols": "US10Y", "limit": 5})
def get_lse_yields(req: GetLseYieldsRequest, ctx: OpContext) -> str:
    """Daily government-bond yield series (percent) for comma-separated
    tenor codes, e.g. "US10Y,US2Y,DE10Y,UK10Y,JP10Y".
    start/end as YYYY-MM-DD. Returns the last `limit` rows."""
    df = lse_frame("yields_daily.parquet")
    if df.empty:
        raise fail(ErrorKind.DATA_UNAVAILABLE, NO_LSE)
    syms = [s.strip().upper() for s in req.symbols.split(",") if s.strip()]
    df = df[df["symbol"].isin(syms)].copy()
    if df.empty:
        raise fail(ErrorKind.NOT_FOUND, f"No LSE data for {req.symbols}.")
    df["date"] = pd.to_datetime(df["date"])
    if req.start:
        df = df[df["date"] >= pd.Timestamp(req.start)]
    if req.end:
        df = df[df["date"] <= pd.Timestamp(req.end)]
    df = df.sort_values(["symbol", "date"]).groupby("symbol").tail(
        max(1, min(req.limit, 5000))).copy()
    df["date"] = df["date"].dt.strftime("%Y-%m-%d")
    return df.to_json(orient="records", indent=2)


@op("get_lse_fundamentals", request=GetLseFundamentalsRequest,
    response=LseFundamentals, cost="light",
    example={"symbol": "AAPL", "report_type": "income", "limit": 5})
def get_lse_fundamentals(req: GetLseFundamentalsRequest, ctx: OpContext) -> str:
    """Vendor financial-statement rows (long format: metric/val) for one
    symbol. report_type: "" (all) or income|balance|cashflow.
    Returns the last `limit` rows."""
    if not lse_has_rows("fundamentals_reports.parquet"):
        raise fail(ErrorKind.DATA_UNAVAILABLE, NO_LSE)
    sym = req.symbol.strip().upper()
    df = lse_frame("fundamentals_reports.parquet", "symbol", sym).copy()
    if req.report_type.strip():
        df = df[df["report_type"] == req.report_type.strip().lower()]
    if df.empty:
        raise fail(ErrorKind.NOT_FOUND, f"No LSE data for {req.symbol}.")
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df = df.sort_values(["date", "metric"]).tail(
        max(1, min(req.limit, 2000))).copy()
    return df.to_json(orient="records", indent=2)


@op("universe_members_as_of", request=UniverseMembersAsOfRequest,
    response=MembersAsOf, cost="light", pit="fallback_with_warning",
    example={"as_of": "2010-06-30"},
    brief="Point-in-time S&P 500 roster on `as_of` (default today) from "
          "the 1996->present intervals (survivorship-free): JSON {as_of, "
          "universe_basis, pit_covered, pit_tail_provisional, n, tickers}. "
          "Uncovered dates fall back to the snapshot with a warning; "
          "disclose provisional tails.")
def universe_members_as_of(req: UniverseMembersAsOfRequest, ctx: OpContext) -> str:
    """Point-in-time S&P 500 membership for `as_of` (YYYY-MM-DD, default today).

    Survivorship-bias-free: members come from the historical membership
    intervals (1996->present), NOT the current snapshot. Use this for any
    historical selection — backtest universes, as-of factor exposures,
    "what was in the index on date X" questions.
    Returns JSON: {as_of, universe ("sp500-pit" or snapshot fallback),
    universe_basis, pit_covered, pit_tail_provisional,
    pit_observed_end, pit_extended_to, n, tickers: [...]}. When
    `pit_tail_provisional` is true the date lies in the censored
    extension past `pit_observed_end` and the roster must be disclosed
    as provisional.
    """
    from ..universe import members_on
    as_of = req.as_of
    try:
        df = members_on(as_of)
    except FileNotFoundError as e:
        # Neither intervals nor the snapshot universe is built: return
        # the stamped JSON contract, never a traceback string.
        raise fail_json(ErrorKind.DATA_UNAVAILABLE, {
            "as_of": as_of, "universe": "unavailable",
            "universe_basis": "unavailable", "pit_covered": False,
            "pit_tail_provisional": False, "pit_observed_end": None,
            "pit_extended_to": None,
            "n": 0, "tickers": [],
            "error": f"universe unavailable: {e}",
            "warning": ("Build intervals via scripts/build_universe.py "
                        "(fetch_universe_pit) and the snapshot via "
                        "refresh_data before querying membership."),
        }) from None
    return json.dumps(members_payload(df, as_of))


@op("cross_section_returns", request=CrossSectionReturnsRequest,
    response=CrossSection, cost="heavy", pit="none",
    example={"days": 5, "date": "2024-06-28"},
    brief="N-day returns of every locally priced name on `date` (default "
          "latest): JSON {as_of, n_stocks, gini, ret_mean/median/p10/p90, "
          "returns}. Basis prices-availability (pit_covered=false), not "
          "PIT membership.")
def cross_section_returns(req: CrossSectionReturnsRequest, ctx: OpContext) -> str:
    """Cross-sectional returns for the whole local universe (the batch
    operation get_price_history cannot do).

    Args:
        days: return horizon in trading days (1 = daily return).
        date: as-of date YYYY-MM-DD (default: latest date in the store).
        universe: optional comma-separated ticker filter (default: all).

    Returns JSON: {as_of, universe_basis, pit_covered, n_stocks, gini,
    ret_mean/median/p10/p90, returns: [{ticker, close, prev_close,
    ret_Nd}]}. `gini` is the Gini coefficient of the cross-section of
    returns (0 = perfectly equal, higher = more concentrated). This is
    the tool for market-breadth / concentration / cross-section
    questions. Basis disclosure: the cross-section is every name with
    local prices on the date (`universe_basis="prices-availability"`,
    `pit_covered=false`) — not point-in-time index membership; do not
    quote historical breadth as a PIT roster.
    """
    import duckdb as _duckdb
    import numpy as np

    from ..catalog import _connect_ro

    date, universe = req.date, req.universe
    horizon = max(1, min(int(req.days), 250))
    cfg = ctx.cfg
    con = _connect_ro(cfg)
    if con is None:
        raise fail_json(ErrorKind.DATA_UNAVAILABLE,
                        {"error": "catalog unavailable"})

    ticks: list[str] = []
    if universe:
        ticks = [s.strip().upper() for s in universe.split(",") if s.strip()]
    wd = "extract(dow from cast(date as date)) not in (0, 6)"
    # Session calendar = distinct weekday store dates (all names), so the
    # horizon is N sessions regardless of the ticker filter. `now` is the
    # last session <= date (or the latest), `prev` the session `horizon`
    # sessions before it. Ticker filter is one bound list parameter.
    q = f"""
        WITH cal AS (
            SELECT DISTINCT date FROM prices
            WHERE {wd} {"AND date <= CAST(? AS DATE)" if date else ""}
            ORDER BY date DESC LIMIT {horizon + 1}
        ),
        ends AS (SELECT MAX(date) AS d_now, MIN(date) AS d_prev,
                        COUNT(*) AS n FROM cal),
        pair AS (
            SELECT p.ticker, p.date, p.adj_close
            FROM prices p, ends
            WHERE p.date IN (ends.d_now, ends.d_prev) AND ends.n = {horizon + 1}
              {"AND p.ticker IN (SELECT unnest(CAST(? AS VARCHAR[])))"
               if ticks else ""}
        ),
        piv AS (
            SELECT ticker,
                MAX(CASE WHEN date = (SELECT d_now FROM ends) THEN adj_close END) AS close_now,
                MAX(CASE WHEN date = (SELECT d_prev FROM ends) THEN adj_close END) AS close_prev
            FROM pair GROUP BY ticker
        )
        SELECT ticker, close_now, close_prev, (SELECT d_now FROM ends) AS d_now
        FROM piv
        WHERE close_now IS NOT NULL AND close_prev IS NOT NULL AND close_prev > 0
        ORDER BY ticker
    """
    params: list = ([date] if date else []) + ([ticks] if ticks else [])
    try:
        df = con.execute(q, params).fetchdf()
    except _duckdb.Error as e:
        raise fail_json(ErrorKind.INTERNAL,
                        {"error": f"query failed: {e}"}) from None
    finally:
        con.close()

    if df.empty:
        raise fail_json(ErrorKind.NOT_FOUND,
                        {"error": "no data for the requested date/universe"})

    rets = (df["close_now"] / df["close_prev"] - 1.0).astype(float)
    df = df.assign(ret=rets)

    # Gini coefficient of the cross-section of returns. The classic formula
    # assumes non-negative values; signed returns can make the rank-sum form
    # negative/misleading, so compute it on shifted-to-positive magnitudes
    # (|return - min| style) which measures *dispersion* of the cross-section
    # regardless of the sign of the mean. Documented in the tool contract.
    r = rets.to_numpy()
    n = len(r)
    shifted = r - r.min() + 1e-12  # all strictly positive now
    shifted.sort()
    cum = np.cumsum(shifted)
    gini = float((n + 1 - 2 * (cum / cum[-1]).sum()) / n) if n > 0 else None

    # latest actual session in the queried window (for the default path)
    as_of = date if date is not None else \
        str(pd.Timestamp(df["d_now"].iloc[0]).date())

    return json.dumps({
        "as_of": as_of,
        "universe_basis": "prices-availability",
        "pit_covered": False,
        "days": horizon,
        "n_stocks": n,
        "gini": gini,
        "ret_mean": float(r.mean()),
        "ret_median": float(np.median(r)),
        "ret_p10": float(np.percentile(r, 10)),
        "ret_p90": float(np.percentile(r, 90)),
        "returns": [
            {"ticker": row.ticker,
             "close": float(row.close_now),
             "prev_close": float(row.close_prev),
             f"ret_{horizon}d": float(row.ret)}
            for row in df.itertuples()
        ],
    })


_SQL_KINDS = {"rejected": ErrorKind.SANDBOX_REFUSED,
              "timeout": ErrorKind.TIMEOUT,
              "query_error": ErrorKind.INVALID_PARAM,
              "unavailable": ErrorKind.DATA_UNAVAILABLE}


@op("sql", request=SqlRequest, response=SqlResult, cost="heavy",
    example={"query": "SELECT ticker, count(*) AS n FROM prices "
                      "GROUP BY 1 ORDER BY 1 LIMIT 3"},
    brief="Read-only DuckDB SQL over the pinned snapshot's catalog (raw "
          "views, staging.*, marts.*). One SELECT/WITH/DESCRIBE/SHOW/"
          "EXPLAIN/SUMMARIZE statement; no file/network/ATTACH/COPY/SET. "
          "Returns JSON {snapshot_id, columns, rows, row_count, truncated}; "
          "max_rows <= 5000, timeout_s <= 120. Start with 'SHOW TABLES'.")
def sql(req: SqlRequest, ctx: OpContext) -> str:
    """Read-only SQL (DuckDB dialect) over the pinned data snapshot's
    catalog: raw views (prices, benchmarks, universe, lse_*, ff_*, ...),
    staging.* and marts.* tables. One SELECT / WITH / DESCRIBE / SHOW /
    EXPLAIN / SUMMARIZE statement; no file, network, ATTACH, COPY, SET or
    extension access. Returns JSON {snapshot_id, columns [{name, type}],
    rows (lists), row_count, truncated}; at most max_rows rows (default
    1000, cap 5000), interrupted after timeout_s (cap 120). Start with
    'SHOW TABLES' or 'DESCRIBE prices'."""
    from ..sql_sandbox import sql_json
    out = sql_json(req.query, max_rows=req.max_rows, timeout_s=req.timeout_s)
    if '"error"' in out:
        doc = json.loads(out)
        if isinstance(doc, dict) and "error" in doc:
            raise OpError(_SQL_KINDS.get(doc.get("kind"), ErrorKind.INTERNAL),
                          str(doc["error"]), render="json", text=out)
    return out
