"""London Strategic Edge (LSE) daily ingest: stocks + yields + fundamentals.

New extension sources (CLI: ``alpha-engine ext refresh --source X``)::

    lse_stocks_daily   daily 1d OHLCV candles per universe ticker
    lse_yields_daily   daily government-bond yield series
    lse_fundamentals   financial_reports (incremental) + snapshots
                       (stock_fundamentals, company_profiles) + dividends/splits
    lse_insider        insider transactions, daily incremental slice
                       (LSE's closest holdings-adjacent feed; it is NOT 13F
                       institutional holdings — ``thirteenf`` stays canonical)

Conventions match the rest of the ext layer: pure parsers (offline-testable),
guarded writes (a failed run never destroys an existing parquet), incremental
with overlap, polite rate limiting under the 200 calls/min key cap.

Bounded runs (F16). The fetch engine (``sources/lse_*.yaml``, kind
``lse``) runs every builder below under one run state:

* wall-clock budget per source (``ext_data.lse.budget_s.<source>``); when
  it runs out the walk stops, partial results are merged and written, and
  the source then reports failure so the refresh contract shows it;
* fail-fast HTTP: only 429 / 5xx / network errors are retried (429 honours
  ``Retry-After``); any other 4xx fails the request immediately;
* endpoint circuit breaker: ``410 Gone`` (or 401/403) kills the endpoint
  for the rest of the run after ONE call; 25 consecutive client errors or
  5 consecutive retry-exhausted failures do the same;
* stalest-first ordering, so a budget-truncated walk still converges;
* fundamentals rotation: the per-ticker reports / splits / snapshot
  top-up walks cover ``1/fundamentals_rotation_days`` of the universe per
  day (dividends stay daily: ``adj_close`` depends on them).

This module keeps the vault protocol (cursor paging, day slices), the
pure parsers and the builders; retry/breaker/throttle/budget live in
:mod:`alpha_engine.fetch.client`, shared with every other source.

Before this, ``/ref/financial_reports`` answering 410 for every symbol cost
503 x 3 x 4 attempts with 1+2+4+8 s backoff = ~6.3 h of sleep per run.
Normal daily cost is now ~1,100 calls (~10 min at the throttle).

Authentication: the key is NEVER stored in this repo. :func:`load_lse_key`
reads ``LSE_API_KEY`` from the environment, falling back to the file named
by ``LSE_API_KEY_FILE`` and then ``data_keys.txt`` next to the checkout
(``<repo>/../data_keys.txt``, outside the repo by location).
"""

from __future__ import annotations

import json
import logging
import os
import zlib
from pathlib import Path

import pandas as pd

from ..config import data_dir
from ..fetch.client import Skip as LseSkip
from ..fetch.engine import fatal

logger = logging.getLogger(__name__)

LSE_BASE = "https://api.londonstrategicedge.com/vault"

LSE_SOURCE_NAMES = [
    "lse_stocks_daily",
    "lse_yields_daily",
    "lse_fundamentals",
    "lse_insider",
]

def _key_files() -> list[Path]:
    """Candidate key files: ``$LSE_API_KEY_FILE``, then ``data_keys.txt``
    next to the checkout (outside the repo)."""
    from ..config import ROOT

    out = []
    env = os.environ.get("LSE_API_KEY_FILE", "").strip()
    if env:
        out.append(Path(env).expanduser())
    out.append(ROOT.parent / "data_keys.txt")
    return out

_DEFAULT_YIELDS = ["US10Y", "US2Y", "US30Y", "US5Y", "DE10Y", "UK10Y",
                   "JP10Y"]
_REPORT_TYPES = ["income", "balance", "cashflow"]


def _rotation(syms: list[str], days: int, explicit: bool) -> list[str]:
    """Stable 1/days slice of the universe for today (all if explicit)."""
    if explicit or days <= 1:
        return list(syms)
    today = pd.Timestamp.today().toordinal() % days
    return [s for s in syms if zlib.crc32(s.encode()) % days == today]


def _stalest_first(syms: list[str], have: dict) -> list[str]:
    """Never-fetched first, then oldest own max date (budget fairness)."""
    floor = pd.Timestamp.min
    return sorted(syms, key=lambda s: (s in have,
                                       pd.Timestamp(have.get(s, floor))))


# ---------------------------------------------------------------- key + http

def load_lse_key(cfg: dict | None = None) -> str:
    """Return the LSE API key without ever logging or persisting it."""
    key = os.environ.get("LSE_API_KEY", "").strip()
    if key:
        return key
    for cand in _key_files():
        try:
            text = Path(cand).read_text()
        except OSError:
            continue
        for line in text.splitlines():
            line = line.strip()
            if line.startswith("lse_live_"):
                return line
    raise RuntimeError(
        "LSE API key not found: set LSE_API_KEY, or LSE_API_KEY_FILE / "
        "<repo>/../data_keys.txt holding an lse_live_... line")


def _lse_get(ctx, path: str, params: dict | None = None) -> list | dict:
    """GET one vault endpoint through the engine client (endpoint = the
    vault path, for the circuit breaker); returns decoded JSON."""
    return ctx.get_json(LSE_BASE + path, params=params or {}, endpoint=path)


def _cursor_of(row: dict) -> str | None:
    for k in ("ts", "datetime", "date", "transaction_date"):
        v = row.get(k)
        if v:
            return str(v)
    return None


def _start_of(cursor: str) -> str:
    """Render a row cursor as a vault-accepted ``start`` value.

    The vault rejects space-form and microsecond datetimes (400), so
    emit ``YYYY-MM-DD`` or ``YYYY-MM-DDTHH:MM:SS`` (T separator, no
    micros). Day-chunked callers already pass date-only strings.
    """
    head = cursor.strip()[:19].replace(" ", "T")
    return head[:-9] if head.endswith("T00:00:00") else head


def _query(ctx, path: str, params: dict | None = None,
           page_limit: int = 5000, chunk_by_day: bool = False) -> list[dict]:
    """Follow one query endpoint through all pages (order=asc).

    The vault treats ``start`` as INCLUSIVE, so the boundary row is
    skipped on every page after the first (exclusive-cursor paging) and
    a no-progress page stops the walk. ``chunk_by_day`` splits the range
    into single-day slices first — required when many rows share one
    cursor value (e.g. insider filings on the same transaction_date).
    """
    if chunk_by_day:
        return _query_by_day(ctx, path, params or {}, page_limit)
    out: list[dict] = []
    params = dict(params or {})
    params.setdefault("limit", page_limit)
    params.setdefault("order", "asc")
    prev_cursor: str | None = None
    while True:
        page = _lse_get(ctx, path, params)
        rows = page if isinstance(page, list) else page.get("rows", [])
        if not rows:
            break
        if prev_cursor is not None:
            rows = [r for r in rows
                    if (_cursor_of(r) or "") > prev_cursor]
            if not rows:  # boundary re-read with nothing new: done
                break
        out.extend(rows)
        if len(rows) < params["limit"]:
            break
        prev_cursor = _cursor_of(rows[-1])
        if prev_cursor is None:  # pragma: no cover - no paging cursor
            break
        params["start"] = _start_of(prev_cursor)
        if len(out) > 5_000_000:  # pragma: no cover - runaway guard
            raise RuntimeError(f"LSE paging runaway on {path}")
    return out


def _query_by_day(ctx, path: str, params: dict,
                  page_limit: int) -> list[dict]:
    """One day-slice per request between start (or 90d ago) and today."""
    out: list[dict] = []
    end_day = pd.Timestamp.today().normalize()
    start_raw = params.get("start")
    if start_raw:
        try:
            cur = pd.to_datetime(start_raw).normalize()
        except (TypeError, ValueError):
            cur = end_day - pd.Timedelta(days=90)
    else:
        cur = end_day - pd.Timedelta(days=90)
    end_raw = params.get("end")
    if end_raw:
        try:
            explicit_end = pd.to_datetime(end_raw).normalize()
            end_day = min(end_day, explicit_end)
        except (TypeError, ValueError):
            pass
    base = {k: v for k, v in params.items()
            if k not in ("start", "end")}
    while cur <= end_day:
        day = cur.date().isoformat()
        # NOTE: the vault treats `end` as EXCLUSIVE (verified live), so a
        # single-day slice is [day, day+1)
        nxt = (cur + pd.Timedelta(days=1)).date().isoformat()
        day_params = dict(base, start=day, end=nxt)
        out.extend(_query(ctx, path, day_params, page_limit,
                          chunk_by_day=False))
        cur += pd.Timedelta(days=1)
    return out


# ---------------------------------------------------------------- parsers

def parse_lse_candles(rows: list[dict], ticker: str) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=["ticker", "date", "open", "high",
                                     "low", "close", "volume"])
    out = pd.DataFrame({
        "ticker": ticker,
        "date": pd.to_datetime(df["ts"], format="mixed").dt.normalize(),
        "open": pd.to_numeric(df["open"], errors="coerce"),
        "high": pd.to_numeric(df["high"], errors="coerce"),
        "low": pd.to_numeric(df["low"], errors="coerce"),
        "close": pd.to_numeric(df["close"], errors="coerce"),
        "volume": pd.to_numeric(df.get("volume"), errors="coerce"),
    })
    out = out.dropna(subset=["date"])
    # Calendar filter (roadmap 0.2): drop non-trading Sat/Sun bars at the
    # landing-zone gate. Weekday (Mon=0..Fri=4) filter ships first; holiday
    # bars are a known residual until an `exchange_calendars` XNYS session
    # authority is adopted (follow-up, needs a separate dep decision).
    out = out[out["date"].dt.weekday < 5]
    return out.drop_duplicates("date").sort_values("date") \
        .reset_index(drop=True)


def parse_lse_series(rows: list[dict], symbol: str) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=["symbol", "date", "value"])
    out = pd.DataFrame({
        "symbol": symbol,
        "date": pd.to_datetime(df["date"], format="mixed").dt.normalize(),
        "value": pd.to_numeric(df["value"], errors="coerce"),
    })
    return out.dropna(subset=["date"]).drop_duplicates("date") \
        .sort_values("date").reset_index(drop=True)


def parse_lse_financial_reports(rows: list[dict]) -> pd.DataFrame:
    """Flatten /ref/financial_reports rows (JSON-string ``data``) to long."""
    recs: list[dict] = []
    for r in rows:
        try:
            data = json.loads(r.get("data") or "{}")
        except (json.JSONDecodeError, TypeError):
            continue
        for metric, val in data.items():
            if metric in ("date", "period", "symbol", "fiscalYear",
                          "reportedCurrency") or val is None:
                continue
            try:
                num = float(val)
            except (TypeError, ValueError):
                continue
            recs.append({
                "symbol": r.get("symbol"), "report_type": r.get(
                    "report_type"), "period": r.get("period"),
                "fiscal_year": str(r.get("fiscal_year") or ""),
                "date": r.get("date"), "metric": metric, "val": num,
            })
    df = pd.DataFrame(recs, columns=["symbol", "report_type", "period",
                                     "fiscal_year", "date", "metric",
                                     "val"])
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"], format="mixed")
    return df.drop_duplicates(
        subset=["symbol", "report_type", "period", "fiscal_year",
                "metric"]).reset_index(drop=True)


# ---------------------------------------------------------------- helpers

def _resolve_tickers(cfg: dict | None,
                     tickers: list[str] | None) -> list[str]:
    if tickers:
        return list(tickers)
    uni = data_dir(cfg) / "meta" / "universe.parquet"
    if not uni.exists():
        raise RuntimeError(
            "no tickers given and data/meta/universe.parquet is missing; "
            "run `alpha-engine refresh` first or pass --symbols")
    return sorted(pd.read_parquet(uni)["ticker"].astype(str).unique())


def _existing_max_date(path: Path) -> pd.Timestamp | None:
    if not path.exists():
        return None
    try:
        df = pd.read_parquet(path, columns=None)
    except Exception:  # noqa: BLE001 - corrupt/empty: full refetch
        return None
    for col in ("date", "transaction_date"):
        if col in df.columns and len(df):
            return pd.to_datetime(df[col]).max()
    return None


def _existing_max_per_key(path: Path, key_col: str,
                          date_col: str) -> dict[str, pd.Timestamp]:
    """New-ticker-safe incremental cursor: each symbol resumes from its
    OWN latest row. A global max would starve freshly added tickers to
    just the overlap window (verified live: 494 tickers x 5 rows)."""
    if not path.exists():
        return {}
    try:
        df = pd.read_parquet(path, columns=[key_col, date_col])
    except Exception:  # noqa: BLE001 - corrupt/empty: full refetch
        return {}
    if not len(df) or key_col not in df.columns \
            or date_col not in df.columns:
        return {}
    df[date_col] = pd.to_datetime(df[date_col])
    return df.groupby(key_col)[date_col].max().to_dict()


def lse_dir(cfg: dict | None = None) -> Path:
    d = data_dir(cfg) / "lse"
    d.mkdir(parents=True, exist_ok=True)
    return d


# ---------------------------------------------------------------- builders
# Each runs under the fetch engine (sources/lse_*.yaml): the returned frame
# is guarded-written to the dataset file; strict reporting turns a failed
# body, budget exhaustion or a dead endpoint into ok=False.

def _symbols(ctx) -> list[str]:
    try:
        return _resolve_tickers(ctx.cfg, ctx.tickers)
    except RuntimeError as e:     # no universe: fail before any write
        raise fatal(e)


def build_stocks_daily(ctx) -> pd.DataFrame:
    """Daily 1d candles for the universe, incremental with overlap."""
    syms = _symbols(ctx)
    lookback = int(ctx.setting("lookback_days", 7))
    out_path = ctx.out_path()
    run = ctx.run
    have = _existing_max_per_key(out_path, "ticker", "date")
    frames = []
    if out_path.exists():
        frames.append(pd.read_parquet(out_path))
    for sym in _stalest_first(syms, have):
        if run.stop("/candles"):
            break
        params = {"symbol": sym, "timeframe": "1d"}
        own_max = have.get(sym)
        if own_max is not None:
            params["start"] = (own_max - pd.Timedelta(
                days=lookback)).date().isoformat()
        # no own rows yet -> full history (no start bound)
        try:
            rows = _query(ctx, "/candles", params)
        except LseSkip:
            break
        except Exception as e:  # noqa: BLE001 - one bad symbol
            if "-" in sym:  # LSE uses dots: BRK-B -> BRK.B
                alt = dict(params, symbol=sym.replace("-", "."))
                try:
                    rows = _query(ctx, "/candles", alt)
                except Exception as e2:  # noqa: BLE001
                    logger.warning("lse stocks %s skipped: %s", sym,
                                   str(e2)[:150])
                    continue
            else:
                logger.warning("lse stocks %s skipped: %s", sym,
                               str(e)[:150])
                continue
        if rows:
            # stored under the universe (dash) ticker for clean joins
            frames.append(parse_lse_candles(rows, sym))
    if not frames:
        return pd.DataFrame(columns=["ticker", "date", "open", "high",
                                     "low", "close", "volume"])
    full = pd.concat(frames, ignore_index=True)
    full["date"] = pd.to_datetime(full["date"])
    # Filter-on-merge (roadmap 0.2): the existing parquet is concatenated
    # verbatim above, so without this the landing zone never self-heals
    # and pre-existing weekend bars survive every refresh.
    full = full[full["date"].dt.weekday < 5]
    # The vault stamps candles in UTC: an evening (CST) run sees a partial
    # bar dated tomorrow. Never land a bar for a session that has not
    # happened yet locally.
    cutoff = pd.Timestamp.today().normalize()
    if full["date"].dt.tz is not None:
        cutoff = cutoff.tz_localize(full["date"].dt.tz)
    full = full[full["date"] <= cutoff]
    # keep="last": the incremental overlap window exists to REFRESH recent
    # bars (vendor corrections, partial bars): the fresh row wins.
    full = full.drop_duplicates(subset=["ticker", "date"], keep="last")
    return full.sort_values(["ticker", "date"]).reset_index(drop=True)


def build_yields_daily(ctx) -> pd.DataFrame:
    """Daily government-bond yield series, incremental with overlap."""
    symbols = list(ctx.setting("yield_symbols", _DEFAULT_YIELDS))
    lookback = int(ctx.setting("lookback_days", 7))
    out_path = ctx.out_path()
    have = _existing_max_per_key(out_path, "symbol", "date")
    frames = []
    if out_path.exists():
        frames.append(pd.read_parquet(out_path))
    for sym in symbols:
        if ctx.run.stop("/series"):
            break
        params = {"symbol": sym}
        own_max = have.get(sym)
        if own_max is not None:
            params["start"] = (own_max - pd.Timedelta(
                days=lookback)).date().isoformat()
        try:
            rows = _query(ctx, "/series", params)
        except Exception as e:  # noqa: BLE001 - one bad symbol
            logger.warning("lse yields %s skipped: %s", sym, str(e)[:150])
            continue
        if rows:
            frames.append(parse_lse_series(rows, sym))
    if not frames:
        return pd.DataFrame(columns=["symbol", "date", "value"])
    full = pd.concat(frames, ignore_index=True)
    full["date"] = pd.to_datetime(full["date"])
    full = full.drop_duplicates(subset=["symbol", "date"], keep="last")
    return full.sort_values(["symbol", "date"]).reset_index(drop=True)


def build_fundamentals(ctx) -> pd.DataFrame:
    """Reports + snapshots + dividends/splits.

    Cadence: dividends are walked for every ticker daily (``adj_close``
    compounds them). Reports (quarterly data), splits (candles are already
    split-adjusted) and snapshot top-ups only walk today's rotation slice
    (``fundamentals_rotation_days``, default 7), so each ticker is
    refreshed weekly at ~1/7 of the daily call cost. Explicit ``tickers``
    disable the rotation. A failing snapshot/report endpoint does not
    abort the dividends walk. Side tables (dividends, splits, snapshot,
    profiles) are merged and written here; the reports frame is returned.
    """
    syms = _symbols(ctx)
    run = ctx.run
    todays = _rotation(syms, int(ctx.setting("rotation_days", 7)),
                       explicit=bool(ctx.tickers))
    main = ctx.out_path()
    base = main.parent
    base.mkdir(parents=True, exist_ok=True)     # side tables land here first

    def _per_symbol(endpoint: str, label: str, names: list[str],
                    extra: dict | None = None) -> list[dict]:
        got: list[dict] = []
        for sym in names:
            if run.stop(endpoint):
                break
            try:
                got.extend(_query(ctx, endpoint,
                                  {"symbol": sym, **(extra or {})}))
            except LseSkip:
                break
            except Exception as e:  # noqa: BLE001 - one bad symbol
                logger.warning("lse %s %s skipped: %s", label, sym,
                               str(e)[:150])
        return got

    # dividends first: the only per-ticker walk the price leg needs
    for name, endpoint, names in (
            ("dividends", "/ref/dividends", syms),
            ("splits", "/ref/stock_splits", todays)):
        got = _per_symbol(endpoint, name, names)
        if got:
            p = base / f"{name}.parquet"
            df = pd.DataFrame(got)
            if p.exists():
                df = pd.concat([pd.read_parquet(p), df], ignore_index=True)
            df.drop_duplicates().reset_index(drop=True).to_parquet(p)
    # snapshots: whole-table pull (one 5,000-row page; snapshot rows carry
    # no date cursor) + per-ticker top-up for today's slice; merged into
    # the stored snapshot so rotation never drops names
    for snap_path, endpoint in (
            (base / "fundamentals_snapshot.parquet", "/ref/stock_fundamentals"),
            (base / "company_profiles.parquet", "/ref/company_profiles")):
        got = []
        if not run.stop(endpoint):
            try:
                got = list(_query(ctx, endpoint, {}))
            except Exception as e:  # noqa: BLE001 - keep going
                logger.warning("lse snapshot %s failed: %s", endpoint,
                               str(e)[:150])
        present = {r.get("symbol") for r in got}
        got.extend(_per_symbol(endpoint, f"snapshot {endpoint}",
                               [s for s in todays if s not in present]))
        if got:
            df = pd.DataFrame(got)
            if snap_path.exists():
                df = pd.concat([pd.read_parquet(snap_path), df],
                               ignore_index=True)
            df.drop_duplicates(subset=["symbol"], keep="last") \
                .reset_index(drop=True).to_parquet(snap_path)
    # reports: no date filter on the endpoint -> full pull per ticker
    frames = []
    if main.exists():
        frames.append(pd.read_parquet(main))
    for rtype in ctx.setting("report_types", _REPORT_TYPES):
        rows = _per_symbol("/ref/financial_reports", f"reports/{rtype}",
                           todays, {"report_type": rtype})
        if rows:
            frames.append(parse_lse_financial_reports(rows))
    if not frames:
        return pd.DataFrame(columns=["symbol", "report_type", "period",
                                     "fiscal_year", "date", "metric", "val"])
    full = pd.concat(frames, ignore_index=True)
    return full.drop_duplicates(
        subset=["symbol", "report_type", "period", "fiscal_year",
                "metric"], keep="last").reset_index(drop=True)


def build_insider(ctx) -> pd.DataFrame:
    """Insider transactions, daily incremental slice (append + dedupe).

    NOTE: insider activity only -- NOT 13F institutional holdings.
    """
    tickers = ctx.tickers
    lookback = int(ctx.setting("lookback_days", 7))
    out_path = ctx.out_path()
    maxd = _existing_max_date(out_path)
    start = (maxd - pd.Timedelta(days=lookback)).date().isoformat() \
        if maxd is not None else None
    per_key = _existing_max_per_key(
        out_path, "symbol", "transaction_date") if tickers else {}
    frames = []
    if out_path.exists():
        frames.append(pd.read_parquet(out_path))
    for sym in (tickers or [None]):
        if ctx.run.stop("/ref/insider_trades"):
            break
        params = {}
        if sym:
            params["symbol"] = sym
        own_max = per_key.get(sym) if sym else None
        if own_max is not None:
            params["start"] = (own_max - pd.Timedelta(
                days=lookback)).date().isoformat()
        elif start:
            params["start"] = start
        try:
            # day-chunked: many filings share one transaction_date, which
            # inclusive-cursor paging cannot advance past
            rows = _query(ctx, "/ref/insider_trades", params,
                          chunk_by_day=True)
        except LseSkip:
            break
        except Exception as e:  # noqa: BLE001 - one bad slice
            logger.warning("lse insider %s skipped: %s", sym, str(e)[:150])
            continue
        if rows:
            frames.append(pd.DataFrame(rows))
    if not frames:
        return pd.DataFrame(columns=["symbol", "transaction_date",
                                     "form_type", "reporting_name",
                                     "securities_transacted", "price"])
    full = pd.concat(frames, ignore_index=True)
    if "transaction_date" in full.columns:
        full["transaction_date"] = pd.to_datetime(
            full["transaction_date"], format="mixed")
    return full.drop_duplicates().reset_index(drop=True)


# ---------------------------------------------------------------- entry points
def _run(source: str, cfg: dict | None, tickers=None) -> str:
    from ..fetch import run_source
    res = run_source(source, cfg, tickers=tickers)
    if not res.ok:
        raise RuntimeError(res.error)
    return res.path


def fetch_lse_stocks_daily(cfg: dict | None = None,
                           tickers: list[str] | None = None) -> str:
    return _run("lse_stocks_daily", cfg, tickers)


def fetch_lse_yields_daily(cfg: dict | None = None) -> str:
    return _run("lse_yields_daily", cfg)


def fetch_lse_fundamentals(cfg: dict | None = None,
                           tickers: list[str] | None = None) -> str:
    return _run("lse_fundamentals", cfg, tickers)


def fetch_lse_insider(cfg: dict | None = None,
                      tickers: list[str] | None = None) -> str:
    return _run("lse_insider", cfg, tickers)
