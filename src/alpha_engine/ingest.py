"""Yahoo/Stooq price leg + the ``prices`` source builder.

Every vendor call goes through the fetch engine context (``ctx``:
throttle, retry policy, landing zone); public functions keep their
historical signatures and build an ad-hoc context when called without
one. ``build_prices`` (``sources/prices.yaml``) dispatches the configured
leg: LSE candles (``ingest_lse``) or yfinance -> Stooq.
"""
from __future__ import annotations

import io
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

from .config import check_storage_budget, meta_dir, prices_dir, resolve_config

logger = logging.getLogger(__name__)

PRICE_COLS = ["open", "high", "low", "close", "adj_close", "volume",
              "dividends", "splits"]


def _normalize(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).lower().replace(" ", "_") for c in df.columns]
    df = df.rename(columns={"stock_splits": "splits"})
    for c in ["open", "high", "low", "close", "adj_close", "volume"]:
        if c not in df.columns:
            df[c] = float("nan")
    for c in ["dividends", "splits"]:
        if c not in df.columns:
            df[c] = 0.0
    df = df[PRICE_COLS]
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df.index.name = "date"
    out = df[~df.index.duplicated(keep="last")].dropna(subset=["close"]).sort_index()
    # Calendar filter (roadmap 0.2): drop Sat/Sun bars at this shared
    # Yahoo/Stooq normalize gate so every caller (full + incremental,
    # LSE fallback included) is protected even though the LSE leg has
    # its own gates. Weekday proxy only; holiday bars remain a
    # disclosed residual until an XNYS session authority is adopted.
    return out[out.index.weekday < 5]


def _ctx(ctx, cfg=None):
    if ctx is not None:
        return ctx
    from .fetch.engine import adhoc_context
    return adhoc_context("prices", cfg)


def normalize_yahoo(raw: pd.DataFrame | None, ticker: str) -> pd.DataFrame:
    """yfinance ``history()`` frame -> the prices-store shape (pure)."""
    if raw is None or raw.empty:
        raise ValueError("empty response")
    df = _normalize(raw)
    df.insert(0, "ticker", ticker)
    df.insert(1, "source", "yahoo")
    return df


def download_yahoo(ticker: str, period: str = "max", ctx=None) -> pd.DataFrame:
    raw = _ctx(ctx).yf(ticker, "history", period=period, auto_adjust=False,
                       actions=True)
    return normalize_yahoo(raw, ticker)


def parse_stooq_csv(raw: bytes, ticker: str) -> pd.DataFrame:
    df = pd.read_csv(io.StringIO(raw.decode("utf-8")))
    if df.empty or "close" not in df.columns:
        raise ValueError("stooq returned no data")
    df = df.rename(columns={"date": "Date"})
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.set_index("Date")
    out = pd.DataFrame({
        "open": df["open"], "high": df["high"], "low": df["low"],
        "close": df["close"], "adj_close": df["close"],
        "volume": df.get("volume", 0.0),
        "dividends": 0.0, "splits": 0.0,
    })
    out.insert(0, "ticker", ticker)
    out.insert(1, "source", "stooq")
    out = out.dropna(subset=["close"]).sort_index()
    # Calendar filter (roadmap 0.2): same weekday gate as `_normalize`
    # (Stooq bypasses it, building its frame directly).
    return out[pd.DatetimeIndex(out.index).weekday < 5]


def download_stooq(ticker: str, ctx=None) -> pd.DataFrame:
    url = f"https://stooq.com/q/d/l/?s={ticker.lower()}.us&i=d"
    return parse_stooq_csv(_ctx(ctx).get_bytes(url, endpoint="stooq"),
                           ticker)


def _download_with_fallback(ticker: str, retries: int, ctx=None) -> pd.DataFrame:
    ctx = _ctx(ctx)
    last_err = None
    for attempt in range(retries):
        try:
            return download_yahoo(ticker, ctx=ctx)
        except Exception as e:
            last_err = e
            logger.warning("yahoo download failed for %s (attempt %d/%d): %s",
                           ticker, attempt + 1, retries, e)
            time.sleep(1.5 * (attempt + 1))
    logger.info("falling back to stooq for %s", ticker)
    return download_stooq(ticker, ctx=ctx)


def _fetch_ticker_stats(ticker: str, ctx=None) -> dict:
    ctx = _ctx(ctx)
    try:
        price = float(ctx.yf(ticker, "fast_info").last_price)
    except Exception:
        price = float("nan")
    try:
        hist = ctx.yf(ticker, "history", period="3mo", auto_adjust=False)
        adv = float((hist["Close"] * hist["Volume"]).mean()) \
            if hist is not None and not hist.empty else float("nan")
    except Exception:
        adv = float("nan")
    return {"ticker": ticker, "last_price": price, "avg_dollar_volume": adv}


def ingest_ticker(ticker: str, cfg: dict | None = None,
                  ctx=None) -> pd.DataFrame:
    cfg = resolve_config(cfg)
    ctx = _ctx(ctx, cfg)
    path = prices_dir(cfg) / f"{ticker}.parquet"
    if path.exists():
        existing = pd.read_parquet(path)
        # Calendar filter (roadmap 0.2): heal legacy weekend rows already
        # on disk in memory; the merged write below persists the clean
        # frame (the catalog read path filters meanwhile).
        existing.index = pd.to_datetime(existing.index)
        existing = existing[existing.index.weekday < 5]
        if existing.empty:
            # all-weekend legacy file: nothing to merge onto, refetch
            merged = _download_with_fallback(
                ticker, cfg["ingest"]["retries"], ctx)
            merged.to_parquet(path)
            return merged
        last_date = pd.Timestamp(existing.index.max())
        lookback = cfg["ingest"]["incremental_lookback_days"]
        if (pd.Timestamp.now().normalize() - last_date).days <= 1:
            return existing
        start = (last_date - pd.Timedelta(days=lookback)).strftime("%Y-%m-%d")
        try:
            new = ctx.yf(ticker, "history", start=start, auto_adjust=False,
                         actions=True)
            new = _normalize(new)
            new.insert(0, "ticker", ticker)
            new.insert(1, "source", "yahoo")
        except Exception as e:
            logger.warning("incremental yahoo fetch failed for %s: %s", ticker, e)
            new = pd.DataFrame()
        if new.empty:
            try:
                new = download_stooq(ticker, ctx=ctx)
                logger.info("stooq fallback used for stale %s", ticker)
            except Exception as e:
                logger.warning("stooq fallback failed for %s: %s", ticker, e)
                new = pd.DataFrame()
        if new.empty:
            return existing
        if "source" not in existing.columns:
            existing = existing.assign(source="yahoo")
        merged = pd.concat([existing[~existing.index.isin(new.index)], new])
        merged = merged[~merged.index.duplicated(keep="last")].sort_index()
        merged = merged[merged.index.weekday < 5]
    else:
        merged = _download_with_fallback(ticker, cfg["ingest"]["retries"],
                                         ctx)
    merged.to_parquet(path)
    return merged


def ingest_tickers(tickers: list[str], cfg: dict | None = None,
                   workers: int | None = None,
                   collect_stats: bool = True, ctx=None) -> dict:
    """yfinance -> Stooq price leg. Without ``ctx`` this runs as the
    ``prices`` source (engine status, landing, severity)."""
    cfg = resolve_config(cfg)
    if ctx is None:
        return _via_engine("yahoo", tickers, cfg, workers, collect_stats)
    workers = workers or cfg["ingest"]["workers"]
    results = {"ok": [], "failed": [], "budget": None}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(ingest_ticker, t, cfg, ctx): t for t in tickers}
        for fut in as_completed(futs):
            t = futs[fut]
            try:
                fut.result()
                results["ok"].append(t)
            except Exception as e:
                logger.error("ingest failed for %s: %s", t, e)
                results["failed"].append(t)
    if results["failed"]:
        logger.warning("ingest failures: %s", results["failed"])
    stats = []
    if collect_stats:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_fetch_ticker_stats, t, ctx): t
                    for t in results["ok"]}
            for fut in as_completed(futs):
                try:
                    stats.append(fut.result())
                except Exception:
                    pass
    if stats:
        stats_path = meta_dir(cfg) / "ticker_stats.parquet"
        new = pd.DataFrame(stats)
        if stats_path.exists():
            old = pd.read_parquet(stats_path)
            if not old.empty:
                new = pd.concat([old[~old["ticker"].isin(new["ticker"])], new])
        new.sort_values("ticker").reset_index(drop=True).to_parquet(
            stats_path, index=False)
    results["budget"] = check_storage_budget(cfg)
    return results


def _via_engine(leg: str, tickers, cfg, workers, collect_stats) -> dict:
    from .fetch import run_source
    res = run_source("prices", cfg, tickers=list(tickers),
                     options={"leg": leg, "workers": workers,
                              "collect_stats": collect_stats})
    return res.info["results"]


def build_prices(ctx) -> None:
    """Source builder (``sources/prices.yaml``): the configured price leg
    (``options.leg`` or ``ingest.price_source``)."""
    from .ingest_lse import ingest_lse_tickers, price_source

    cfg, opt = ctx.cfg, ctx.options
    leg = opt.get("leg") or price_source(cfg)
    ticks = list(ctx.tickers or [])
    fn = ingest_lse_tickers if leg == "lse" else ingest_tickers
    res = fn(ticks, cfg, workers=opt.get("workers"),
             collect_stats=opt.get("collect_stats", True), ctx=ctx)
    ctx.items_ok += len(res["ok"])
    ctx.items_failed += len(res["failed"])
    ctx.info["results"] = res
    ctx.info["leg"] = leg
    ctx.info["paths"] = {"prices": str(prices_dir(cfg))}
    return None


def load_ticker(ticker: str, cfg: dict | None = None) -> pd.DataFrame:
    path = prices_dir(cfg) / f"{ticker}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"no local data for {ticker}")
    return pd.read_parquet(path)
