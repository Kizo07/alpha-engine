"""LSE price leg: vendor candles + computed adj_close in the date-indexed
per-ticker prices shape the backtest chain reads.

The vendor ships split-adjusted candles, so ``adj_close`` only compounds
cash-dividend factors backward (yfinance semantics). Splits/dividends ride
along as event columns from the LSE corporate-action tables.

Tickers the vendor does not carry fall back to the yfinance/Stooq ingest
so the universe file set stays complete.
"""
from __future__ import annotations

import logging
import shutil
from datetime import datetime
from pathlib import Path

import pandas as pd

from .config import data_dir, meta_dir, prices_dir
from .ingest import ingest_ticker

logger = logging.getLogger(__name__)

PRICE_COLS = ["ticker", "source", "open", "high", "low", "close",
              "adj_close", "volume", "dividends", "splits"]


def apply_dividend_adjustment(
        ohlc: pd.DataFrame,
        dividends: list[tuple[pd.Timestamp, float]],
        ticker: str = "?") -> pd.DataFrame:
    """Backward-adjust close for cash dividends (ex-date events).

    ``dividends``: (ex_date, cash_amount). Rows on/after an ex-date are
    untouched; every earlier bar compounds (1 - D/prev_close). Events at
    >=50% of the prior close are vendor garbage unless the price
    actually cratered (mega-distribution): applying one blindly would
    zero (or deep-haircut) all earlier history, so uncorroborated ones
    are skipped with a warning.
    """
    df = ohlc.copy()
    df["dividends"] = 0.0
    if not dividends:
        df["adj_close"] = df["close"].astype(float)
        return df
    closes = df["close"].astype(float)
    div = pd.Series(0.0, index=df.index)
    for ex, amount in dividends:
        if ex in div.index and amount and amount > 0:
            div.loc[ex] = float(amount)
            df.loc[ex, "dividends"] = float(amount)
    prev = closes.shift(1)
    with pd.option_context("mode.chained_assignment", None):
        ratio = div / prev.replace(0.0, float("nan"))
        factor = (1.0 - ratio).fillna(1.0)
        absurd = ratio >= 0.5
        if bool(absurd.any()):
            # a >=50% distribution cuts the price about in half;
            # anything less than half the implied drop is a bad row
            ex_ret = closes / prev - 1.0
            corroborated = ex_ret <= -(ratio * 0.5)
            skip = absurd & ~corroborated.fillna(False)
            for d in div.index[skip]:
                logger.warning(
                    "skipping absurd dividend %s %s (%.2f vs prev close "
                    "%.2f, ex-date return %.1f%%): would wipe earlier "
                    "history", ticker, d.date(),
                    float(div.loc[d]), float(prev.loc[d]),
                    float(ex_ret.loc[d]) * 100.0)
            factor = factor.where(~skip, 1.0)
        factor = factor.clip(lower=0.0)
    # an ex-date factor adjusts bars strictly BEFORE it: shift the
    # backward product forward one position (last bar stays == close)
    cum_after = factor.iloc[::-1].cumprod().iloc[::-1].shift(-1).fillna(1.0)
    df["adj_close"] = closes * cum_after
    return df


def load_lse_tables(lse_dir: Path) -> dict[str, pd.DataFrame | None]:
    """Read the three LSE landing tables once (None when absent/corrupt).

    The universe build used to re-read the full ~2.5M-row candles parquet
    once PER TICKER on 8 threads (517 reads, ~8 copies resident at once);
    loading once and grouping keeps the price leg to one read.
    """
    out: dict[str, pd.DataFrame | None] = {}
    for name in ("stocks_daily", "dividends", "splits"):
        try:
            out[name] = pd.read_parquet(lse_dir / f"{name}.parquet")
        except Exception:  # noqa: BLE001 - optional / not built yet
            out[name] = None
    return out


def frame_from_lse(ticker: str, lse_dir: Path,
                   cfg: dict | None = None,
                   tables: dict | None = None) -> pd.DataFrame | None:
    """Build one prices-shaped frame from the LSE store (None if absent).

    ``tables`` (from :func:`load_lse_tables`) avoids re-reading the
    landing parquets per ticker; omitted -> read from ``lse_dir``.
    """
    sym = ticker.strip().upper()
    tables = tables if tables is not None else load_lse_tables(lse_dir)
    by_ticker = tables.get("by_ticker")
    if by_ticker is not None:
        rows = by_ticker.get(sym, pd.DataFrame()).copy()
    else:
        candles = tables.get("stocks_daily")
        if candles is None:
            return None
        rows = candles[candles["ticker"] == sym].copy()
    if rows.empty:
        return None
    rows["date"] = pd.to_datetime(rows["date"])
    # Calendar filter (roadmap 0.2), belt-and-braces for pre-existing
    # landing parquets that contain weekend bars: drop Sat/Sun rows.
    # Weekday filter ships first; holiday bars remain a known residual
    # until an `exchange_calendars` XNYS session authority is adopted
    # (follow-up, needs a separate dep decision).
    rows = rows[rows["date"].dt.weekday < 5]
    if rows.empty:
        return None
    rows = rows.drop_duplicates("date").sort_values("date")
    ohlc = rows.set_index("date")[["open", "high", "low", "close",
                                   "volume"]]
    for c in ["open", "high", "low", "close", "volume"]:
        ohlc[c] = pd.to_numeric(ohlc[c], errors="coerce")
    ohlc = ohlc.dropna(subset=["close"]).sort_index()
    ohlc.index.name = "date"
    try:
        divs = tables.get("dividends")
        if divs is None:
            raise FileNotFoundError("dividends")
        dev = divs[divs["symbol"] == sym][["effective_date",
                                           "dividend_amount"]].copy()
        dev["effective_date"] = pd.to_datetime(dev["effective_date"])
        div_events = [(pd.Timestamp(d), float(a))
                      for d, a in zip(dev["effective_date"],
                                      dev["dividend_amount"])]
    except Exception:  # noqa: BLE001 - dividends table optional
        div_events = []
    out = apply_dividend_adjustment(ohlc, div_events, ticker=sym)
    try:
        spl = tables.get("splits")
        if spl is None:
            raise FileNotFoundError("splits")
        sev = spl[spl["symbol"] == sym][["effective_date", "split_from",
                                         "split_to"]].copy()
        out["splits"] = 0.0
        for _, r in sev.iterrows():
            d = pd.Timestamp(r["effective_date"])
            if d in out.index and r["split_from"]:
                out.loc[d, "splits"] = float(r["split_to"]) / \
                    float(r["split_from"])
    except Exception:  # noqa: BLE001 - splits table optional
        out["splits"] = 0.0
    out.insert(0, "ticker", sym)
    out.insert(1, "source", "lse")
    return out[PRICE_COLS]


BACKUP_SUBDIR = ("backups", "prices")   # new-format: data/backups/prices/<YYYYMMDD>


def _backup_settings(cfg: dict | None) -> tuple[bool, int]:
    """``ingest.backup_yfinance_store``: ``false`` (default) | ``true`` |
    ``{enabled: bool, keep: int}``; ``ingest.backup_keep`` (default 3)."""
    ing = ((cfg or {}).get("ingest", {}) or {})
    raw = ing.get("backup_yfinance_store", False)
    keep = int(ing.get("backup_keep", 3))
    if isinstance(raw, dict):
        keep = int(raw.get("keep", keep))
        raw = raw.get("enabled", False)
    return bool(raw), max(1, keep)


def backup_root(cfg: dict | None = None) -> Path:
    return data_dir(cfg).joinpath(*BACKUP_SUBDIR)


def prune_price_backups(cfg: dict | None = None, keep: int | None = None,
                        apply: bool = True) -> list[Path]:
    """Delete all but the newest ``keep`` NEW-format backups.

    Only ``data/backups/prices/<YYYYMMDD>`` directories are candidates;
    legacy ``data/prices_yfinance_backup_*`` dirs are never touched here
    (``scripts/prune_backups.sh`` handles those, owner-run).
    """
    root = backup_root(cfg)
    if keep is None:
        keep = _backup_settings(cfg)[1]
    if not root.is_dir():
        return []
    dirs = sorted(p for p in root.iterdir()
                  if p.is_dir() and len(p.name) == 8 and p.name.isdigit())
    doomed = dirs[:-keep] if keep > 0 else dirs
    if apply:
        for d in doomed:
            shutil.rmtree(d)
            logger.warning("pruned price backup %s", d)
    return doomed


def _backup_yfinance_store(cfg: dict | None = None) -> Path | None:
    """Opt-in dated copy of data/prices (F12: was unconditional, one full
    copy per build day). Off by default; when on, keeps the newest
    ``keep`` copies under data/backups/prices/."""
    enabled, keep = _backup_settings(cfg)
    if not enabled:
        return None
    src = prices_dir(cfg)
    if not src.exists():
        return None
    dst = backup_root(cfg) / f"{datetime.now():%Y%m%d}"
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + ".partial")
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.copytree(src, tmp)
        tmp.rename(dst)
        logger.warning("backed up price store to %s", dst)
    prune_price_backups(cfg, keep=keep)
    return dst


def ingest_lse_ticker(ticker: str, cfg: dict | None = None,
                      lse_dir: Path | None = None,
                      tables: dict | None = None, ctx=None) -> pd.DataFrame:
    """Write one prices-shaped file from LSE (yahoo fallback if absent)."""
    from .config import resolve_config

    cfg = resolve_config(cfg)
    lse = lse_dir or (data_dir(cfg) / "lse")
    frame = frame_from_lse(ticker, lse, cfg, tables=tables)
    if frame is not None:
        path = prices_dir(cfg) / f"{ticker}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path)
        return frame
    logger.info("LSE has no %s; yahoo fallback", ticker)
    return ingest_ticker(ticker, cfg, ctx=ctx)


def ingest_lse_tickers(tickers: list[str], cfg: dict | None = None,
                       workers: int | None = None,
                       collect_stats: bool = True, ctx=None) -> dict:
    """Full-universe LSE price leg (local parquet reads; API only for the
    yahoo fallback tickers). Optional dated backup first (off by default,
    see :func:`_backup_yfinance_store`). Without ``ctx`` this runs as the
    ``prices`` source through the fetch engine."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    from .config import check_storage_budget, resolve_config

    cfg = resolve_config(cfg)
    if ctx is None:
        from .ingest import _via_engine
        return _via_engine("lse", tickers, cfg, workers, collect_stats)
    workers = workers or cfg["ingest"]["workers"]
    backup = _backup_yfinance_store(cfg)
    lse = data_dir(cfg) / "lse"
    tables = load_lse_tables(lse)
    if tables.get("stocks_daily") is not None:
        # group once: per-ticker lookups become dict hits instead of a
        # 2.5M-row string compare per ticker
        tables["by_ticker"] = {
            str(t): g for t, g in tables["stocks_daily"].groupby(
                "ticker", sort=False)}
    results: dict = {"ok": [], "failed": [], "budget": None,
                     "backup": backup is not None, "source": "lse"}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(ingest_lse_ticker, t, cfg, lse, tables, ctx): t
                for t in tickers}
        for fut in as_completed(futs):
            t = futs[fut]
            try:
                fut.result()
                results["ok"].append(t)
            except Exception as e:  # noqa: BLE001 - per-ticker tolerance
                logger.error("lse ingest failed for %s: %s", t, e)
                results["failed"].append(t)
    if collect_stats:
        from .ingest import ingest_tickers as _yt

        _yt([], cfg, collect_stats=True, ctx=ctx)
    results["budget"] = check_storage_budget(cfg)
    meta = meta_dir(cfg) / "price_source.txt"
    meta.write_text("lse\n")
    return results


def price_source(cfg: dict | None = None) -> str:
    """Active price leg: explicit config wins, else the last migration."""
    from .config import resolve_config

    cfg = resolve_config(cfg)
    explicit = (cfg.get("ingest", {}) or {}).get("price_source")
    if explicit in ("lse", "yahoo"):
        return explicit
    try:
        marker = meta_dir(cfg) / "price_source.txt"
        if marker.exists() and marker.read_text().strip() == "lse":
            return "lse"
    except OSError:
        pass
    return "yahoo"
