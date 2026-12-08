"""Point-in-time S&P 500 membership for survivorship-bias-free backtests.

Primary source: fja05680/sp500 ``S&P 500 Historical Components & Changes
(Updated).csv`` (membership snapshots 1996->present, maintained every few
months, single ~5MB CSV on GitHub, free). Mirror/dense-history fallback:
hanshof/sp500_constituents ``sp_500_historical_components.csv`` (same
schema, dense 2023-25 but stale since 2025-08). Last resort: Wayback
Machine snapshots of the Wikipedia constituents page.

Known source limitations (document, don't hide):
- cadence is irregular (~2x/week 1996-2018, sparse ~monthly 2019+), so
  add/remove dates are precise to days in dense periods, ~monthly in
  sparse ones;
- coverage averages ~470 names/month vs ~500 true (reconstruction loss;
  maintainer notes the first ~5 years are thinnest — consider 2001+ for
  strict work);
- distressed/delisted names carry Q-suffix tickers (ENRNQ not ENE,
  LEHMQ not LEH) — no Yahoo prices exist for these, same as any free source;
- file updated every few months (last seen 2026-06-30); intervals still
  open at the last observation are right-censored, so the builder
  provisionally extends only those ends to the last trading day and
  stamps the observed end (``end_observed``/``end_is_censored``) —
  dates past the extension fall back via ``members_on`` as before.

Produces (a) a monthly long panel and (b) contiguous membership intervals,
enabling survivorship-bias-free backtests. Output schemas match the legacy
Wayback path so ``load_membership_as_of`` keeps working unchanged.
"""

from __future__ import annotations

import io
import logging
from pathlib import Path

import pandas as pd

from .core import meta_out_dir, membership_intervals, \
    parse_wayback_constituents

logger = logging.getLogger(__name__)

_PAGE = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
_CDX_URL = ("https://web.archive.org/cdx/search/cdx/"
            f"?url=en.wikipedia.org/wiki/List_of_S%26P_500_companies"
            "&fl=timestamp,statuscode&filter=statuscode:200"
            "&collapse=timestamp:6")  # one snapshot per month
_HISTORY_CSV_URLS = (
    "https://raw.githubusercontent.com/fja05680/sp500/master/"
    "S%26P%20500%20Historical%20Components%20%26%20Changes%20(Updated).csv",
    "https://raw.githubusercontent.com/hanshof/"
    "sp500_constituents/main/sp_500_historical_components.csv",
)
_HISTORY_CSV_URL = _HISTORY_CSV_URLS[0]  # backward-compat default


def _normalize_tickers(s: pd.Series) -> pd.Series:
    """Wikipedia/Yahoo-style: BRK.B -> BRK-B (matches universe.fetch_sp500)."""
    return s.astype(str).str.strip().str.replace(".", "-", regex=False)


def parse_historical_components_csv(text: str) -> pd.DataFrame:
    """Parse hanshof membership CSV -> (observation_date, ticker) long.

    Input columns: date, tickers (comma-separated, roughly 2x/week before
    2019, sparse ~monthly 2019-2022, dense 2023+).
    Output: one row per (date, member ticker).
    """
    raw = pd.read_csv(io.StringIO(text), usecols=["date", "tickers"])
    raw["observation_date"] = pd.to_datetime(raw["date"], errors="coerce")
    raw = raw.dropna(subset=["observation_date"])
    frames = []
    for dt, grp in raw.groupby("observation_date"):
        seen: dict[str, None] = {}
        for cell in grp["tickers"].dropna().astype(str):
            for tk in cell.split(","):
                tk = tk.strip().replace(".", "-")
                if 1 <= len(tk) <= 8 and tk not in seen:
                    seen[tk] = None
        if seen:
            frames.append(pd.DataFrame(
                {"observation_date": dt, "ticker": list(seen)}))
    if not frames:
        raise ValueError("historical components CSV: no membership rows parsed")
    return pd.concat(frames, ignore_index=True).sort_values(
        ["observation_date", "ticker"]).reset_index(drop=True)


def monthly_panel(daily: pd.DataFrame) -> pd.DataFrame:
    """Downsample daily membership to month-start snapshots.

    Returns the legacy long-panel schema (snapshot_date, ticker).
    """
    d = daily.copy()
    d["snapshot_date"] = d["observation_date"].dt.to_period("M").dt.to_timestamp()
    first = d.groupby("snapshot_date", as_index=False).agg(
        observation_date=("observation_date", "min"))
    keep_dates = set(first["observation_date"])
    out = d[d["observation_date"].isin(keep_dates)][
        ["snapshot_date", "ticker"]].drop_duplicates()
    return out.sort_values(["snapshot_date", "ticker"]).reset_index(drop=True)


def last_trading_day(reference=None) -> pd.Timestamp:
    """Last weekday (Mon-Fri) on or before `reference`.

    `reference` defaults to today in America/New_York (the index's
    market timezone, so a UTC date past midnight cannot pull the tail
    into a US day that has not started). Weekday proxy only: US market
    holidays are not modelled, so on a holiday this returns the holiday
    itself; membership is unaffected (rosters do not change on holidays)
    and price indexes never contain the holiday to be misclassified.
    """
    if reference is None:
        ref = pd.Timestamp.now(tz="America/New_York").tz_localize(None)
    else:
        ref = pd.Timestamp(reference)
        if ref.tzinfo is not None:
            ref = ref.tz_convert("America/New_York").tz_localize(None)
    ref = ref.normalize()
    while ref.weekday() >= 5:
        ref -= pd.Timedelta(days=1)
    return ref


def extend_open_intervals(ivl: pd.DataFrame,
                          extended_to=None) -> pd.DataFrame:
    """Censored-end provisional extension of the still-member spells.

    Only intervals ending at the observed maximum (the roster present in
    the last upstream observation) are extended, to `extended_to`
    (default: `last_trading_day()`). The observed end is preserved in
    `end_observed` and extended rows are flagged `end_is_censored`;
    closed intervals keep their observed ends untouched, so any panel
    dated at/before the observed end is unchanged. No-op (all flags
    False) when the extension does not pass the observed end.
    """
    if ivl.empty:
        out = ivl.copy()
        if "end_observed" not in out.columns:
            out["end_observed"] = pd.Series(
                dtype="datetime64[ns]", index=out.index)
        if "end_is_censored" not in out.columns:
            out["end_is_censored"] = pd.Series(
                dtype=bool, index=out.index)
        return out
    out = ivl.copy()
    out["ticker"] = out["ticker"].astype(str)
    out["start"] = pd.to_datetime(out["start"])
    out["end"] = pd.to_datetime(out["end"])
    if "end_observed" in out.columns:
        out["end_observed"] = pd.to_datetime(out["end_observed"])
    else:
        out["end_observed"] = out["end"]
    observed_end = out["end_observed"].max()
    ext = last_trading_day(extended_to) if extended_to is not None \
        else last_trading_day()
    is_open = out["end_observed"] == observed_end
    out["end"] = out["end_observed"]
    if ext > observed_end:
        out["end_is_censored"] = is_open
        out.loc[is_open, "end"] = ext
    else:
        out["end_is_censored"] = False
    out["end_is_censored"] = out["end_is_censored"].astype(bool)
    return out.sort_values(["start", "ticker"]).reset_index(drop=True)


def fetch_history_csv(url: str, timeout: int = 120, ctx=None) -> pd.DataFrame:
    """Download + parse one daily membership CSV (daily grain)."""
    if ctx is None:
        from ..fetch.engine import adhoc_context
        ctx = adhoc_context("pit_universe")
    return parse_historical_components_csv(
        ctx.get_text(url, endpoint="history_csv"))


def _list_snapshots(ctx, limit: int) -> list[str]:
    text = ctx.get_text(f"{_CDX_URL}&limit=-{limit}", endpoint="wayback_cdx")
    rows = [ln.split() for ln in text.splitlines() if ln.strip()]
    return [r0 for r0, _code in rows]


def _fetch_wayback(ctx, max_snapshots: int, cache_dir: Path) -> pd.DataFrame:
    """Monthly Wayback renders of the Wikipedia page (each parsed once
    into ``meta/pit_cache``)."""
    ts_list = _list_snapshots(ctx, max_snapshots)
    logger.info("wayback: %d snapshots selected", len(ts_list))
    frames = []
    for i, ts in enumerate(ts_list):
        cached = cache_dir / f"{ts}.parquet"
        if cached.exists():
            frames.append(pd.read_parquet(cached))
            continue
        url = f"https://web.archive.org/web/{ts}id_/{_PAGE}"
        try:
            df = parse_wayback_constituents(
                ctx.get_text(url, endpoint="wayback"), ts)
            df.to_parquet(cached)
            frames.append(df)
        except Exception as e:  # noqa: BLE001 - per-snapshot tolerance
            logger.warning("wayback %s skipped: %s", ts, e)
        if (i + 1) % 24 == 0:
            logger.info("wayback progress %d/%d", i + 1, len(ts_list))
    if not frames:
        raise RuntimeError("universe_pit: no snapshots parsed")
    return pd.concat(frames, ignore_index=True)


def build_universe_pit(ctx) -> dict:
    """Source builder (``sources/pit_universe.yaml``) -> {long, intervals}.

    long:      snapshot_date, ticker   (monthly snapshots)
    intervals: ticker, start, end, end_observed, end_is_censored
               (>400d gap closes an interval; still-open spells are
               provisionally extended per `extend_open_intervals`)

    Primary source is the history CSVs (``history_csv_urls`` in order;
    one HTTP fetch, 1996->present); on failure falls back to the legacy
    Wayback scrape (monthly grain; an existing intervals file is kept).
    """
    urls = ctx.setting("history_csv_urls") or [
        ctx.setting("history_csv_url") or _HISTORY_CSV_URL]
    cache_dir = meta_out_dir(ctx.cfg) / "pit_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    daily = None
    for url in urls:
        try:
            daily = fetch_history_csv(url, ctx=ctx)
            logger.info("pit_universe: history CSV %d rows (%s)",
                        len(daily), url.split("/")[3])
            break
        except Exception as e:  # noqa: BLE001 - try next source
            logger.warning("pit_universe history CSV failed (%s): %s",
                           url.split("/")[3], e)
    if daily is None:
        logger.warning("pit_universe: all history CSVs failed; "
                       "falling back to Wayback")
        long_df = _fetch_wayback(ctx, int(ctx.setting("max_snapshots", 240)),
                                 cache_dir)
        ivl = None
    else:
        # Precise add/remove dates come from the observation grain, not
        # the downsampled monthly panel.
        ivl = extend_open_intervals(membership_intervals(
            daily.rename(columns={"observation_date": "snapshot_date"})))
        long_df = monthly_panel(daily)
    long_df = long_df.drop_duplicates(
        subset=["snapshot_date", "ticker"]).sort_values(
        ["snapshot_date", "ticker"]).reset_index(drop=True)
    if ivl is None and not ctx.out_path("intervals").exists():
        ivl = extend_open_intervals(membership_intervals(long_df))
    # ivl None (Wayback path, intervals already built): previous file kept
    return {"long": long_df, "intervals": ivl}


def fetch_universe_pit(cfg: dict | None) -> tuple[Path, Path]:
    """Returns (long_panel_parquet, intervals_parquet)."""
    from ..fetch import run_source
    res = run_source("pit_universe", cfg)
    return Path(res.paths["long"]), Path(res.paths["intervals"])


PIT_BUILD_HINT = (
    "PIT intervals not built — run `python scripts/build_universe.py` "
    "or `alpha-engine ext refresh --source pit_universe` to build "
    "data/meta/sp500_membership_intervals.parquet (fetch_universe_pit); "
    "do not substitute the current snapshot for historical dates."
)


def meta_read_dir(cfg: dict | None = None) -> Path:
    """`meta/` as readers see it: the pinned/current snapshot's copy (the
    writable `data/meta` is the ingest landing area)."""
    from ..store import active_snapshot
    snap = active_snapshot(cfg)
    return snap.parquet / "meta" if snap is not None else meta_out_dir(cfg)


def _intervals_path(cfg: dict | None = None) -> Path:
    return meta_read_dir(cfg) / "sp500_membership_intervals.parquet"


def load_intervals(cfg: dict | None = None) -> pd.DataFrame:
    """Load the membership intervals table, failing loud when unbuilt.

    Raises FileNotFoundError (with build instructions) when the parquet
    is missing or schema-only/empty, ValueError when malformed.
    """
    path = _intervals_path(cfg)
    if not path.exists():
        raise FileNotFoundError(f"{PIT_BUILD_HINT} Missing: {path}")
    ivl = pd.read_parquet(path)
    if ivl.empty:
        raise FileNotFoundError(
            f"{PIT_BUILD_HINT} Intervals file is empty: {path}")
    missing = {"ticker", "start", "end"} - set(ivl.columns)
    if missing:
        raise ValueError(
            f"PIT intervals malformed at {path}: missing {sorted(missing)}")
    out = ivl.copy()
    out["ticker"] = out["ticker"].astype(str)
    out["start"] = pd.to_datetime(out["start"])
    out["end"] = pd.to_datetime(out["end"])
    if "end_observed" in out.columns:
        out["end_observed"] = pd.to_datetime(out["end_observed"])
    if "end_is_censored" in out.columns:
        out["end_is_censored"] = \
            out["end_is_censored"].fillna(False).astype(bool)
    return out.sort_values(["start", "ticker"]).reset_index(drop=True)


def membership_coverage(cfg: dict | None = None) -> tuple[str, str]:
    """(first_start, last_end) covered by the built intervals table.

    `last_end` is the queryable end: the provisionally extended end
    when the tail is censored, else the observed end. Use
    `membership_coverage_detail` for the observed end and the flag.
    """
    ivl = load_intervals(cfg)
    return (str(ivl["start"].min().date()), str(ivl["end"].max().date()))


def membership_coverage_detail(cfg: dict | None = None) -> dict:
    """Coverage with the censored-tail disclosure (22b sec.4.1).

    `pit_coverage` is [first_start, queryable_end]; `pit_observed_end`
    is the last upstream observation; `pit_extended_to` is the
    queryable end (== observed end when no extension is in force);
    `pit_tail_provisional` is True only when still-open spells were
    extended past the observed end.
    """
    ivl = load_intervals(cfg)
    lo = ivl["start"].min()
    hi = ivl["end"].max()
    if "end_observed" in ivl.columns:
        obs_end = ivl["end_observed"].max()
    else:
        obs_end = hi
    if "end_is_censored" in ivl.columns:
        censored = ivl["end_is_censored"]
        n_open = int(censored.sum())
    else:
        n_open = 0
    return {
        "pit_coverage": [str(lo.date()), str(hi.date())],
        "pit_observed_end": str(obs_end.date()),
        "pit_extended_to": str(hi.date()),
        "pit_tail_provisional": bool(n_open > 0 and hi > obs_end),
        "n_censored_open": n_open,
    }


def load_membership_panel(cfg: dict | None, index,
                          columns=None) -> pd.DataFrame:
    """Boolean membership panel (dates x tickers) from the intervals table.

    Cell is True iff `start <= date <= end` for some interval of the
    ticker. Built from intervals (never the monthly panel parquet).
    Raises FileNotFoundError when unbuilt and ValueError naming the
    first uncovered date when `index` extends past coverage.
    """
    import numpy as np

    ivl = load_intervals(cfg)
    idx = pd.DatetimeIndex(pd.to_datetime(list(index)))
    if len(idx) == 0:
        cols = sorted(ivl["ticker"].unique()) if columns is None \
            else list(columns)
        return pd.DataFrame(False, index=idx,
                            columns=pd.Index(cols, dtype=str))
    cov_start, cov_end = ivl["start"].min(), ivl["end"].max()
    uncovered = idx[(idx < cov_start) | (idx > cov_end)]
    if len(uncovered):
        detail = ""
        if "end_observed" in ivl.columns:
            obs_end = ivl["end_observed"].max()
            if cov_end > obs_end:
                detail = (f" (observed ..{obs_end.date()}; provisional "
                          f"tail to {cov_end.date()})")
        raise ValueError(
            f"PIT coverage {cov_start.date()}..{cov_end.date()} does not "
            f"cover {uncovered[0].date()} (requested "
            f"{idx.min().date()}..{idx.max().date()}){detail}; refresh "
            f"intervals via fetch_universe_pit / "
            f"scripts/build_universe.py — never fall back to the "
            f"snapshot silently.")
    cols = sorted(ivl["ticker"].unique()) if columns is None \
        else [str(c) for c in columns]
    col_pos = {t: i for i, t in enumerate(cols)}
    arr = np.zeros((len(idx), len(cols)), dtype=bool)
    sorted_idx = idx.sort_values()
    # idx is normally already sorted (price panels); keep original order
    # by searching against the given idx directly (it is monotonic in
    # every production caller, and searchsorted requires sorted).
    search_idx = sorted_idx if not idx.is_monotonic_increasing else idx
    for row in ivl.itertuples(index=False):
        j = col_pos.get(str(row.ticker))
        if j is None:
            continue
        lo = int(search_idx.searchsorted(pd.Timestamp(row.start), "left"))
        hi = int(search_idx.searchsorted(pd.Timestamp(row.end), "right"))
        if hi > lo:
            arr[lo:hi, j] = True
    panel = pd.DataFrame(arr, index=search_idx,
                         columns=pd.Index(cols, dtype=str))
    return panel if idx.is_monotonic_increasing else panel.reindex(index=idx)


def load_membership_as_of(cfg: dict | None, as_of: str | None = None
                          ) -> list[str]:
    """Convenience: tickers that were members on `as_of` (default: the
    snapshot's data end, ``store.as_of_today``),
    from the intervals table. Falls back to empty list if not built yet."""
    try:
        ivl = load_intervals(cfg)
    except FileNotFoundError:
        return []
    if ivl.empty:
        return []
    if as_of:
        ref = pd.Timestamp(as_of)
    else:   # "today" = the snapshot's data end (AsOf), never wall clock
        from ..store import as_of_today
        ref = pd.Timestamp(as_of_today(cfg))
    m = ivl[(ivl["start"] <= ref) & (ivl["end"] >= ref)]
    return m["ticker"].tolist()
