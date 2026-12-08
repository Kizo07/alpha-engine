from __future__ import annotations

from pathlib import Path

import io

import pandas as pd

from .config import meta_dir, resolve_config


def parse_sp500_html(html: str) -> pd.DataFrame:
    """Wikipedia constituents table -> universe frame (pure)."""
    tables = pd.read_html(io.StringIO(html))
    df = tables[0]
    df.columns = [c.lower().replace(" ", "_") for c in df.columns]
    df = df.rename(columns={"symbol": "ticker", "security": "name"})
    if "ticker" not in df.columns or "name" not in df.columns:
        raise ValueError(
            f"unexpected Wikipedia table structure; columns={list(df.columns)}")
    keep = ["ticker", "name", "gics_sector", "gics_sub_industry",
            "headquarters_location", "date_added", "cik", "founded"]
    keep = [c for c in keep if c in df.columns]
    out = df[keep].copy()
    out["ticker"] = out["ticker"].str.replace(".", "-", regex=False)
    out["universe"] = "sp500"
    return out.reset_index(drop=True)


def fetch_sp500_constituents(cfg: dict | None = None) -> pd.DataFrame:
    """Scrape the current constituents (``sources/universe.yaml``: block
    severity, strict -- a failed scrape raises). The engine also lands the
    page and writes ``meta/universe.parquet``."""
    from .fetch import run_source

    res = run_source("universe", resolve_config(cfg), keep_frames=True)
    return res.frames["universe"]


def save_universe(df: pd.DataFrame, cfg: dict | None = None) -> Path:
    path = meta_dir(cfg) / "universe.parquet"
    df.to_parquet(path, index=False)
    return path


def load_universe(cfg: dict | None = None) -> pd.DataFrame:
    from .store import read_path
    path = read_path(cfg, "meta", "universe.parquet")
    if not path.exists():
        raise FileNotFoundError(f"universe not built yet: {path}")
    return pd.read_parquet(path)


def _pit_tail_fields(ivl: pd.DataFrame, as_of: str | None) -> dict:
    """Provisional-tail stamp values for a PIT lookup on `as_of`.

    `pit_tail_provisional` is True only when the lookup date falls in
    the censored extension (observed_end, extended_end]; the observed
    and extended ends are always reported so callers can disclose the
    tail even for non-tail dates.
    """
    hi = ivl["end"].max()
    if "end_observed" in ivl.columns:
        obs = ivl["end_observed"].max()
    else:
        obs = hi
    censored = bool(ivl["end_is_censored"].any()) \
        if "end_is_censored" in ivl.columns else False
    if as_of:
        ref = pd.Timestamp(as_of)
    else:   # "today" = the snapshot's data end (AsOf), never wall clock
        from .store import as_of_today
        ref = pd.Timestamp(as_of_today())
    return {
        "pit_tail_provisional": bool(
            censored and hi > obs and ref > obs),
        "pit_observed_end": str(obs.date()),
        "pit_extended_to": str(hi.date()),
    }


def members_on(as_of: str | None = None, cfg: dict | None = None,
               strict: bool = False) -> pd.DataFrame:
    """Point-in-time S&P 500 membership for `as_of` (default: the
    snapshot's data end, ``store.as_of_today`` -- not the wall clock).

    Survivorship-bias-free: reads the intervals table built by
    ``extdata.universe_pit.fetch_universe_pit`` (hanshof membership history,
    1996->present; see that module for source limitations). Falls back to
    the current snapshot from ``load_universe()`` when the intervals table
    is not built yet or does not cover `as_of`.
    Returns the snapshot schema (ticker, name, ..., universe) with
    ``as_of`` attached; names are NaN on the PIT path (history source
    carries tickers only).

    Still-open spells are provisionally extended past the last upstream
    observation (see ``extend_open_intervals``); PIT rows therefore
    carry ``pit_observed_end``/``pit_extended_to`` and
    ``pit_tail_provisional`` (True only for dates inside the extension).

    With ``strict=True`` the snapshot fallback is forbidden: a missing
    intervals table or an uncovered date raises ValueError naming the
    requested date and the built coverage (or the build instructions).
    Backtests do not use this lookup: they build the fail-loud
    ``membership_panel`` directly. The default preserves legacy lookup
    behaviour, but the fallback is never silent: the returned frame
    carries ``universe == "sp500"`` plus a ``warning`` column naming the
    survivorship-biased snapshot fallback.
    """
    from .extdata.universe_pit import (PIT_BUILD_HINT, load_intervals,
                                        load_membership_as_of)
    if strict:
        try:
            ivl = load_intervals(cfg)
        except FileNotFoundError as e:
            raise ValueError(str(e)) from e
        tickers = load_membership_as_of(cfg, as_of)
        if not tickers:
            from .store import as_of_today
            ref = as_of or str(as_of_today(cfg))
            obs_note = ""
            if "end_observed" in ivl.columns:
                obs_end = ivl["end_observed"].max()
                if ivl["end"].max() > obs_end:
                    obs_note = (f" (observed ..{obs_end.date()}; "
                                f"provisional to "
                                f"{ivl['end'].max().date()})")
            raise ValueError(
                f"PIT unavailable for {ref}: intervals coverage "
                f"{ivl['start'].min().date()}..{ivl['end'].max().date()}"
                f"{obs_note} does not cover it. {PIT_BUILD_HINT}")
        out = pd.DataFrame({"ticker": sorted(tickers)})
        out["universe"] = "sp500-pit"
        out["as_of"] = as_of
        for k, v in _pit_tail_fields(ivl, as_of).items():
            out[k] = v
        return out
    tickers = load_membership_as_of(cfg, as_of)
    if tickers:
        out = pd.DataFrame({"ticker": sorted(tickers)})
        out["universe"] = "sp500-pit"
        out["as_of"] = as_of
        for k, v in _pit_tail_fields(load_intervals(cfg), as_of).items():
            out[k] = v
        return out
    uni = load_universe(cfg)
    uni = uni.copy()
    uni["as_of"] = as_of
    uni["warning"] = (
        "PIT intervals do not cover this date; snapshot fallback "
        "(survivorship-biased) — do not use for historical backtests")
    return uni


def membership_panel(index, columns=None, cfg: dict | None = None) -> pd.DataFrame:
    """Boolean PIT membership panel over `index` x `columns`.

    Thin wrapper over extdata.universe_pit.load_membership_panel;
    raises FileNotFoundError/ValueError when intervals are unbuilt or
    do not cover `index` (fail-loud, never a snapshot panel).
    """
    from .extdata.universe_pit import load_membership_panel
    return load_membership_panel(cfg, index, columns=columns)


def membership_panel_for_window(index, columns=None, cfg: dict | None = None,
                                truncate_tail: bool = False):
    """Membership panel for a price window, with optional tail clip.

    Returns (panel, truncated_to). When `truncate_tail` is set and the
    only uncovered dates are after the coverage end (the stale-source
    tail), the panel is built over the covered prefix and
    `truncated_to` is the coverage end date; callers must clip their
    prices to the panel index and stamp the truncation (never silent).
    Any other uncovered date (explicit window straddling the start, or
    `truncate_tail=False`) raises as in `membership_panel`.
    """
    try:
        return membership_panel(index, columns=columns, cfg=cfg), None
    except ValueError:
        if not truncate_tail:
            raise
        lo, hi = pit_coverage(cfg)
        idx = pd.DatetimeIndex(pd.to_datetime(list(index)))
        if len(idx) == 0 or idx.min() < pd.Timestamp(lo) \
                or idx.max() <= pd.Timestamp(hi):
            raise
        covered = idx[idx <= pd.Timestamp(hi)]
        if len(covered) == 0:
            raise
        panel = membership_panel(covered, columns=columns, cfg=cfg)
        return panel, hi


def pit_coverage(cfg: dict | None = None) -> list[str]:
    """[first_start, last_end] of the built intervals, as ISO dates.

    `last_end` is the queryable end (provisionally extended when the
    tail is censored); see `pit_coverage_detail` for the observed end.
    """
    from .extdata.universe_pit import membership_coverage
    lo, hi = membership_coverage(cfg)
    return [lo, hi]


PIT_START_STAMP = "pit_window_start_clipped_to"


def pit_default_start(start=None, cfg: dict | None = None
                      ) -> tuple[str | None, dict]:
    """Resolve the start of a PIT read (F5). Returns (start, stamps).

    An explicit `start` is returned unchanged (an explicit start before
    coverage still fails loud downstream). With `start=None`, when the
    price store begins before the PIT coverage start, the window starts
    at the coverage start instead of failing, and the clip is disclosed
    as ``{"pit_window_start_clipped_to": <coverage start>}`` -- never a
    silent snapshot. Raises like `pit_coverage` when intervals are
    missing."""
    if start is not None:
        return start, {}
    lo, _hi = pit_coverage(cfg)
    try:
        from .catalog import store_min_date
        first = store_min_date(cfg)
    except Exception:  # noqa: BLE001 - unknown store start: clip anyway
        first = None
    if first is not None and pd.Timestamp(first) >= pd.Timestamp(lo):
        return None, {}
    return lo, {PIT_START_STAMP: lo}


def pit_coverage_detail(cfg: dict | None = None) -> dict:
    """Coverage detail: observed end, extended end, provisional flag."""
    from .extdata.universe_pit import membership_coverage_detail
    return membership_coverage_detail(cfg)


def ever_member_tickers(start=None, end=None,
                        cfg: dict | None = None) -> list[str]:
    """Sorted tickers that were members at any point in [start, end]."""
    from .extdata.universe_pit import load_intervals
    ivl = load_intervals(cfg)
    m = pd.Series(True, index=ivl.index)
    if start is not None:
        m &= ivl["end"] >= pd.Timestamp(start)
    if end is not None:
        m &= ivl["start"] <= pd.Timestamp(end)
    return sorted(ivl.loc[m, "ticker"].astype(str).unique().tolist())


def membership_stamps(membership: pd.DataFrame, prices=None,
                      rebalance: str = "ME", cfg: dict | None = None,
                      universe_basis: str = "sp500-pit") -> dict:
    """Universe stamps for a backtest result (plan 18 B.2).

    `member_counts` is keyed by rebalance date only. `n_priced` counts
    ever-member tickers that actually have a price column. The
    `pit_observed_end`/`pit_extended_to`/`pit_tail_provisional` stamps
    disclose the censored tail (provisional only when the stamped
    window itself reaches into the extension on the PIT basis).
    """
    from .indicators import rebalance_dates
    idx = prices.index if prices is not None else membership.index
    dates = rebalance_dates(pd.DatetimeIndex(idx), freq=rebalance)
    aligned = membership.reindex(index=idx)
    # Counts/n_universe_pit describe PIT membership itself, not just the
    # priced subset: build the full panel (all interval tickers) when
    # intervals are loadable, so delisted/no-price members are counted
    # and `n_universe_pit - n_priced` discloses them (plan B.2).
    count_panel = aligned
    if universe_basis == "sp500-pit":
        # Fail loud: stamping is exactly where "never silent" must hold.
        # Substituting `aligned` here previously stamped sp500-pit with
        # zero counts past coverage and no warning.
        count_panel = membership_panel(idx, cfg=cfg)
    counts = {}
    for d in dates:
        if d in count_panel.index:
            counts[str(pd.Timestamp(d).date())] = int(count_panel.loc[d].sum())
    ever = count_panel.fillna(False).any(axis=0)
    n_ever = int(ever.sum())
    if prices is not None:
        priced_cols = [c for c in prices.columns if bool(ever.get(c, False))]
        n_priced = int(len(priced_cols))
    else:
        n_priced = n_ever
    try:
        coverage: list[str] | None = pit_coverage(cfg)
    except Exception:
        coverage = None
    try:
        from .extdata.universe_pit import membership_coverage_detail
        detail: dict | None = membership_coverage_detail(cfg)
    except Exception:
        detail = None
    stamps = {
        "universe_basis": universe_basis,
        "pit_coverage": coverage,
        "member_counts": counts,
        "n_universe_pit": n_ever if universe_basis == "sp500-pit" else None,
        "n_priced": n_priced,
        "in_sample": True,
    }
    if detail is not None:
        stamps["pit_observed_end"] = detail["pit_observed_end"]
        stamps["pit_extended_to"] = detail["pit_extended_to"]
        touches_tail = False
        if universe_basis == "sp500-pit" \
                and detail["pit_tail_provisional"] and len(idx):
            touches_tail = bool(
                pd.Timestamp(idx.max())
                > pd.Timestamp(detail["pit_observed_end"]))
        stamps["pit_tail_provisional"] = touches_tail
    else:
        stamps["pit_observed_end"] = coverage[1] if coverage else None
        stamps["pit_extended_to"] = coverage[1] if coverage else None
        stamps["pit_tail_provisional"] = False
    if universe_basis == "snapshot":
        stamps["survivorship_biased"] = True
        stamps["n_universe_snapshot"] = int(membership.shape[1])
    return stamps


def apply_liquidity_flags(universe: pd.DataFrame, stats: pd.DataFrame,
                          cfg: dict | None = None) -> pd.DataFrame:
    cfg = resolve_config(cfg)
    out = universe.merge(stats, on="ticker", how="left")
    min_price = cfg["universe"]["min_price"]
    min_adv = cfg["universe"]["min_avg_dollar_volume"]
    out["tradable"] = (out["last_price"].fillna(0) >= min_price) & \
                      (out["avg_dollar_volume"].fillna(0) >= min_adv)
    return out
