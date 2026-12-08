"""Helpers shared by op modules and the hand-written CLI (moved from
``mcp_server`` in v2 P2; behaviour unchanged)."""
from __future__ import annotations

import os
import threading
from pathlib import Path

import pandas as pd

from ..core.ontology import ErrorKind, fail


def universe_frame(cfg: dict | None = None) -> pd.DataFrame:
    """The snapshot universe (empty frame when not built)."""
    from ..universe import load_universe
    try:
        return load_universe(cfg)
    except FileNotFoundError:
        return pd.DataFrame(columns=["ticker", "name", "gics_sector"])


def require_universe(cfg: dict | None = None) -> pd.DataFrame:
    uni = universe_frame(cfg)
    if uni.empty:
        raise fail(ErrorKind.DATA_UNAVAILABLE,
                   "No universe built yet. Run refresh_data() first.")
    return uni


def validate_basis(universe_basis: str) -> None:
    if universe_basis not in ("pit", "snapshot"):
        raise fail(ErrorKind.INVALID_PARAM,
                   "universe_basis must be 'pit' or 'snapshot'.")


def validate_rebalance(rebalance: str) -> None:
    if rebalance not in ("ME", "W"):
        raise fail(ErrorKind.INVALID_PARAM,
                   "rebalance must be 'ME' (monthly) or 'W' (weekly).")


def snapshot_membership(prices: pd.DataFrame) -> pd.DataFrame:
    """All-True panel over the price matrix (explicit snapshot basis)."""
    return pd.DataFrame(True, index=prices.index, columns=prices.columns)


def snapshot_stamps(prices: pd.DataFrame, **kw) -> dict:
    from ..universe import membership_stamps
    return membership_stamps(snapshot_membership(prices), prices,
                             universe_basis="snapshot", **kw)


def today(ctx) -> pd.Timestamp:
    """"Today" for an op's default windows: the call's AsOf (the pinned
    snapshot's data end), never the wall clock (F18). Without an AsOf
    (legacy pre-snapshot layout) the store's own fallback applies."""
    if ctx.as_of is not None:
        return pd.Timestamp(ctx.as_of.today)
    from ..store import as_of_today
    return pd.Timestamp(as_of_today(ctx.cfg))


def truncation_warning(truncated_to) -> str:
    return (f"price window extends past PIT coverage; truncated "
            f"to {truncated_to} (refresh intervals via "
            f"fetch_universe_pit to extend)")


def pit_price_window(start=None, end=None, cfg=None, *, tickers_end=None,
                     truncate_tail=True, rebalance=None,
                     warn_on_truncate=True, check_coverage=False,
                     require_members=True, prepare=None,
                     extra_stamps=None):
    """PIT price window for the momentum engines (MCP + CLI): the one
    place the ever-member / membership-panel / stamp wiring lives.

    Returns (prices, membership, stamps, start): ever-member union over
    the window, fail-loud intervals, stale-tail clip stamped via
    ``pit_window_truncated_to`` (+ ``warning`` when `warn_on_truncate`),
    and the resolved window start (PIT coverage start when none given).
    Raises FileNotFoundError / ValueError when PIT is unavailable
    (`check_coverage`: also when an explicit start/end lies outside the
    intervals; `require_members`: when no member overlaps the window).
    Returns an empty `prices` frame (membership None) when nothing is
    priced. `tickers_end` bounds the ever-member lookup; `prepare` maps
    the raw price matrix before the membership panel is aligned to it;
    `extra_stamps` go between the membership and the start stamps."""
    from ..catalog import adj_close_matrix
    from ..config import resolve_config
    from ..universe import (ever_member_tickers, membership_panel_for_window,
                            membership_stamps, pit_default_start)

    cfg = resolve_config(cfg)
    start, start_stamps = pit_default_start(start, cfg)
    if check_coverage:
        from ..universe import pit_coverage
        cov_lo, cov_hi = pit_coverage(cfg)
        if start and pd.Timestamp(start) < pd.Timestamp(cov_lo):
            raise ValueError(f"PIT coverage {cov_lo}..{cov_hi} does not "
                             f"cover requested start {start}")
        if end and pd.Timestamp(end) > pd.Timestamp(cov_hi):
            raise ValueError(f"PIT coverage {cov_lo}..{cov_hi} does not "
                             f"cover requested end {end}")
    ticks = ever_member_tickers(start=start, end=tickers_end, cfg=cfg)
    if require_members and not ticks:
        raise ValueError("no PIT members overlap the requested window")
    prices = adj_close_matrix(ticks, start=start, end=end, cfg=cfg)
    if prices.empty:
        return prices, None, {}, start
    if prepare is not None:
        prices = prepare(prices)
    membership, truncated_to = membership_panel_for_window(
        prices.index, columns=list(prices.columns), cfg=cfg,
        truncate_tail=truncate_tail)
    if truncated_to is not None:
        prices = prices.loc[membership.index]
    kw = {} if rebalance is None else {"rebalance": rebalance}
    stamps = membership_stamps(membership, prices, cfg=cfg,
                               universe_basis="sp500-pit", **kw)
    stamps.update(extra_stamps or {})
    stamps.update(start_stamps)
    if truncated_to is not None:
        stamps["pit_window_truncated_to"] = truncated_to
        if warn_on_truncate:
            stamps["warning"] = truncation_warning(truncated_to)
    return prices, membership, stamps, start


class FactorPanels:
    """Factor-research inputs on one universe basis (``pit_factor_panels``):
    OHLCV panels, the ADJ_CLOSE return series, sectors, the PIT mask and
    the stamps every factor surface (MCP, CLI, ML) attaches."""

    def __init__(self, panels, prices, sector_of, cfg, universe_basis,
                 rebalance, mask=None, truncated_to=None):
        self.panels, self.prices, self.sector_of = panels, prices, sector_of
        self.cfg, self.universe_basis, self.rebalance = (cfg, universe_basis,
                                                         rebalance)
        self.mask, self.truncated_to = mask, truncated_to

    def mask_signal(self, sig):
        """Re-apply the membership mask to a derived signal (expressions
        may recombine panels); identity on the snapshot basis."""
        if self.mask is None:
            return sig
        from ..factors.prep import universe_mask
        (sig,) = universe_mask(self.mask, sig)
        return sig

    def membership_stamps(self) -> dict:
        from ..universe import membership_stamps
        if self.mask is not None:
            return membership_stamps(self.mask, self.prices,
                                     rebalance=self.rebalance, cfg=self.cfg,
                                     universe_basis="sp500-pit")
        return snapshot_stamps(self.prices, rebalance=self.rebalance,
                               cfg=self.cfg)

    def stamps(self, sector_excluded: int | None = None) -> dict:
        """Factor-analysis stamps (membership, sector basis, F5 start clip,
        coverage truncation)."""
        out = self.membership_stamps()
        out["sector_basis"] = "snapshot"
        if sector_excluded is not None:
            out["sector_excluded_no_sector"] = sector_excluded
        if self.mask is not None:
            from ..factor_lab import pit_start_stamps
            out.update(pit_start_stamps(self.prices))
        if self.truncated_to is not None:
            out["pit_window_truncated_to"] = self.truncated_to
            out["warning"] = truncation_warning(self.truncated_to)
        return out


def pit_factor_panels(cfg, universe_basis: str, fields, *, start=None,
                      rebalance: str = "ME",
                      clip_to_coverage: bool = False):
    """The one factor-panel PIT wiring (MCP ``run_factor_analysis`` /
    ``ml_signal_scores``, CLI ``factor-report``): panels masked to PIT
    membership (fail-loud), the membership mask for derived signals, and
    the stamps. `clip_to_coverage`: when the store extends past PIT
    coverage, clip the window to the coverage end and stamp it instead of
    failing. Returns None when the store is unavailable; raises
    FileNotFoundError / ValueError when PIT is unavailable."""
    from ..factor_lab import load_price_panels

    truncated_to = None
    try:
        panels, prices, sector_of = load_price_panels(
            cfg=cfg, start=start, universe_basis=universe_basis,
            fields=fields)
    except ValueError as ve:
        if not (clip_to_coverage and universe_basis == "pit"
                and "does not cover" in str(ve)):
            raise
        # Store extends past coverage: clip to the coverage end and stamp
        # the truncation (never silent, never snapshot).
        from ..universe import pit_coverage
        truncated_to = pit_coverage(cfg)[1]
        panels, prices, sector_of = load_price_panels(
            cfg=cfg, start=start, end=truncated_to,
            universe_basis=universe_basis, fields=fields)
    if panels is None:
        return None
    mask = None
    if universe_basis == "pit":
        from ..universe import membership_panel
        mask = membership_panel(prices.index, columns=list(prices.columns),
                                cfg=cfg)
    return FactorPanels(panels, prices, sector_of, cfg, universe_basis,
                        rebalance, mask=mask, truncated_to=truncated_to)


def members_payload(df, as_of: str | None) -> dict:
    """JSON payload for `universe_members_as_of` from a `members_on` frame.

    Forwards the censored-tail disclosure (`pit_tail_provisional`,
    `pit_observed_end`, `pit_extended_to`) that `members_on` attaches
    via `_pit_tail_fields`; without it a provisional-tail roster is
    indistinguishable from an observed one on the wire. Keys are always
    present (null ends when intervals are unavailable) so agents can
    rely on their presence."""
    universe_val = str(df["universe"].iloc[0]) if len(df) else "unknown"
    pit_covered = universe_val == "sp500-pit"
    out = {
        "as_of": as_of,
        "universe": universe_val,
        "universe_basis": "sp500-pit" if pit_covered else "snapshot-fallback",
        "pit_covered": pit_covered,
        "pit_tail_provisional": False,
        "pit_observed_end": None,
        "pit_extended_to": None,
        "n": len(df),
        "tickers": df["ticker"].tolist() if len(df) else [],
    }
    if pit_covered and "pit_tail_provisional" in df.columns and len(df):
        out["pit_tail_provisional"] = bool(
            df["pit_tail_provisional"].iloc[0])
        out["pit_observed_end"] = str(df["pit_observed_end"].iloc[0])
        out["pit_extended_to"] = str(df["pit_extended_to"].iloc[0])
    if not pit_covered:
        out["warning"] = (
            "PIT intervals do not cover this date; returned the current "
            "snapshot (snapshot-fallback) — do not use it for historical "
            "backtests. Build/refresh intervals via "
            "scripts/build_universe.py (fetch_universe_pit).")
    return out


def parse_weights_arg(spec: str | None) -> dict:
    """Parse 'TICKER:w,TICKER:w' into a weights dict (bad parts skipped)."""
    out: dict = {}
    for part in (spec or "").split(","):
        part = part.strip()
        if not part or ":" not in part:
            continue
        tick, _, wt = part.rpartition(":")
        try:
            out[tick.strip().upper()] = float(wt)
        except ValueError:
            continue
    return out


def parse_symbol_weights(symbols_weights: str) -> list[tuple[str, float]]:
    """'AAPL:0.25,MSFT' -> [(AAPL, 0.25), (MSFT, 1.0)] (raises on a bad
    weight, like the MCP tools always did)."""
    parts = [p.strip() for p in symbols_weights.split(",") if p.strip()]
    spec = []
    for p in parts:
        if ":" in p:
            t, w = p.rsplit(":", 1)
            spec.append((t.strip().upper(), float(w)))
        else:
            spec.append((p.upper(), 1.0))
    return spec


def split_top_level(spec: str, sep: str = ",") -> list[str]:
    """Split on `sep` outside parentheses/brackets: DSL calls such as
    '@mavg(CLOSE, 1y)' keep their argument commas. Empty parts dropped."""
    parts: list[str] = []
    depth = 0
    cur: list[str] = []
    for ch in spec or "":
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        if ch == sep and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur))
    return [p.strip() for p in parts if p.strip()]


def ingest_dispatch(ticks: list[str], cfg: dict,
                    collect_stats: bool = True) -> dict:
    """Route price ingest to the configured leg (LSE default after the
    migration; yahoo/Stooq before it)."""
    from ..ingest_lse import ingest_lse_tickers, price_source

    if price_source(cfg) == "lse":
        return ingest_lse_tickers(ticks, cfg, collect_stats=collect_stats)
    from ..ingest import ingest_tickers
    return ingest_tickers(ticks, cfg, collect_stats=collect_stats)


def refresh_prices(symbols: str | None, cfg: dict,
                   collect_stats: bool = True, log=None) -> dict:
    """Universe + price ingest + new snapshot (MCP `refresh_data`, CLI
    `refresh`). Returns {res, summary, snapshot_id, n}."""
    import contextlib

    from ..catalog import build_views, catalog_summary
    from ..store import pinned
    from ..universe import fetch_sp500_constituents, save_universe

    if symbols:
        ticks = [s.strip().upper() for s in symbols.split(",") if s.strip()]
    else:
        uni = fetch_sp500_constituents(cfg)
        save_universe(uni, cfg)
        ticks = uni["ticker"].tolist()
    if log is not None:
        log(f"refreshing {len(ticks)} tickers ...")
    res = ingest_dispatch(ticks, cfg, collect_stats=collect_stats)
    built = build_views(cfg)
    sid = built.get("snapshot_id") if isinstance(built, dict) else None
    with pinned(sid, cfg) if sid else contextlib.nullcontext():
        summary = catalog_summary(cfg)
    return {"res": res, "summary": summary, "snapshot_id": sid}


def attribution_inputs(weights: dict, factor_ids: list[str],
                       tickers: list[str] | None = None,
                       cfg: dict | None = None):
    """(port_ret, wide factor returns) for factor attribution (MCP
    `attribute_portfolio`, CLI `attribute`), or a str naming what is
    missing ("prices" / "factors")."""
    from ..catalog import adj_close_matrix, get_factor_history

    prices = adj_close_matrix(list(weights) if tickers is None else tickers,
                              cfg=cfg)
    if prices.empty:
        return "prices"
    port_ret = (prices.pct_change().fillna(0.0)
                * pd.Series(weights)).sum(axis=1)
    hist = get_factor_history(factor_ids, cfg=cfg)
    if hist.empty:
        return "factors"
    wide = hist.pivot_table(index="date", columns="factor_id",
                            values="ret").sort_index()
    wide.index = pd.to_datetime(wide.index)
    return port_ret, wide


# ------------------------------------------------------------- LSE store
def lse_frame(name: str, column: str | None = None,
              value: str | None = None,
              cfg: dict | None = None) -> pd.DataFrame:
    """Read one data/lse/*.parquet (empty frame when not fetched yet).

    With `column`/`value` only the matching rows are read (parquet filter
    pushdown: one symbol of the 45 MB candle / 32 MB statement files
    instead of the whole file -- the full read peaked at +0.3/+1.2 GB per
    call). Rows keep their file order, so results are unchanged."""
    try:
        from ..store import read_path

        p = read_path(cfg, "lse", name)
        if p.exists():
            if column is None:
                return pd.read_parquet(p)
            return pd.read_parquet(p, filters=[(column, "==", value)])
    except Exception:  # noqa: BLE001 - missing store reads as empty
        pass
    return pd.DataFrame()


def lse_has_rows(name: str, cfg: dict | None = None) -> bool:
    """True when the LSE file exists and holds rows (parquet footer only;
    False when missing or unreadable, like an empty `lse_frame`)."""
    try:
        import pyarrow.parquet as pq

        from ..store import read_path
        p = read_path(cfg, "lse", name)
        return p.exists() and pq.ParquetFile(p).metadata.num_rows > 0
    except Exception:  # noqa: BLE001
        return False


NO_LSE = "No LSE data fetched yet. Run refresh_data() first."


# ---------------------------------------------------------------- charts
# Guards the TMPDIR swap below (process-global environment).
CHART_ENV_LOCK = threading.Lock()

# Chromium-based export builds runtime state under TMPDIR, so harness
# thread-workspace tmp dirs (100+ chars, and singleton socket paths that
# cap near 108 chars) kill every launch. Exports run with a short stable
# tmp dir instead. Restored afterwards; the lock above makes the swap
# safe across threads.
CHART_TMPDIR = f"/tmp/alpha-charts-{os.getuid()}"


def save_chart_png(fig, stem: str, cfg: dict | None = None) -> Path:
    """Export one themed figure for report-forge ingest (stamp included).

    The file is `<data>/reports/charts/<stem>-<content hash>.png`: two
    concurrent calls with different content never overwrite each other's
    PNG, identical requests resolve to the same file (F18). Export is
    serialised and uses a persistent renderer (see viz.save_figure)."""
    # Chromium (kaleido) aborts when TMPDIR does not exist. MCP launchers
    # (e.g. DeerFlow) point TMPDIR at per-thread workspace dirs that may
    # not exist yet — ensure it before every export. Read os.environ
    # directly: tempfile.gettempdir() caches its first answer per process.
    for _var in ("TMPDIR", "TMP", "TEMP"):
        _d = os.environ.get(_var)
        if _d:
            os.makedirs(_d, exist_ok=True)
    with CHART_ENV_LOCK:
        return _do_save_chart_png(fig, stem, cfg)


def _do_save_chart_png(fig, stem: str, cfg: dict | None) -> Path:
    from .. import viz
    from ..config import data_dir

    out_dir = data_dir(cfg) / "reports" / "charts"
    out_dir.mkdir(parents=True, exist_ok=True)
    os.makedirs(CHART_TMPDIR, exist_ok=True)
    width, height = 1500, 750
    cap = viz.caption(asof=None, source="alpha_engine chart library")
    path = viz.unique_png_path(out_dir, stem, fig, width, height, cap)
    saved = {var: os.environ.get(var) for var in ("TMPDIR", "TMP", "TEMP")}
    for var in saved:
        os.environ[var] = CHART_TMPDIR
    try:
        return viz.save_figure(fig, path, width=width, height=height,
                               caption_text=cap)
    finally:
        for var, val in saved.items():
            if val is None:
                os.environ.pop(var, None)
            else:
                os.environ[var] = val
