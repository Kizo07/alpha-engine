"""Factor lab: convenience glue between the local data store and the
factor research toolkit (used by MCP tools and the CLI).

Loads price panels once, resolves built-in or expression-defined signals,
and returns JSON-ready analysis summaries.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .catalog import _connect_ro, adj_close_matrix, panel_engine
from .config import resolve_config
from .factors.prep import zscore_norm
from .factors.quantiles import factor_report
from .indicators import momentum_score, rolling_volatility, rsi

logger = logging.getLogger(__name__)

BUILTIN_SIGNALS = (
    "mom_21d", "mom_63d", "mom_126d", "mom_252d",
    "vol_63d", "vol_126d", "rsi_14", "reversal_5d",
)


def universe_sectors(cfg: dict | None = None) -> pd.Series | None:
    """ticker -> gics_sector mapping from the local universe parquet."""
    try:
        from .store import read_path
        path = read_path(cfg, "meta", "universe.parquet")
        if not path.exists():
            return None
        uni = pd.read_parquet(path)
        if "ticker" not in uni.columns:
            return None
        col = "gics_sector" if "gics_sector" in uni.columns else \
            ("sector" if "sector" in uni.columns else None)
        if col is None:
            return None
        s = uni.set_index("ticker")[col].astype(str)
        s.index = pd.Index([str(t).upper() for t in s.index], name="ticker")
        dup = pd.Series(s.index).duplicated().to_numpy()
        return pd.Series(np.asarray(s)[~dup], index=s.index[~dup],
                         name="sector")
    except Exception as e:  # pragma: no cover - defensive
        logger.warning("universe sectors unavailable: %s", e)
        return None


def _apply_universe_basis(panels: dict, cfg: dict | None,
                            universe_basis: str) -> dict:
    """Mask panels to PIT membership (or pass through for snapshot).

    PIT masking uses the intervals-built membership panel aligned to
    the ADJ_CLOSE panel and the existing `universe_mask`; masked-out
    cells become NaN. Missing/uncovered intervals raise (fail-loud).
    """
    if universe_basis == "snapshot":
        return panels
    if universe_basis != "pit":
        raise ValueError(
            f"universe_basis must be 'pit' or 'snapshot', got {universe_basis!r}")
    from .extdata.universe_pit import load_membership_panel
    from .factors.prep import universe_mask
    prices = panels["ADJ_CLOSE"]
    mask = load_membership_panel(cfg, prices.index, columns=prices.columns)
    keys = list(panels.keys())
    masked = universe_mask(mask, *[panels[k] for k in keys])
    return dict(zip(keys, masked))


PANEL_FIELDS = ("OPEN", "HIGH", "LOW", "CLOSE", "ADJ_CLOSE", "VOLUME")


def signal_fields(expression: str = "", signal_name: str = "") -> list[str]:
    """Panels a signal needs (ADJ_CLOSE always: it is the return series).
    Built-ins read CLOSE; expressions read the panel names they mention."""
    import re
    if expression and expression.strip():
        used = set(re.findall(r"\b(" + "|".join(PANEL_FIELDS) + r")\b",
                              expression))
    else:
        used = {"CLOSE"}
    return [f for f in PANEL_FIELDS if f in used or f == "ADJ_CLOSE"]


def load_price_panels(cfg: dict | None = None,
                      start: str | None = None,
                      end: str | None = None,
                      universe_basis: str = "pit",
                      fields: list[str] | tuple[str, ...] | None = None):
    """Load OHLCV panels + sector map from the local store.

    Returns (panels, prices, sector_of); panels is None when the store is
    unavailable/empty. Panels keys: CLOSE/OPEN/HIGH/LOW/VOLUME/ADJ_CLOSE,
    or only `fields` (+ ADJ_CLOSE) when given -- each panel is a full
    dates x tickers pivot, so loading only what a signal needs (see
    `signal_fields`) is the main memory lever.
    Wide-panel construction uses the polars fast path when enabled
    (performance.panel_engine), falling back to pandas otherwise.

    `universe_basis="pit"` (default) masks every panel to point-in-time
    S&P 500 membership per date via the intervals table; intervals
    missing/uncovered raise FileNotFoundError/ValueError (never a
    silent snapshot). With `start=None` the PIT window starts at the
    coverage start when the store predates it (F5); the clip is
    recorded as ``prices.attrs["pit_window_start_clipped_to"]`` (see
    `pit_start_stamps`) and must be stamped by callers. `"snapshot"`
    preserves the legacy all-store behaviour and must be stamped as such
    by callers.
    """
    if universe_basis not in ("pit", "snapshot"):
        raise ValueError(
            f"universe_basis must be 'pit' or 'snapshot', got {universe_basis!r}")
    cfg = resolve_config(cfg)
    start_stamps: dict = {}
    if universe_basis == "pit" and start is None:
        from .universe import pit_default_start
        start, start_stamps = pit_default_start(None, cfg)
    cols = [f.lower() for f in PANEL_FIELDS
            if fields is None or f in {str(x).upper() for x in fields}
            or f == "ADJ_CLOSE"]
    panels, prices, sector_of = _load_price_panels(cfg, start, end,
                                                   universe_basis, cols)
    if prices is not None and start_stamps:
        for frame in panels.values():
            frame.attrs.update(start_stamps)
    return panels, prices, sector_of


def pit_start_stamps(prices) -> dict:
    """The F5 start-clip stamp recorded by `load_price_panels` (or {})."""
    from .universe import PIT_START_STAMP
    v = getattr(prices, "attrs", {}).get(PIT_START_STAMP)
    return {PIT_START_STAMP: v} if v else {}


def _load_price_panels(cfg: dict, start: str | None, end: str | None,
                       universe_basis: str, cols: list[str]):
    from .store import effective_end
    end = effective_end(end)   # AsOf look-ahead guard (SQL path too)
    # Snapshot panel store: the dense panels were pivoted once at build
    # time and are memory-mapped (shared page cache across processes);
    # frames are read-only views, identical to the pivots below.
    from .store import price_panels
    try:
        panels = price_panels(cols, start, end, cfg)
        have_store = True
    except Exception:  # noqa: BLE001 - LookupError / unparsable bound
        have_store = False
    if have_store:
        if panels is None:
            return None, None, None
        # Masking is outside the degrade-try: PIT errors fail loud.
        panels = _apply_universe_basis(panels, cfg, universe_basis)
        return panels, panels["ADJ_CLOSE"], universe_sectors(cfg)
    con = _connect_ro(cfg)
    if con is None:
        return None, None, None
    try:
        q = f"SELECT date, ticker, {', '.join(cols)} FROM prices"
        params: list = []
        # Calendar read defence (roadmap 0.2): same weekday predicate
        # as catalog.py so factor panels never see vendor weekend bars
        # (the raw view bypasses the dbt stg_prices gate).
        conds = ["extract(dow from cast(date as date)) not in (0, 6)"]
        if start:
            conds.append("date >= CAST(? AS DATE)")
            params.append(start)
        if end:
            conds.append("date <= CAST(? AS DATE)")
            params.append(end)
        if conds:
            q += " WHERE " + " AND ".join(conds)

        if panel_engine(cfg) == "polars":
            panels = None
            try:
                import polars as pl
                long = pl.from_arrow(
                    con.execute(q, params).to_arrow_table()).sort("date")
                if long.height == 0:
                    raise ValueError("empty store")
                panels = {}
                for col in cols:
                    # ffill keeps stale-but-listed names usable (same
                    # convention as the momentum runner); leading NaNs still
                    # exclude not-yet-listed names
                    wide = (long.pivot(on="ticker", index="date", values=col)
                              .with_columns(pl.all().forward_fill())
                              .to_pandas().set_index("date"))
                    panels[col.upper()] = wide[sorted(wide.columns)]
            except ValueError:
                panels = None
            except Exception as e:  # degrade to the pandas path
                logger.warning("polars panel path failed (%s); using pandas", e)
                panels = None
            if panels is not None:
                # Masking is outside the degrade-try: PIT errors fail loud.
                panels = _apply_universe_basis(panels, cfg, universe_basis)
                return panels, panels["ADJ_CLOSE"], universe_sectors(cfg)

        df = con.execute(q, params).fetchdf()
    finally:
        con.close()
    if df.empty:
        return None, None, None
    df["date"] = pd.to_datetime(df["date"])
    panels = {}
    for col in cols:
        # ffill keeps stale-but-listed names usable (same convention as the
        # momentum runner); leading NaNs still exclude not-yet-listed names
        panels[col.upper()] = (
            df.pivot(index="date", columns="ticker", values=col)
            .sort_index().ffill())
    panels = _apply_universe_basis(panels, cfg, universe_basis)
    prices = panels["ADJ_CLOSE"]
    return panels, prices, universe_sectors(cfg)


def sector_neutralize(signal: pd.DataFrame, sector_of: pd.Series
                      ) -> tuple[pd.DataFrame, list[str]]:
    """Demean the signal within (snapshot) sectors.

    Names without a sector cannot be neutralized; they are excluded from
    the returned panel (and listed) instead of failing the whole run --
    the convention of every caller (MCP, CLI, reports)."""
    from .factors.prep import group_neutralize
    known = signal.columns.intersection(pd.Index(sector_of.dropna().index))
    excluded = [str(c) for c in signal.columns if c not in known]
    if excluded:
        signal = signal[known]
    return group_neutralize(signal, sector_of), excluded


def builtin_signal(expression: str, signal_name: str,
                   panels: dict[str, pd.DataFrame]):
    """Resolve a signal from an expression DSL or a built-in name.

    Returns (signal_panel, error_message).
    """
    name = (signal_name or "").strip().lower()
    if expression and expression.strip():
        from .factors.expressions import evaluate_expression
        try:
            sig = evaluate_expression(expression.strip(), panels)
        except Exception as e:
            return None, f"expression failed: {e}"
        if not isinstance(sig, pd.DataFrame) or sig.empty:
            return None, "expression produced no panel"
        return sig.dropna(how="all"), ""
    if not name:
        return None, (f"provide 'expression' or 'signal_name' "
                      f"(one of {', '.join(BUILTIN_SIGNALS)})")
    prices = panels.get("CLOSE")
    if prices is None:
        return None, "close panel unavailable"
    if name.startswith("mom_"):
        lookback = int(name.split("_")[1].rstrip("d"))
        sig = momentum_score(prices, lookback=lookback)
    elif name.startswith("vol_"):
        lookback = int(name.split("_")[1].rstrip("d"))
        sig = -rolling_volatility(prices, window=lookback)  # low-vol anomaly
    elif name == "rsi_14":
        sig = -rsi(prices, window=14)
    elif name == "reversal_5d":
        sig = -(prices / prices.shift(5) - 1.0)
    else:
        return None, f"unknown signal_name '{name}'"
    return zscore_norm(sig), ""


def run_analysis(signal: pd.DataFrame, prices: pd.DataFrame, q: int = 5,
                 horizons: list[int] | None = None,
                 rebalance: str = "ME") -> dict:
    """Run the full tearsheet and return a compact JSON-safe summary."""
    horizons = horizons or [21]
    report = factor_report(signal, prices, q=q, horizons=horizons,
                           rebalance=rebalance)
    qb = report["quantiles"]
    ic_sum = report["ic_summary"]

    def _clean_float(x):
        x = float(x)
        return round(x, 6) if np.isfinite(x) else None

    summary = {
        "ic": {k: (_clean_float(v) if isinstance(v, float) else v)
               for k, v in ic_sum.items()},
        "ic_decay": {
            str(h): {k: (_clean_float(v) if isinstance(v, float) else v)
                     for k, v in row.items()}
            for h, row in report["ic_decay"].iterrows()},
        "quantiles": {
            str(b): {k: (_clean_float(v) if isinstance(v, float) else v)
                     for k, v in metrics.items()}
            for b, metrics in qb["metrics"].items()},
        "avg_one_way_turnover": {k: _clean_float(v)
                                 for k, v in qb["avg_turnover"].items()},
        "coverage_last": int(qb["coverage"].iloc[-1]) if len(qb["coverage"]) else 0,
        "n_rebalances": int(len(qb["coverage"])),
        "q": q,
        "horizons": horizons,
        "rebalance": rebalance,
    }
    return summary
