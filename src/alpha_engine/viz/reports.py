"""Engine-wired reports: load data, run the engine, build the figures
(viz.figures) and write them (viz.render)."""
from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from . import render
from .figures.equity import (comps_bars, event_timeline, price_levels,
                             price_technicals, returns_dist, scenario_fan)
from .figures.portfolio import (brinson_effects, risk_decomposition,
                                sector_allocation, weights_donut)
from .figures.tearsheet import (coverage, equity_drawdown, ic_decay, ic_series,
                                metrics_table, quantile_wealth)

# ------------------------------------------------------------------ #
# high-level reports wired to engine outputs
# ------------------------------------------------------------------ #
def backtest_report_figs(start: str | None = None,
                         lookback_days: int = 126, top_n: int = 10,
                         rebalance: str = "ME", fees: float = 0.0005,
                         theme: str | dict | None = None,
                         universe_basis: str = "pit",
                         cfg: dict | None = None
                         ) -> tuple[list[tuple[str, go.Figure]], dict]:
    """Momentum backtest tearsheet: metrics table + equity/drawdown.

    PIT by default: prices are the ever-member union and the runner
    masks per date to intervals membership; missing/uncovered
    intervals raise (fail-loud). `"snapshot"` uses today's universe
    and is stamped survivorship-biased in the returned meta."""
    if universe_basis not in ("pit", "snapshot"):
        raise ValueError(
            f"universe_basis must be 'pit' or 'snapshot', got {universe_basis!r}")
    from ..backtest.engine import run_cross_sectional_momentum
    from ..catalog import adj_close_matrix
    from ..config import resolve_config
    from ..universe import (ever_member_tickers, load_universe,
                           membership_stamps, membership_panel_for_window,
                           pit_default_start)

    cfg = resolve_config(cfg)   # library boundary: explicit cfg wins
    membership = None
    truncated_to = None
    if universe_basis == "pit":
        start, start_stamps = pit_default_start(start, cfg)
        ticks = ever_member_tickers(start=start, cfg=cfg)
        prices = adj_close_matrix(ticks, start=start, cfg=cfg)
        if prices.empty:
            raise RuntimeError("no local price data; run refresh_data first")
        membership, truncated_to = membership_panel_for_window(
            prices.index, columns=list(prices.columns), cfg=cfg,
            truncate_tail=True)
        if truncated_to is not None:
            prices = prices.loc[membership.index]
        stamps = membership_stamps(membership, prices, rebalance=rebalance,
                                   cfg=cfg, universe_basis="sp500-pit")
        stamps.update(start_stamps)
        if truncated_to is not None:
            stamps["pit_window_truncated_to"] = truncated_to
    else:
        uni = load_universe(cfg)
        prices = adj_close_matrix(uni["ticker"].tolist(), start=start, cfg=cfg)
        if prices.empty:
            raise RuntimeError("no local price data; run refresh_data first")
        snap = pd.DataFrame(True, index=prices.index, columns=prices.columns)
        stamps = membership_stamps(snap, prices, rebalance=rebalance,
                                   cfg=cfg, universe_basis="snapshot")
    res = run_cross_sectional_momentum(
        prices, lookback_days=lookback_days, top_n=top_n,
        rebalance=rebalance, fees=fees, start=start, membership=membership)
    eq = pd.Series(res["equity"], dtype=float)
    spy = prices.get("SPY")
    bench = ((1 + spy.pct_change().fillna(0.0)).cumprod()
             if spy is not None else None)
    figs = [
        ("performance", equity_drawdown(eq, bench, theme=theme)),
        ("metrics", metrics_table(res["metrics"], theme=theme)),
    ]
    return figs, {"n_days": int(len(eq)),
                  **stamps,
                  **{k: round(float(v), 4)
                     for k, v in res["metrics"].items()
                     if isinstance(v, (int, float)) and np.isfinite(v)}}


def factor_report_figs(signal_name: str = "", expression: str = "",
                       q: int = 5, horizon: int = 21,
                       rebalance: str = "ME", start: str | None = None,
                       sector_neutralize: bool = False,
                       theme: str | dict | None = None,
                       universe_basis: str = "pit",
                       cfg: dict | None = None
                       ) -> tuple[list[tuple[str, go.Figure]], dict]:
    """Single-factor tearsheet: quantiles, IC series, decay, coverage.

    PIT by default via `load_price_panels` masking; stamps are
    returned in the meta dict. `"snapshot"` is stamped as such."""
    if universe_basis not in ("pit", "snapshot"):
        raise ValueError(
            f"universe_basis must be 'pit' or 'snapshot', got {universe_basis!r}")
    from ..config import resolve_config
    from ..factor_lab import (builtin_signal, load_price_panels,
                             pit_start_stamps, signal_fields)
    from ..factors.quantiles import factor_report
    from ..universe import membership_panel, membership_stamps, pit_coverage

    cfg = resolve_config(cfg)   # library boundary: explicit cfg wins
    pit_end = pit_coverage(cfg)[1] if universe_basis == "pit" else None
    truncated_to = None
    if universe_basis == "pit":
        try:
            panels, prices, sector_of = load_price_panels(
                cfg=cfg, start=start, universe_basis=universe_basis,
                fields=signal_fields(expression, signal_name))
        except ValueError as ve:
            if "does not cover" not in str(ve):
                raise
            panels, prices, sector_of = load_price_panels(
                cfg=cfg, start=start, end=pit_end,
                universe_basis=universe_basis,
                fields=signal_fields(expression, signal_name))
            truncated_to = pit_end
    else:
        panels, prices, sector_of = load_price_panels(
            cfg=cfg, start=start, universe_basis=universe_basis,
                fields=signal_fields(expression, signal_name))
    if panels is None:
        raise RuntimeError("local store unavailable; run refresh_data first")
    sig, err = builtin_signal(expression, signal_name, panels)
    if sig is None:
        raise ValueError(err or "could not resolve signal")
    label = signal_name or expression[:32]
    if sector_neutralize:
        if sector_of is None:
            raise RuntimeError("universe sectors unavailable")
        from ..factor_lab import sector_neutralize as _neutralize
        sig, _no_sector = _neutralize(sig, sector_of)

    rep = factor_report(sig, prices, q=q, horizons=[horizon],
                        rebalance=rebalance)
    qb = rep["quantiles"]
    # decay panel spans the standard horizon ladder (main IC stays at
    # the user's horizon); cheap since signal ranking is now hoisted
    from ..factors.ic import ic_decay as _ic_decay
    decay_full = _ic_decay(sig, prices,
                           horizons=[1, 5, 10, 21, 63, 126, 252])
    figs = [
        ("quantiles", quantile_wealth(qb["wealth"], theme=theme)),
        ("ic_series", ic_series(rep["ic"], theme=theme)),
        ("ic_decay", ic_decay(decay_full, theme=theme)),
        ("coverage", coverage(qb["coverage"], theme=theme)),
    ]
    ls = rep["long_short_metrics"]
    ic_mean = float(rep["ic_summary"].get("ic_mean", np.nan))
    ls_sharpe = float(ls.get("sharpe", np.nan)) if isinstance(ls, dict) \
        else np.nan
    if universe_basis == "pit":
        mask = membership_panel(prices.index, columns=list(prices.columns),
                                cfg=cfg)
        stamps = membership_stamps(mask, prices, rebalance=rebalance,
                                   cfg=cfg, universe_basis="sp500-pit")
        stamps.update(pit_start_stamps(prices))
    else:
        snap = pd.DataFrame(True, index=prices.index, columns=prices.columns)
        stamps = membership_stamps(snap, prices, rebalance=rebalance,
                                   cfg=cfg, universe_basis="snapshot")
    stamps["sector_basis"] = "snapshot"
    if truncated_to is not None:
        stamps["pit_window_truncated_to"] = truncated_to
        stamps["warning"] = (
            f"price window extends past PIT coverage; truncated "
            f"to {truncated_to} (refresh intervals via "
            f"fetch_universe_pit to extend)")
    return figs, {"signal": label, "q": q, "horizon": horizon,
                  "rebalance": rebalance,
                  **stamps,
                  "ic_mean": round(ic_mean, 4) if np.isfinite(ic_mean) else None,
                  "ls_sharpe": round(ls_sharpe, 4) if np.isfinite(ls_sharpe)
                  else None,
                  "coverage_last": int(qb["coverage"].iloc[-1])}


def single_name_report_figs(symbol: str, start: str | None = None,
                              comps: pd.Series | dict | None = None,
                              comps_metric: str = "",
                              highlight: list[str] | None = None,
                              scenario: pd.DataFrame | dict | None = None,
                              events: pd.DataFrame | list | None = None,
                              levels: dict[str, float] | list[float] | None = None,
                              theme: str | dict | None = None,
                              cfg: dict | None = None
                              ) -> tuple[list[tuple[str, go.Figure]], dict]:
    """Single-name tearsheet: price/technicals + return distribution.

    Optional exhibits attach when their inputs are given: peer comps,
    scenario fan (bear/base/bull frame), catalyst timeline, key price
    levels. Price/volume come from the local store.
    """
    from ..catalog import price_history
    sym = str(symbol).upper()
    raw = price_history(sym, start=start, cfg=cfg)
    if raw.empty:
        raise RuntimeError(
            f"no local price history for {sym}; run refresh_data first")
    raw = raw.copy()
    raw["date"] = pd.to_datetime(raw["date"])
    raw = raw.sort_values("date").set_index("date")
    col = "adj_close" if "adj_close" in raw.columns else "close"
    px = pd.Series(raw[col], dtype=float).dropna()
    vol = pd.Series(raw["volume"], dtype=float).reindex(px.index) \
        if "volume" in raw.columns else None
    figs = [
        ("price & momentum", price_technicals(px, vol, theme=theme)),
        ("return distribution",
         returns_dist(px.pct_change().dropna(), theme=theme)),
    ]
    if comps is not None:
        figs.append(("peer comps", comps_bars(
            comps, metric_name=comps_metric,
            highlight=highlight or [sym], theme=theme)))
    if scenario is not None:
        figs.append(("scenario fan", scenario_fan(
            pd.DataFrame(scenario), theme=theme)))
    if events is not None:
        figs.append(("catalysts", event_timeline(
            events, px, theme=theme)))
    if levels is not None:
        figs.append(("key levels", price_levels(px, levels, theme=theme)))
    meta = {"symbol": sym, "n_days": int(len(px)),
            "last_close": round(float(px.iloc[-1]), 2),
            "first_date": str(px.index[0].date()),
            "last_date": str(px.index[-1].date())}
    return figs, meta


def portfolio_report_figs(weights: pd.Series | dict,
                          bench_weights: pd.Series | dict | None = None,
                          sector_of: pd.Series | dict | None = None,
                          brinson: dict | None = None,
                          risk: dict | None = None,
                          theme: str | dict | None = None
                          ) -> tuple[list[tuple[str, go.Figure]], dict]:
    """Portfolio review: composition, sectors, attribution, risk.

    weights: {ticker: weight} (renormalized). bench_weights/sector_of
    add the sector-vs-benchmark panel; brinson is a
    brinson_attribution-style dict (periods frame plus a 'cumulative'
    (or 'cumulative_active', as the brinson_attribution MCP tool
    returns) series; JSON round-trips accepted); risk is a
    portfolio_risk-style dict. Panels render for whichever inputs are
    given so the review degrades gracefully.
    """
    w = pd.Series(dict(weights), dtype=float).dropna()
    w = w[w != 0]
    if len(w) == 0:
        raise ValueError("weights is empty")
    w = w / w.sum()
    figs: list[tuple[str, go.Figure]] = [
        ("weights", weights_donut(w, theme=theme)),
    ]
    if sector_of is not None:
        sec = pd.Series(dict(sector_of)).reindex(w.index).fillna("Unknown")
        port_sec = w.groupby(sec.values).sum().sort_values(ascending=False)
        bench_sec = None
        if bench_weights is not None:
            bw = pd.Series(dict(bench_weights), dtype=float)
            bsec = pd.Series(dict(sector_of)).reindex(bw.index) \
                .fillna("Unknown")
            bench_sec = bw.groupby(bsec.values).sum()
        figs.append(("sectors", sector_allocation(
            port_sec, bench_sec, theme=theme)))
    if brinson is not None:
        per = pd.DataFrame(brinson["periods"])
        if "date" in per.columns:
            per = per.set_index("date")
        cum = brinson.get("cumulative", brinson.get("cumulative_active"))
        figs.append(("attribution", brinson_effects(
            per, pd.Series(cum) if cum is not None else None,
            theme=theme)))
    if risk is not None:
        figs.append(("risk", risk_decomposition(dict(risk), theme=theme)))
    top = w.idxmax()
    meta = {"n_names": int(len(w)), "top_name": str(top),
            "top_weight": round(float(w.max()), 4),
            "herfindahl": round(float((w ** 2).sum()), 4)}
    return figs, meta


def build_report(kind: str, out_path: Path | None = None,
                 offline: bool = False, png_dir: str | Path | None = None,
                 png_scale: int = 2,
                 theme: str | dict | None = None,
                 intro: str | None = None, cfg: dict | None = None,
                 **kwargs) -> dict:
    """Build a named report and write the HTML.

    kind: 'backtest' | 'factor' (quant tearsheets) | 'single_name'
    (single-name equity note) | 'portfolio' (portfolio review).
    png_dir: when given, every figure is also exported to PNG there (via
    save_figure) so the same exhibits can feed print reports; the returned
    dict gains a 'pngs' name->path mapping.
    theme: 'quantflow-dark' | 'quantflow-light' (or a palette dict)
    restyles all figures in the QuantFlow identity.
    intro: optional narrative lead-in rendered under the report header.
    cfg: the engine configuration (the op adapters pass their frozen
    ``OpContext.cfg``); None resolves the shell's config once, here at
    the library boundary.

    Wall clock: only metadata reads it -- the default file name's
    timestamp, the page's generation stamp and ``build_seconds``; every
    number in the report comes from the data and the arguments.
    """
    from ..config import resolve_config
    cfg = resolve_config(cfg)
    t0 = time.perf_counter()
    if kind == "backtest":
        figs, meta = backtest_report_figs(**kwargs, theme=theme, cfg=cfg)
        stem = f"backtest_lb{kwargs.get('lookback_days', 126)}"
        title = "Momentum Backtest Report"
    elif kind == "factor":
        figs, meta = factor_report_figs(**kwargs, theme=theme, cfg=cfg)
        stem = f"factor_{meta.get('signal', 'expr')}"
        title = f"Factor Report — {meta.get('signal', '')}"
    elif kind == "single_name":
        figs, meta = single_name_report_figs(**kwargs, theme=theme,
                                             cfg=cfg)
        stem = f"single_name_{kwargs.get('symbol', 'unknown')}"
        title = f"Single-Name Report — {meta.get('symbol', '')}"
    elif kind == "portfolio":
        figs, meta = portfolio_report_figs(**kwargs, theme=theme)
        stem = "portfolio"
        title = "Portfolio Review"
    else:
        raise ValueError(
            "kind must be 'backtest', 'factor', 'single_name' or 'portfolio'")
    if out_path is None:
        # Default name: timestamp + content hash of the figures/meta, so
        # concurrent builds in the same second never share a file (F18).
        h = hashlib.sha256(json.dumps(
            [title, meta, intro, offline], sort_keys=True,
            default=str).encode("utf-8"))
        for _name, _fig in figs:
            h.update(_fig.to_json().encode("utf-8"))
        out_path = render.reports_dir(cfg) / (
            f"{stem}_{datetime.now():%Y%m%d_%H%M%S}"
            f"_{h.hexdigest()[:8]}.html")
    path = render.assemble_report(figs, Path(out_path), title, meta=meta,
                                  offline=offline, intro=intro)
    result = {
        "path": str(path),
        "size_kb": round(path.stat().st_size / 1024, 1),
        "charts": [name for name, _ in figs],
        "build_seconds": round(time.perf_counter() - t0, 2),
        "meta": meta,
    }
    if png_dir is not None:
        pngs = {}
        for name, fig in figs:
            slug = "".join(c if c.isalnum() or c in "-_" else "-"
                           for c in str(name).strip().lower()) or "fig"
            # content-hashed name: callers' shared png_dirs never see two
            # reports overwrite each other's `<slug>.png` (F18)
            pngs[name] = str(render.save_figure(
                fig, render.unique_png_path(png_dir, slug, fig, png_scale),
                scale=png_scale))
        result["pngs"] = pngs
    return result
