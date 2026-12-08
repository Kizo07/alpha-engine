"""Viz ops: themed PNG charts and interactive HTML reports.

Charts are `light` (in-process in the daemon, so the persistent kaleido
renderer is reused: ~0.05 s per export instead of 0.6-2 s per fork)."""
from __future__ import annotations

import json

import pandas as pd

from ..core.ontology import (ChartArtifact, ChartBarsRequest,
                             ChartFanRequest, ChartFundamentalsRequest,
                             ChartPriceRequest, ErrorKind, OpError, Report,
                             RenderReportRequest, contract_error, fail)
from ..core.registry import OpContext, op
from ._common import (NO_LSE, lse_frame, lse_has_rows, parse_weights_arg,
                      save_chart_png)


def _slug(title: str) -> str:
    return "".join(c if c.isalnum() else "-" for c in title.lower())[:40]


@op("chart_bars", request=ChartBarsRequest, response=ChartArtifact,
    cost="light", artifacts=True,
    example={"title": "Betas", "labels": ["mkt", "smb"],
             "values": [1.1, -0.2], "signed": True},
    brief="Themed sorted bar PNG for agent-computed numbers (2..24 unique "
          "labels, equal-length values; mismatches raise). signed=True "
          "only for true deltas. Never hand-roll matplotlib. Returns JSON "
          "{path, title, bars}.")
def chart_bars(req: ChartBarsRequest, ctx: OpContext) -> str:
    """Themed sorted bars for agent-computed numbers (factor betas, price
    levels, scenario targets). NEVER hand-roll matplotlib for flagship
    exhibits — every figure here carries the QuantFlow theme and a
    provenance stamp report-forge's variety check accepts.

    labels/values must have equal length (2..24 items); a mismatch
    raises instead of plotting misaligned bars. Labels must be unique;
    duplicates raise naming the repeated labels (they would otherwise
    collapse to one bar with last-value-wins). signed=True shows
    explicit +/- signs — only for true deltas (attribution effects,
    spreads); default False leaves unsigned quantities (levels,
    weights, counts) unprefixed. Returns JSON {path, title, bars} with
    an absolute host PNG path for save_asset."""
    from .. import viz as _viz

    title, labels, values = req.title, req.labels, req.values
    if len(labels) != len(values):
        raise contract_error(
            "labels and values must have equal length "
            f"(got {len(labels)} labels, {len(values)} values).",
            kind=ErrorKind.INVALID_PARAM)
    seen, dupes = set(), []
    for _lb in (str(x) for x in labels):
        if _lb in seen and _lb not in dupes:
            dupes.append(_lb)
        seen.add(_lb)
    if dupes:
        raise contract_error(
            "labels must be unique "
            f"(duplicate labels: {', '.join(dupes)}).",
            kind=ErrorKind.INVALID_PARAM)
    if not 2 <= len(labels) <= 24:
        raise fail(ErrorKind.INVALID_PARAM, "need between 2 and 24 bars.")
    try:
        mapping = {str(lb): float(v)
                   for lb, v in zip(labels, values)}
    except (TypeError, ValueError):
        raise fail(ErrorKind.INVALID_PARAM,
                   "values must be numeric.") from None
    fig = _viz.attribution_bars(mapping, title=title or "Bars",
                                signed=req.signed)
    path = save_chart_png(fig, f"bars-{_slug(title)}", ctx.cfg)
    return json.dumps({"path": str(path), "title": title,
                       "bars": len(mapping)})


@op("chart_fundamentals", request=ChartFundamentalsRequest,
    response=ChartArtifact, cost="light", artifacts=True,
    example={"symbol": "AAPL"})
def chart_fundamentals(req: ChartFundamentalsRequest,
                       ctx: OpContext) -> str:
    """Themed statement bars for one symbol from LSE fundamentals
    (latest-period revenue and margins). Same no-matplotlib rule as
    chart_bars. Returns JSON {path, symbol, metrics}."""
    from .. import viz as _viz

    symbol = req.symbol
    sym = symbol.strip().upper()
    if not lse_has_rows("fundamentals_reports.parquet", ctx.cfg):
        raise fail(ErrorKind.DATA_UNAVAILABLE, NO_LSE)
    sub = lse_frame("fundamentals_reports.parquet", "symbol", sym,
                    cfg=ctx.cfg).copy()
    if sub.empty:
        raise fail(ErrorKind.NOT_FOUND, f"No LSE data for {symbol}.")
    sub["date"] = pd.to_datetime(sub["date"])
    latest = sub[sub["date"] == sub["date"].max()]
    want = ["revenue", "grossProfit", "operatingIncome", "netIncome"]
    got = {m: float(latest[latest["metric"] == m]["val"].iloc[0])
           for m in want if (latest["metric"] == m).any()}
    if not got:
        raise fail(ErrorKind.NOT_FOUND,
                   f"No statement metrics for {symbol} in the latest period.")
    fig = _viz.comps_bars(got, metric_name="USD",
                          title=f"{sym} latest statement")
    path = save_chart_png(fig, f"fundamentals-{sym}", ctx.cfg)
    return json.dumps({"path": str(path), "symbol": sym,
                       "metrics": sorted(got)})


@op("chart_fan", request=ChartFanRequest, response=ChartArtifact,
    cost="light", artifacts=True,
    example={"title": "Scenarios", "labels": ["2025", "2026"],
             "bear": [90, 80], "base": [100, 110], "bull": [110, 130]})
def chart_fan(req: ChartFanRequest, ctx: OpContext) -> str:
    """Themed bear/base/bull projection fan from JSON arrays (all four
    lists equal length, 2..12 points). Same no-matplotlib rule as
    chart_bars. Returns JSON {path, title, paths}."""
    from .. import viz as _viz

    title, labels = req.title, req.labels
    bear, base, bull = req.bear, req.base, req.bull
    n = len(labels)
    if not (len(bear) == len(base) == len(bull) == n) or not 2 <= n <= 12:
        raise fail(ErrorKind.INVALID_PARAM,
                   "labels/bear/base/bull must have equal length "
                   "(2..12 points).")
    try:
        proj = pd.DataFrame({"bear": [float(v) for v in bear],
                             "base": [float(v) for v in base],
                             "bull": [float(v) for v in bull]},
                            index=list(labels))
    except (TypeError, ValueError):
        raise fail(ErrorKind.INVALID_PARAM,
                   "bear/base/bull must be numeric.") from None
    fig = _viz.scenario_fan(proj, title=title or "Scenario fan")
    path = save_chart_png(fig, f"fan-{_slug(title)}", ctx.cfg)
    return json.dumps({"path": str(path), "title": title, "paths": 3})


@op("chart_price", request=ChartPriceRequest, response=ChartArtifact,
    cost="light", artifacts=True,
    example={"symbol": "MSFT", "start": "2024-01-02", "end": "2024-03-28",
             "style": "candles"},
    brief="Themed price PNG from the local store: line (+volume, RSI) or "
          "OHLC candles. Returns JSON {path, symbol, style, rows, start, "
          "end}.")
def chart_price(req: ChartPriceRequest, ctx: OpContext) -> str:
    """Light single-PNG price chart from the local store: line (+volume +
    RSI) or OHLC candles. Use this for quick price exhibits; use
    render_report single_name for the full HTML tearsheet. NEVER
    hand-roll matplotlib — figures here carry the theme and stamp.
    Returns JSON {path, symbol, style, rows, start, end}."""
    from ..catalog import price_history

    start, end, style = req.start, req.end, req.style
    if style not in ("line", "candles"):
        raise fail(ErrorKind.INVALID_PARAM, "style must be 'line|candles'.")
    sym = req.symbol.strip().upper()
    df = price_history(sym, start=start, end=end, cfg=ctx.cfg)
    if df.empty:
        raise fail(ErrorKind.NOT_FOUND, f"No local data for {sym}.")
    if start is None and len(df) > 504:
        df = df.tail(504)
    dates = pd.to_datetime(df["date"])
    price = pd.Series(df["adj_close"].astype(float).to_numpy(),
                      index=pd.DatetimeIndex(dates))
    start_s, end_s = str(dates.min().date()), str(dates.max().date())
    from .. import viz

    if style == "candles":
        ohlc = pd.DataFrame({
            "open": df["open"].astype(float).to_numpy(),
            "high": df["high"].astype(float).to_numpy(),
            "low": df["low"].astype(float).to_numpy(),
            "close": df["close"].astype(float).to_numpy()},
            index=price.index)
        fig = viz.price_technicals(price, volume=None, ohlc=ohlc,
                                   title=f"{sym} OHLC")
    else:
        vol = pd.Series(df["volume"].astype(float).to_numpy(),
                        index=price.index)
        fig = viz.price_technicals(price, volume=vol,
                                   title=f"{sym} price, volume & momentum")
    path = save_chart_png(fig, f"price-{style}-{sym}-{start_s}-{end_s}",
                          ctx.cfg)
    return json.dumps({"path": str(path), "symbol": sym, "style": style,
                       "rows": int(len(df)), "start": start_s,
                       "end": end_s})


@op("render_report", request=RenderReportRequest, response=Report,
    cost="heavy", artifacts=True, pit="required",
    example={"report": "single_name", "symbol": "AAPL",
             "start": "2024-01-02"},
    brief="Interactive HTML research report (plotly), returns its path. "
          "report=backtest (momentum tearsheet: lookback_days, top_n, "
          "rebalance, fees) | factor (signal_name or expression, q, "
          "horizon) | single_name (symbol) | portfolio (weights "
          "'TICK:w,...', bench_weights, risk_json, brinson_json). "
          "offline inlines plotly.js; png_dir also exports PNGs; theme "
          "quantflow-dark|quantflow-light; intro = lead-in text.")
def render_report(req: RenderReportRequest, ctx: OpContext) -> str:
    """Build an interactive HTML research report (plotly) from engine
    outputs and return its path.

    report='backtest': momentum strategy tearsheet — equity curve with
    drawdown panel + benchmark overlay, metrics table (lookback_days,
    top_n, rebalance ME|W, fees).
    report='factor': single-factor tearsheet — quantile basket growth,
    IC series + rolling mean, IC decay by horizon, coverage at rebalance
    (signal_name builtin or DSL expression, q bins, horizon days).
    report='single_name': equity note for one ticker (symbol) — price
    with moving averages/Bollinger/volume/RSI plus the return
    distribution, from the local store.
    report='portfolio': portfolio review from weights
    ('AAPL:0.5,MSFT:0.5') — holdings donut, sector allocation vs
    bench_weights (sectors from the universe), plus risk and attribution
    panels when risk_json (portfolio_risk_decomposition output) and
    brinson_json (brinson_attribution output) are passed.
    offline=True inlines plotly.js so the file renders without internet.
    png_dir: when given, every figure is also exported to PNG there so the
    same exhibits can feed print (report-forge) reports.
    theme: 'quantflow-dark' | 'quantflow-light' restyles the figures in the
    QuantFlow identity so engine charts match flagship reports; default
    keeps the legacy tearsheet theme.
    intro: optional narrative lead-in under the report header."""
    from ..viz import build_report

    report, start, offline = req.report, req.start, req.offline
    png_dir, theme, intro = req.png_dir, req.theme, req.intro
    cfg = ctx.cfg
    try:
        if report == "backtest":
            out = build_report("backtest", lookback_days=req.lookback_days,
                               top_n=req.top_n, rebalance=req.rebalance,
                               fees=req.fees, start=start, offline=offline,
                               png_dir=png_dir, theme=theme,
                               intro=intro or None, cfg=cfg)
        elif report == "factor":
            out = build_report("factor", signal_name=req.signal_name,
                               expression=req.expression, q=req.q,
                               horizon=max(1, min(int(req.horizon), 252)),
                               rebalance=req.rebalance, start=start,
                               sector_neutralize=False, offline=offline,
                               png_dir=png_dir, theme=theme,
                               intro=intro or None, cfg=cfg)
        elif report == "single_name":
            if not req.symbol.strip():
                raise fail(ErrorKind.INVALID_PARAM,
                           "single_name report needs symbol='TICKER'.")
            out = build_report("single_name", symbol=req.symbol.strip(),
                               start=start, offline=offline,
                               png_dir=png_dir, theme=theme,
                               intro=intro or None, cfg=cfg)
        elif report == "portfolio":
            w = parse_weights_arg(req.weights)
            if not w:
                raise fail(ErrorKind.INVALID_PARAM,
                           "portfolio report needs weights='TICKER:w,...'.")
            kwargs: dict = {"weights": w}
            if req.bench_weights.strip():
                kwargs["bench_weights"] = parse_weights_arg(req.bench_weights)
            from ..factor_lab import universe_sectors
            sector_of = universe_sectors(cfg)
            if sector_of is not None:
                kwargs["sector_of"] = sector_of.to_dict()
            if req.risk_json.strip():
                kwargs["risk"] = json.loads(req.risk_json)
            if req.brinson_json.strip():
                raw = json.loads(req.brinson_json)
                kwargs["brinson"] = raw
            out = build_report("portfolio", offline=offline,
                               png_dir=png_dir, theme=theme,
                               intro=intro or None, cfg=cfg, **kwargs)
        else:
            raise fail(ErrorKind.INVALID_PARAM,
                       "report must be 'backtest', 'factor', "
                       "'single_name' or 'portfolio'.")
        return json.dumps(out, default=str, indent=2)
    except OpError:
        raise
    except Exception as e:
        raise fail(ErrorKind.INTERNAL, f"render_report failed: {e}") from None
