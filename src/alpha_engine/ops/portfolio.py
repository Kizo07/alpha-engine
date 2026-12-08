"""Portfolio ops: optimizers, factor attribution, factor risk model,
Brinson attribution."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ..core.ontology import (AttributePortfolioRequest, Brinson,
                             BrinsonAttributionRequest, ErrorKind,
                             FactorAttribution, OpError, Optimization,
                             OptimizePortfolioRequest,
                             PortfolioRiskDecompositionRequest,
                             RiskDecomposition, fail)
from ..core.registry import OpContext, op
from ._common import (attribution_inputs, parse_symbol_weights,
                      require_universe, today)


@op("optimize_portfolio", request=OptimizePortfolioRequest,
    response=Optimization, cost="heavy",
    example={"symbols": "AAPL,MSFT,XOM,JPM", "method": "min_volatility",
             "max_weight": 0.4},
    brief="Optimize weights over comma-separated symbols: max_sharpe | "
          "min_volatility | max_return | hrp | black_litterman (equal-cap "
          "prior, historical-mean views). max_weight caps single names. "
          "Caller list is never PIT-validated "
          "(universe_basis=caller-list-unvalidated).")
def optimize_portfolio(req: OptimizePortfolioRequest, ctx: OpContext) -> str:
    """Optimize a portfolio over the given comma-separated symbols
    (mean-variance and Black-Litterman on cvxpy, HRP via skfolio).
    method: max_sharpe | min_volatility | max_return | hrp |
    black_litterman (uses equal-cap prior; views default to historical means).
    max_weight caps single-name exposure (e.g. 0.2). The symbol list is
    caller-supplied and never PIT-validated; the result is stamped
    `universe_basis="caller-list-unvalidated"`."""
    from ..catalog import adj_close_matrix

    method, max_weight = req.method, req.max_weight
    ticks = [s.strip().upper() for s in req.symbols.split(",") if s.strip()]
    if not ticks:
        raise fail(ErrorKind.INVALID_PARAM, "Provide at least one symbol.")
    if method not in ("max_sharpe", "min_volatility", "max_return", "hrp",
                      "black_litterman"):
        raise fail(ErrorKind.INVALID_PARAM,
                   f"Unknown method '{method}'. Use max_sharpe | "
                   "min_volatility | max_return | hrp | black_litterman.")
    if max_weight is not None and not (0.0 < float(max_weight) <= 1.0):
        raise fail(ErrorKind.INVALID_PARAM, "max_weight must be in (0, 1].")
    from ..optimize import optimize_equal_weight, optimize_hrp, optimize_mvo
    try:
        prices = adj_close_matrix(ticks, cfg=ctx.cfg)
        if prices.empty:
            raise fail(ErrorKind.NOT_FOUND, "No local data for these symbols.")
        if method == "hrp":
            res = optimize_hrp(prices)
        elif method == "black_litterman":
            from ..optimize import optimize_black_litterman
            rets = prices.pct_change().dropna(how="all")
            mu_ann = (rets.mean() * 252)
            views = {t: round(float(mu_ann.get(t, 0.0)), 4) for t in ticks}
            res = optimize_black_litterman(prices, views=views,
                                           max_weight=max_weight)
        else:
            res = optimize_mvo(
                prices, objective=method,
                max_weight=float(max_weight) if max_weight else None)
        bench = optimize_equal_weight(prices)
        res["equal_weight_benchmark"] = bench["metrics"]
        res["universe_basis"] = "caller-list-unvalidated"
        return json.dumps(res, default=str, indent=2)
    except OpError:
        raise
    except Exception as e:
        raise fail(ErrorKind.INTERNAL,
                   f"optimize_portfolio failed: {e}") from None


@op("attribute_portfolio", request=AttributePortfolioRequest,
    response=FactorAttribution, cost="heavy",
    example={"symbols_weights": "AAPL:0.25,MSFT:0.25,XOM:0.2,JPM:0.3"},
    brief="Factor attribution of fixed weights ('AAPL:0.25,MSFT:0.75', "
          "renormalized) on marts.factors_daily factor_ids: betas, t-stats, "
          "annualized contributions, R^2. Caller weights are never "
          "PIT-validated (universe_basis=caller-list-unvalidated).")
def attribute_portfolio(req: AttributePortfolioRequest,
                        ctx: OpContext) -> str:
    """Factor-attribution of a fixed-weight portfolio.

    symbols_weights: 'AAPL:0.25,MSFT:0.25,XOM:0.2,JPM:0.3' (renormalized).
    factors: comma-separated factor_ids from marts.factors_daily. Returns
    betas/t-stats/annualized contributions plus R^2. The weights are
    caller-supplied and never PIT-validated; the result is stamped
    `universe_basis="caller-list-unvalidated"`."""
    from ..attribution import factor_attribution as _fa

    spec = parse_symbol_weights(req.symbols_weights)
    total_w = sum(w for _, w in spec) or 1.0
    ticks = [t for t, _ in spec]
    w = {t: wt / total_w for t, wt in spec}
    fids = [f.strip().lower() for f in req.factors.split(",")
            if f.strip()][:12]
    got = attribution_inputs(w, fids, tickers=ticks, cfg=ctx.cfg)
    if got == "prices":
        raise fail(ErrorKind.NOT_FOUND,
                   "No local price data for these symbols.")
    if got == "factors":
        raise fail(ErrorKind.DATA_UNAVAILABLE,
                   "No factor data (marts not built). "
                   "Run `factors refresh` + `build`.")
    port_ret, wide = got
    try:
        out = _fa(port_ret, wide)
    except ValueError as e:
        raise fail(ErrorKind.INSUFFICIENT_HISTORY,
                   f"attribution failed: {e}") from None
    return json.dumps({"portfolio": w,
                       "universe_basis": "caller-list-unvalidated",
                       **out}, default=str, indent=2)


@op("portfolio_risk_decomposition",
    request=PortfolioRiskDecompositionRequest, response=RiskDecomposition,
    cost="heavy", pit="required",
    example={"symbols_weights": "AAPL:0.25,MSFT:0.25,XOM:0.2,JPM:0.3"},
    brief="Cross-sectional factor risk model for fixed weights "
          "('AAPL:0.25,...', renormalized): style (momentum/volatility/size) "
          "+ sector regressions, ewma|sample factor covariance (optional "
          "Newey-West), idiosyncratic vols. Returns total/common/specific "
          "vol, exposures, factor vols, PIT stamps.")
def portfolio_risk_decomposition(req: PortfolioRiskDecompositionRequest,
                                 ctx: OpContext) -> str:
    """Decompose a fixed-weight portfolio's risk with the linear factor
    risk model: per-date cross-sectional regressions of returns on style
    exposures (momentum/volatility/size) plus sector dummies, then an
    annualized factor covariance (ewma|sample, optional Newey-West) and
    idiosyncratic vols. symbols_weights:
    'AAPL:0.25,MSFT:0.25,XOM:0.2,JPM:0.3' (renormalized). Returns
    total/common/specific vol, portfolio factor exposures, factor vols."""
    from ..factor_lab import load_price_panels
    from ..risk_model import (estimate_factor_returns, factor_covariance,
                              portfolio_risk, specific_risk)

    cov_method = req.cov_method
    spec = parse_symbol_weights(req.symbols_weights)
    if not spec:
        raise fail(ErrorKind.INVALID_PARAM, "Provide at least one symbol.")
    total_w = sum(w for _, w in spec) or 1.0
    w = {t: wt / total_w for t, wt in spec}
    if cov_method not in ("ewma", "sample"):
        raise fail(ErrorKind.INVALID_PARAM,
                   "cov_method must be 'ewma' or 'sample'.")
    lookback_days = max(252, min(int(req.lookback_days), 2520))
    try:
        # the window ends at the snapshot's data end (AsOf), never at the
        # wall clock (F18)
        start = (today(ctx) -
                 pd.Timedelta(days=int(lookback_days * 1.6))).strftime(
            "%Y-%m-%d")
        panels, prices, sector_of = load_price_panels(
            cfg=ctx.cfg, start=start, fields=("CLOSE", "VOLUME"))
        if panels is None:
            raise fail(ErrorKind.DATA_UNAVAILABLE,
                       "Local store unavailable. Run refresh_data() first.")
        prices = prices.tail(lookback_days + 260)
        rets = prices.pct_change()
        mom_lb = min(126, lookback_days // 2)
        exposures = {
            "momentum": prices / prices.shift(mom_lb) - 1.0,
            "volatility": rets.rolling(63).std() * np.sqrt(252.0),
            "size": np.log(panels["CLOSE"].reindex_like(prices) *
                           panels["VOLUME"].reindex_like(prices)),
        }
        exposures = {k: v.replace([np.inf, -np.inf], np.nan)
                     for k, v in exposures.items()}
        rm = estimate_factor_returns(rets, exposures, sector_of=sector_of)
        fr = rm["factor_returns"]
        if len(fr) < 60:
            raise fail(ErrorKind.INSUFFICIENT_HISTORY,
                       f"Not enough fitted cross-sections ({len(fr)}); "
                       "increase lookback_days or refresh data.")
        fcov = factor_covariance(fr, method=cov_method,
                                 halflife=max(10, int(req.halflife)),
                                 newey_west_lags=req.newey_west_lags)
        svol = specific_risk(rm["residuals"])
        # names without enough residual history get NaN vol; their weight is
        # zero anyway, so 0-fill keeps 0*NaN out of the variance sum
        svol = svol.fillna(0.0)
        expo_row = pd.DataFrame(
            {k.upper(): v.iloc[-1] for k, v in exposures.items()})
        dec = portfolio_risk(pd.Series(w, dtype=float), expo_row, fcov, svol)
        out = {
            **dec,
            "weights": w,
            "n_factor_dates": int(len(fr)),
            "mean_cross_sectional_r2_60d": float(rm["r2"].tail(60).mean()),
            "factor_vols_annualized": {c: float(np.sqrt(fcov.loc[c, c]))
                                       for c in fcov.columns},
        }
        # Provenance: panels are PIT-masked by load_price_panels default.
        from ..universe import membership_panel, membership_stamps
        _mask = membership_panel(prices.index,
                                 columns=list(prices.columns), cfg=ctx.cfg)
        out.update(membership_stamps(_mask, prices, cfg=ctx.cfg,
                                     universe_basis="sp500-pit"))
        return json.dumps(out, default=str, indent=2)
    except OpError:
        raise
    except Exception as e:
        raise fail(ErrorKind.INTERNAL,
                   f"risk decomposition failed: {e}") from None


def _parse_brinson_rows(spec: str) -> dict:
    rows: dict = {}
    for chunk in spec.split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        segs = [s.strip() for s in chunk.split(",")]
        head = segs[0].split(":")
        if len(head) == 3:
            d, tick, wt = pd.Timestamp(head[0]), head[1], float(head[2])
            row = {tick.strip().upper(): wt}
        elif len(head) == 2:
            raise ValueError(
                f"row '{chunk}' needs a DATE:TICKER:weight prefix "
                "(each row must be dated).")
        else:
            raise ValueError(f"bad row segment: '{chunk}'")
        for ent in segs[1:]:
            if ":" not in ent:
                raise ValueError(f"bad entry '{ent}' (want TICKER:weight)")
            t, wt = ent.rsplit(":", 1)
            row[t.strip().upper()] = float(wt)
        rows[d] = row
    return rows


@op("brinson_attribution", request=BrinsonAttributionRequest,
    response=Brinson, cost="heavy",
    example={"portfolio_rows": "2024-01-31:AAPL:0.3,MSFT:0.7;"
                               "2024-06-28:AAPL:0.6,XOM:0.4"},
    brief="Brinson-Fachler attribution over >= 2 dated rows "
          "'YYYY-MM-DD:TICK:w,TICK:w;...'. Empty benchmark_rows = snapshot "
          "equal weight (survivorship_biased=true), else caller-supplied. "
          "Per-period allocation/selection/interaction + cumulative "
          "active.")
def brinson_attribution(req: BrinsonAttributionRequest,
                        ctx: OpContext) -> str:
    """Multi-period Brinson-Fachler attribution vs a benchmark.

    Rows are semicolon-separated dated rebalances, each
    'YYYY-MM-DD:TICKER:w,TICKER:w' e.g.
    '2025-01-31:AAPL:0.3,MSFT:0.7;2025-06-30:AAPL:0.6,XOM:0.4'.
    benchmark_rows uses the same format; when empty an equal-weight S&P500
    benchmark is used (names with local prices on each rebalance date).
    Returns per-period allocation/selection/interaction, active totals and
    cumulative active return. Basis disclosure: the default benchmark is
    the current snapshot equal-weighted over priced names
    (`benchmark_basis="snapshot-equal-weight"`,
    `survivorship_biased=true`) and is survivorship-biased on historical
    rebalances; a caller-supplied benchmark is stamped
    `benchmark_basis="caller-supplied"`. The portfolio side is always
    caller-supplied (`portfolio_basis="caller-supplied"`)."""
    from ..attribution import brinson_attribution as _ba
    from ..catalog import adj_close_matrix
    from ..factor_lab import universe_sectors

    benchmark_rows = req.benchmark_rows
    try:
        prow = _parse_brinson_rows(req.portfolio_rows)
    except ValueError as e:
        raise fail(ErrorKind.INVALID_PARAM, str(e)) from None
    if len(prow) < 2:
        raise fail(ErrorKind.INVALID_PARAM,
                   "Need at least two dated rebalance rows.")
    uni = require_universe(ctx.cfg)
    sector_of = universe_sectors(ctx.cfg)
    if sector_of is None:
        raise fail(ErrorKind.DATA_UNAVAILABLE,
                   "Universe sectors unavailable; cannot run Brinson.")
    dmin = (min(prow) - pd.Timedelta(days=14)).strftime("%Y-%m-%d")
    dmax = (max(prow) + pd.Timedelta(days=14)).strftime("%Y-%m-%d")
    prices = adj_close_matrix(uni["ticker"].tolist(), start=dmin, end=dmax,
                              cfg=ctx.cfg)
    if prices.empty:
        raise fail(ErrorKind.NOT_FOUND,
                   "No local price data for this date range.")
    try:
        brow = (_parse_brinson_rows(benchmark_rows)
                if benchmark_rows.strip() else None)
    except ValueError as e:
        raise fail(ErrorKind.INVALID_PARAM, str(e)) from None
    if brow is None:
        brow = {}
        for d in prow:
            sub = prices.loc[:d]
            if len(sub) == 0:
                continue
            snap = sub.ffill().iloc[-1].dropna()
            brow[d] = {t: 1.0 / float(len(snap)) for t in snap.index}
    pw = pd.DataFrame({d: pd.Series(r) for d, r in prow.items()}).T.sort_index()
    bw = pd.DataFrame({d: pd.Series(r) for d, r in brow.items()}).T.sort_index()
    try:
        out = _ba(pw, bw, sector_of, prices)
    except ValueError as e:
        raise fail(ErrorKind.INVALID_PARAM,
                   f"brinson attribution failed: {e}") from None
    periods = out["periods"]
    periods.index = [str(pd.Timestamp(d).date()) for d in periods.index]
    cum = out["cumulative"]
    default_bench = not benchmark_rows.strip()
    payload = {
        "benchmark_basis": ("snapshot-equal-weight" if default_bench
                            else "caller-supplied"),
        "portfolio_basis": "caller-supplied",
        "survivorship_biased": bool(default_bench),
        "periods": periods.reset_index().to_dict(orient="records"),
        "cumulative_active": {str(pd.Timestamp(k).date()): float(v)
                              for k, v in cum.items()},
    }
    if default_bench:
        payload["warning"] = (
            "Default benchmark is the current snapshot equal-weighted "
            "over priced names; historical rebalances are "
            "survivorship-biased. Pass benchmark_rows for a PIT "
            "benchmark.")
    return json.dumps(payload, default=str, indent=2)
