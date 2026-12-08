"""Research ops: momentum backtest, single-factor analysis, parameter
sweep, walk-forward ML scores."""
from __future__ import annotations

import json

import pandas as pd

from ..core.ontology import (BacktestResult, ErrorKind, FactorAnalysis,
                             MlScores, MlSignalScoresRequest, OpError,
                             ParamSweep, RunFactorAnalysisRequest,
                             RunMomentumBacktestRequest, RunParamSweepRequest,
                             fail, pit_error)
from ..core.registry import OpContext, op
from ._common import (pit_price_window, require_universe, snapshot_stamps,
                      split_top_level, truncation_warning, validate_basis,
                      validate_rebalance)
from ._common import today as _today


@op("run_momentum_backtest", request=RunMomentumBacktestRequest,
    response=BacktestResult, cost="heavy", pit="required",
    aliases=("momentum",),
    example={"lookback_days": 126, "top_n": 20, "start": "2015-01-01",
             "universe_basis": "snapshot"},
    brief="Cross-sectional momentum backtest: each rebalance (ME|W) buy the "
          "top_n names by trailing lookback_days return, equal weight, "
          "drift between rebalances, fees on traded notional. Returns "
          "metrics + equity head/tail. PIT by default (membership per "
          "rebalance; window clipped to coverage, stamped "
          "pit_window_start_clipped_to); uncovered PIT returns a JSON "
          "error, never snapshot numbers. universe_basis=snapshot is "
          "stamped survivorship-biased.")
def run_momentum_backtest(req: RunMomentumBacktestRequest,
                          ctx: OpContext) -> str:
    """Run a cross-sectional momentum backtest over all local tickers:
    every rebalance period (ME=monthly, W=weekly) buy the `top_n` tickers
    with the best trailing `lookback_days` return, equal weight.
    Returns performance metrics and the trailing equity curve.

    Semantics: equal weight at each rebalance, positions drift until the
    next one, `fees` charged on traded notional at the rebalance; metrics
    over the full requested window.

    PIT by default (`universe_basis="pit"`): membership is resolved
    inside the engine per rebalance date from the intervals table
    (alpha_engine is the source of truth); without `start` the window
    begins at the PIT coverage start (stamped
    `pit_window_start_clipped_to`); missing/uncovered intervals return a
    JSON error, never snapshot numbers. `"snapshot"` runs on today's
    constituents and is stamped survivorship-biased."""
    from ..backtest.engine import run_cross_sectional_momentum
    from ..catalog import adj_close_matrix

    universe_basis, rebalance = req.universe_basis, req.rebalance
    start, end, fees = req.start, req.end, req.fees
    validate_basis(universe_basis)
    validate_rebalance(rebalance)
    lookback_days = max(5, min(int(req.lookback_days), 756))
    top_n = max(1, min(int(req.top_n), 100))
    cfg = ctx.cfg
    membership = None
    stamps: dict = {}
    if universe_basis == "pit":
        try:
            prices, membership, stamps, start = pit_price_window(
                start, end, cfg, tickers_end=end, check_coverage=True,
                truncate_tail=end is None, rebalance=rebalance)
        except (FileNotFoundError, ValueError) as e:
            raise pit_error(e) from None
        if prices.empty:
            raise fail(ErrorKind.DATA_UNAVAILABLE,
                       "No local price data. Run refresh_data() first.")
    else:
        uni = require_universe(cfg)
        try:
            prices = adj_close_matrix(uni["ticker"].tolist(),
                                      start=start, end=end, cfg=cfg)
        except (FileNotFoundError, ValueError) as e:
            raise fail(ErrorKind.DATA_UNAVAILABLE, str(e)) from None
        if prices.empty:
            raise fail(ErrorKind.DATA_UNAVAILABLE,
                       "No local price data. Run refresh_data() first.")
        try:
            stamps = snapshot_stamps(prices, rebalance=rebalance, cfg=cfg)
        except (FileNotFoundError, ValueError) as e:
            raise pit_error(e) from None
    result = run_cross_sectional_momentum(
        prices, lookback_days=lookback_days, top_n=top_n,
        rebalance=rebalance, fees=fees, start=start, end=end,
        membership=membership)
    metrics = result["metrics"]
    equity = result["equity"]
    tail = equity.tail(20).round(2)
    tail.index = [str(d.date()) for d in tail.index]
    head = equity.head(5).round(2)
    head.index = [str(d.date()) for d in head.index]
    out = {
        "metrics": metrics,
        "equity_head": head.to_dict(),
        "equity_tail": tail.to_dict(),
        **stamps,
    }
    return json.dumps(out, default=str, indent=2)


@op("run_factor_analysis", request=RunFactorAnalysisRequest,
    response=FactorAnalysis, cost="heavy", pit="required",
    aliases=("factor",),
    example={"signal_name": "mom_126d", "universe_basis": "snapshot"},
    brief="Single-factor evaluation: `expression` (factor DSL, e.g. "
          "'CLOSE / @mavg(CLOSE, 1y) - 1'; CLOSE/OPEN/HIGH/LOW/VOLUME) or "
          "builtin `signal_name` (mom_21d/63d/126d/252d, vol_63d, rsi_14). "
          "Returns IC stats, per-quantile metrics, long-short performance. "
          "PIT-masked by default (window clipped to coverage, stamped); "
          "missing intervals return a JSON error. sector_neutralize "
          "demeans within snapshot sectors (excluded count stamped).")
def run_factor_analysis(req: RunFactorAnalysisRequest, ctx: OpContext) -> str:
    """Full single-factor evaluation over the local S&P500 store.

    Provide either an `expression` (custom-factor DSL, e.g.
    'CLOSE / @mavg(CLOSE, 1y) - 1'; inputs CLOSE/OPEN/HIGH/LOW/VOLUME
    panels are loaded automatically) or `signal_name` among:
    mom_21d/mom_63d/mom_126d/mom_252d/vol_63d/rsi_14.
    Returns IC stats, per-quantile metrics and long-short performance.

    PIT by default: `load_price_panels` masks every panel per date to
    intervals membership; the window starts at the PIT coverage start
    when the store predates it (stamped `pit_window_start_clipped_to`);
    missing intervals return a JSON error, never snapshot numbers.
    `"snapshot"` is stamped as such. sector_neutralize demeans within
    snapshot sectors; names without a sector are excluded (count stamped
    as `sector_excluded_no_sector`)."""
    from ..factor_lab import builtin_signal, run_analysis, signal_fields
    from ._common import pit_factor_panels

    expression, signal_name = req.expression, req.signal_name
    universe_basis, rebalance = req.universe_basis, req.rebalance
    sector_neutralize, q = req.sector_neutralize, req.q
    validate_basis(universe_basis)
    if not (expression or "").strip() and not (signal_name or "").strip():
        # nothing to evaluate: answer before loading any panel
        raise fail(ErrorKind.INVALID_PARAM, builtin_signal("", "", {})[1])
    fields = signal_fields(expression, signal_name)
    try:
        fp = pit_factor_panels(ctx.cfg, universe_basis, fields,
                               rebalance=rebalance, clip_to_coverage=True)
        if fp is None:
            raise fail(ErrorKind.DATA_UNAVAILABLE,
                       "Local store unavailable. Run refresh_data() first.")
        sig, err = builtin_signal(expression, signal_name, fp.panels)
        if sig is None:
            raise fail(ErrorKind.INVALID_PARAM,
                       err or "could not resolve signal")
        # builtins derive from the (already masked) CLOSE panel,
        # expressions may recombine panels: re-apply the mask explicitly
        sig = fp.mask_signal(sig)
        no_sector: list[str] = []
        if sector_neutralize:
            if fp.sector_of is None:
                raise fail(ErrorKind.DATA_UNAVAILABLE,
                           "Universe sectors unavailable; cannot neutralize.")
            from ..factor_lab import sector_neutralize as _neutralize
            sig, no_sector = _neutralize(sig, fp.sector_of)
        out = run_analysis(sig, fp.prices, q=q,
                           horizons=[int(req.horizon_days)],
                           rebalance=rebalance)
        out.update(fp.stamps(sector_excluded=(len(no_sector)
                                              if sector_neutralize else None)))
        return json.dumps(out, default=str, indent=2)
    except OpError:
        raise
    except (FileNotFoundError, ValueError) as e:
        if universe_basis == "pit" and ("PIT" in str(e)
                                        or "intervals" in str(e)):
            raise pit_error(e) from None
        raise fail(ErrorKind.INTERNAL,
                   f"factor analysis failed: {e}") from None
    except Exception as e:
        raise fail(ErrorKind.INTERNAL,
                   f"factor analysis failed: {e}") from None


@op("run_param_sweep", request=RunParamSweepRequest, response=ParamSweep,
    cost="heavy", pit="required", aliases=("sweep",),
    example={"lookbacks": "63,126", "top_ns": "10,20",
             "universe_basis": "snapshot", "start": "2015-01-01"},
    brief="Grid-sweep momentum (lookback x top_n) with the numba kernel "
          "(CPU; use_gpu for float32 CUDA screening). Same strategy as "
          "run_momentum_backtest; returns cagr/vol/sharpe/max_drawdown per "
          "combo sorted by Sharpe. PIT by default (member AND priced mask, "
          "window clipped to coverage, stamped); uncovered PIT returns a "
          "JSON error.")
def run_param_sweep(req: RunParamSweepRequest, ctx: OpContext) -> str:
    """Grid-sweep cross-sectional momentum parameters (compiled numba
    kernel, CPU by default; `use_gpu=true` opts into the float32
    screening-grade CUDA path when a device is present). Same strategy as
    run_momentum_backtest (monthly equal-weight top-N, drift between
    rebalances, `fees` on traded notional, metrics over the full window).
    Returns cagr/vol/sharpe/max_drawdown per (lookback, top_n), sorted by
    Sharpe. `start` (YYYY-MM-DD) limits the history.

    PIT by default: columns are the ever-member union and the kernel
    ranks only where member AND price-present (validity mask), so
    masked names never become 0-momentum ghosts. Without `start` the
    window begins at the PIT coverage start (stamped
    `pit_window_start_clipped_to`). Missing/uncovered intervals return a
    JSON error. `"snapshot"` is stamped as such."""
    from ..backtest.kernels import run_sweep
    from ..catalog import adj_close_matrix

    universe_basis, start, fees = req.universe_basis, req.start, req.fees
    validate_basis(universe_basis)
    lb = [int(x) for x in req.lookbacks.split(",") if x.strip()]
    kn = [int(x) for x in req.top_ns.split(",") if x.strip()]
    lb = [x for x in lb if 5 <= x <= 756][:20]
    kn = sorted({min(max(x, 1), 200) for x in kn})[:20]
    if not lb or not kn:
        raise fail(ErrorKind.INVALID_PARAM, "Provide valid lookbacks/top_ns.")
    cfg = ctx.cfg

    def _prep(p):
        return p.dropna(axis=1, how="all").ffill()

    membership = None
    if universe_basis == "pit":
        try:
            prices, membership, stamps, start = pit_price_window(
                start, None, cfg, truncate_tail=True, rebalance="ME",
                warn_on_truncate=False, require_members=False,
                prepare=_prep, extra_stamps={"tradability_mask": True})
        except (FileNotFoundError, ValueError) as e:
            raise pit_error(e) from None
        if prices.empty:
            raise fail(ErrorKind.DATA_UNAVAILABLE, "No local price data.")
    else:
        uni = require_universe(cfg)
        try:
            prices = adj_close_matrix(uni["ticker"].tolist(), start=start,
                                      cfg=cfg)
        except (FileNotFoundError, ValueError) as e:
            raise fail(ErrorKind.DATA_UNAVAILABLE, str(e)) from None
        if prices.empty:
            raise fail(ErrorKind.DATA_UNAVAILABLE, "No local price data.")
        prices = _prep(prices)
        try:
            stamps = snapshot_stamps(prices, rebalance="ME", cfg=cfg)
            stamps["tradability_mask"] = True
        except (FileNotFoundError, ValueError) as e:
            raise pit_error(e) from None
    try:
        out = run_sweep(prices, lookbacks=lb, topns=kn, use_gpu=req.use_gpu,
                        membership=membership, fees=float(fees))
    except ValueError as e:
        raise fail(ErrorKind.INVALID_PARAM, f"sweep failed: {e}") from None
    table = out["results"].sort_values("sharpe", ascending=False).round(4)
    return json.dumps({
        "device": out["device"],
        "n_combos": int(len(table)),
        "fees": float(fees),
        "results": table.reset_index().to_dict(orient="records"),
        **stamps,
    }, default=str, indent=2)


@op("ml_signal_scores", request=MlSignalScoresRequest, response=MlScores,
    cost="heavy", pit="required",
    example={"features": "mom_63d,vol_63d", "model": "ridge"},
    brief="Walk-forward ML composite of builtin signals / DSL expressions "
          "(commas inside DSL calls do not split). ridge|ols|rf fit only on "
          "data before each rebalance (no look-ahead) to predict forward "
          "`horizon`-day returns. Returns coefficients, latest top/bottom "
          "scores, coverage, PIT stamps.")
def ml_signal_scores(req: MlSignalScoresRequest, ctx: OpContext) -> str:
    """Walk-forward ML composite signal over the local S&P500 store.

    features: comma-separated built-in signals (mom_21d/mom_63d/mom_126d/
    mom_252d/vol_63d/vol_126d/rsi_14/reversal_5d) or DSL expressions such
    as 'CLOSE / @mavg(CLOSE, 1y) - 1' (commas inside a DSL call's
    parentheses do not split features). A model (ridge|ols|rf) is fit only
    on data strictly before each rebalance date to predict forward
    `horizon`-day returns (point-in-time, no look-ahead). Returns fitted
    coefficients, the latest score cross-section (top/bottom names) and
    coverage."""
    from ..factor_lab import builtin_signal
    from ..factors.ml import walk_forward_scores
    from ..perf import performance_settings
    from ._common import pit_factor_panels

    model, rebalance = req.model, req.rebalance
    names = split_top_level(req.features)[:8]
    if not names:
        raise fail(ErrorKind.INVALID_PARAM, "Provide at least one feature.")
    if model not in ("ridge", "ols", "rf"):
        raise fail(ErrorKind.INVALID_PARAM, "model must be ridge | ols | rf.")
    validate_rebalance(rebalance)
    horizon = max(1, min(int(req.horizon), 126))
    min_train_dates = max(252, min(int(req.min_train_dates), 1512))
    try:
        # the default window ends at the snapshot's data end (AsOf), never
        # at the wall clock (F18)
        today = _today(ctx)
        start = (today - pd.Timedelta(days=int(min_train_dates * 2.0))
                 ).strftime("%Y-%m-%d")
        from ..factor_lab import BUILTIN_SIGNALS, signal_fields
        need: set[str] = set()
        for nm in names:
            need.update(signal_fields("", nm) if nm.strip().lower()
                        in BUILTIN_SIGNALS else signal_fields(nm, ""))
        fp = pit_factor_panels(ctx.cfg, "pit", sorted(need), start=start,
                               rebalance=rebalance)
        if fp is None:
            raise fail(ErrorKind.DATA_UNAVAILABLE,
                       "Local store unavailable. Run refresh_data() first.")
        feats = {}
        for nm in names:
            sig, err = builtin_signal("", nm, fp.panels)
            if sig is None:
                sig, err = builtin_signal(nm, "", fp.panels)
            if sig is None:
                raise fail(ErrorKind.INVALID_PARAM,
                           f"feature '{nm}' unresolved: {err}")
            feats[nm.upper()] = sig
        res = walk_forward_scores(feats, fp.prices, horizon=horizon,
                                  model=model, min_train_dates=min_train_dates,
                                  train_step=None, rebalance=rebalance,
                                  refit_every=max(1, int(req.refit_every)),
                                  n_jobs=performance_settings(
                                      ctx.cfg)["threads"])
        scores = res["scores"].dropna(how="all")
        if scores.empty:
            raise fail(ErrorKind.INSUFFICIENT_HISTORY,
                       "No scored rebalance dates produced; the local "
                       "history is shorter than min_train_dates.")
        last_d = scores.index.max()
        last = scores.loc[last_d].dropna().sort_values(ascending=False)
        k = max(1, min(int(req.top_k), 100))
        coef = res["coef"].tail(5).round(5)
        # Provenance: panels are PIT-masked (pit_factor_panels).
        _stamps = fp.membership_stamps()
        return json.dumps({
            **_stamps,
            "model": model,
            "horizon_days": horizon,
            "refit_every": max(1, int(req.refit_every)),
            "features": list(feats),
            "n_scored_dates": int(len(scores)),
            "latest_date": str(last_d.date()),
            "names_scored_latest": int(len(last)),
            "top": {t: round(float(v), 5) for t, v in last.head(k).items()},
            "bottom": {t: round(float(v), 5)
                       for t, v in last.tail(k).sort_values().items()},
            "recent_coef": coef.reset_index().to_dict(orient="records"),
        }, default=str, indent=2)
    except OpError:
        raise
    except Exception as e:
        raise fail(ErrorKind.INTERNAL,
                   f"ml signal scoring failed: {e}") from None
