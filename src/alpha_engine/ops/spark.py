"""spark-mcp §15.2 provider contract: thin ops over
``alpha_engine.spark_bridge``. spark-mcp sends a validated spec dict as
kwargs and parses the returned JSON verbatim. Contract violations raise
``ValueError`` (surfaced to the caller as a tool error) -- the contract;
the typed kind (contract_violation / pit_uncovered) rides alongside."""
from __future__ import annotations

import json

from ..core.ontology import (CausalTestRequest, ErrorKind,
                             RiskDecomposeRequest, RunBacktestRequest,
                             SparkBacktest, SparkCausal, SparkRisk,
                             contract_error)
from ..core.registry import OpContext, op

SPARK = {"spark"}


def _contract(fn, **kw) -> str:
    try:
        out = fn(**kw)
    except ValueError as e:
        msg = str(e)
        kind = (ErrorKind.PIT_UNCOVERED if "PIT unavailable" in msg
                else ErrorKind.CONTRACT_VIOLATION)
        raise contract_error(msg, kind=kind) from None
    return json.dumps(out, default=str, indent=2)


@op("run_backtest", request=RunBacktestRequest, response=SparkBacktest,
    cost="heavy", profiles=SPARK,
    example={"hypothesis_id": "h1", "signal_ref": "mom",
             "params": {"type": "momentum", "lookback": 20, "holding": 1},
             "universe_pit": "AAPL,MSFT,XOM,JPM,JNJ",
             "dates": {"is_start": "2018-01-02", "is_end": "2020-12-31",
                       "oos_start": "2021-01-04", "oos_end": "2022-12-30"},
             "costs": {"bps": 5, "slippage": 0, "borrow": 0},
             "splits": {"purge": 5, "embargo": 5}})
def run_backtest(req: RunBacktestRequest, ctx: OpContext) -> str:
    """Cross-sectional signal backtest on real store returns (spark-mcp
    §15.2). params: {"type": momentum|reversal, "lookback": int days (20),
    "holding": int forward days (1), "turnover": float cost scaler (1.0)}.
    universe_pit: "SYM1,SYM2[,…]@YYYY-MM-DD" (@date optional). dates:
    {is_start, is_end, oos_start, oos_end}. costs: {bps, slippage, borrow}
    (daily drag = sum/1e4 * turnover). splits: {purge, embargo} — the first
    `purge` trading days after is_start and the last `embargo` before
    oos_end are excluded from evaluation. Returns JSON with sr, T, skew,
    kurt (Pearson kurtosis), gross_sr, cost_drag, ic_mean, ic_series_uri,
    symbols, oos_sr, oos_T, simulated=false, provider="alpha_engine",
    plus universe stamps beside universe_as_of: universe_basis,
    universe_validation, pit_coverage, member_counts (full roster size
    on the validated date), n_requested, n_validated (distinct-name
    counts), universe_excluded, universe_as_of_outside_window and the
    censored-tail disclosure (pit_tail_provisional,
    pit_observed_end, pit_extended_to). When @date is present the bridge
    validates every ticker against PIT membership on that single date
    (strict): a non-member or an uncovered date raises ValueError and
    returns no numbers; the caller list is never silently shrunk.
    Without @date the basis is caller-list-unvalidated with null
    validation counts. Single-date validation does not make the run
    time-varying survivorship-free. Raises ValueError on unknown type,
    <3 resolvable symbols or <10 usable trading days."""
    from .. import spark_bridge

    return _contract(
        spark_bridge.run_backtest,
        hypothesis_id=req.hypothesis_id, signal_ref=req.signal_ref,
        params=req.params, universe_pit=req.universe_pit, dates=req.dates,
        costs=req.costs, splits=req.splits, seed=req.seed, cfg=ctx.cfg)


@op("causal_test", request=CausalTestRequest, response=SparkCausal,
    cost="heavy", profiles=SPARK,
    example={"episode_id": "e1", "targets": ["AAPL", "MSFT", "XOM"]})
def causal_test(req: CausalTestRequest, ctx: OpContext) -> str:
    """Pairwise Granger-causality F-tests on real daily returns (spark-mcp
    §15.2): every ordered pair A->B over `targets`, B_t ~ const + lags(B) +
    lags(A) + lags(conditioning) vs. without the A lags, lag set
    max(1, min_lag)..max_lag, ~3y trailing window. method "pcmci-*" is
    refused (not supported here). Returns JSON with p_values ("A->B" -> p),
    window, simulated=false, provider="alpha_engine",
    universe_basis="caller-list-unvalidated" (targets are caller-supplied,
    never PIT-validated). Raises ValueError on pcmci methods or
    <2 resolvable targets."""
    from .. import spark_bridge

    return _contract(
        spark_bridge.causal_test,
        episode_id=req.episode_id, targets=req.targets,
        conditioning=req.conditioning, method=req.method, lags=req.lags,
        cfg=ctx.cfg)


@op("risk_decompose", request=RiskDecomposeRequest, response=SparkRisk,
    cost="heavy", profiles=SPARK,
    example={"holdings_uri": '{"AAPL": 0.4, "MSFT": 0.3, "XOM": 0.3}'})
def risk_decompose(req: RiskDecomposeRequest, ctx: OpContext) -> str:
    """Factor-exposure decomposition of a book (spark-mcp §15.2). Exactly
    one of book_id/holdings_uri/returns_uri is non-null (more than one
    raises ValueError); book_id is refused (no book registry). holdings_uri/returns_uri accept an inline
    JSON object string ('{"AAPL": 0.4, "MSFT": 0.3}') or the comma spec
    ("AAPL:0.4,MSFT:0.3"); returns_uri values are read as return
    contributions and handled like weights. factor_model is '+'-joined
    tokens resolved against the daily factor store (aliases
    ff3/ff5/carhart/momentum/mom; e.g. "ff5+momentum"). Book returns are
    regressed on the factor returns over the trailing ~3y. Returns JSON
    with exposures (per-factor betas), specific_risk (annualized residual
    std), window, simulated=false, provider="alpha_engine",
    universe_basis="caller-list-unvalidated" (book is caller-supplied,
    never PIT-validated)."""
    from .. import spark_bridge

    return _contract(
        spark_bridge.risk_decompose,
        book_id=req.book_id, holdings_uri=req.holdings_uri,
        returns_uri=req.returns_uri, factor_model=req.factor_model,
        cfg=ctx.cfg)
