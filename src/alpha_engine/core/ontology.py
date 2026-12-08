"""Typed ontology of alpha_engine (v2 P2): entities, provenance stamps,
error kinds and every operation's request / response model.

Pure: pydantic + stdlib only (no I/O, no config, no numpy). The op
registry (``core.registry``) binds these models to op functions; the MCP
tool schemas, the generated CLI and the ``describe`` op are derived from
them.

Wire-compatibility rules (golden parity is the contract):

* Request models mirror today's tool parameters exactly -- names, order,
  types and defaults. Parameters are plain ``str``/``int``/... (never
  ``Literal``), so the generated ``tools/list`` input schemas stay
  byte-identical; allowed values are documented here and validated by the
  op body with its historical error text. ``Field(description=...)``
  feeds the CLI help and ``describe`` only; MCP schemas carry no per-field
  descriptions beyond what the tool docstring provides.
* Response models describe the JSON a successful call returns. They are
  open (``extra="allow"``): they pin the keys agents rely on, not every
  diagnostic field.
* Errors keep each tool's historical rendering (plain string, PIT JSON or
  a raised ``ValueError``); ``OpError`` carries the typed ``ErrorKind``
  next to it so adapters can expose it (MCP ``_meta.alpha_engine.
  error_kind``, CLI exit code) without changing the text.
"""
from __future__ import annotations

import json
from enum import Enum
from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, RootModel

# ===================================================================== base


class Frozen(BaseModel):
    """Immutable value object."""
    model_config = ConfigDict(frozen=True, extra="forbid")


class Request(Frozen):
    """Base of every op request (one field per tool parameter)."""


class Response(BaseModel):
    """Base of op responses: required keys pinned, extra keys allowed."""
    model_config = ConfigDict(frozen=True, extra="allow")


# =============================================================== vocabulary
#: ``universe_basis`` values stamped on results (what the cross-section is)
UniverseBasis = Literal[
    "sp500-pit",                # point-in-time S&P 500 membership intervals
    "snapshot",                 # today's constituents (survivorship-biased)
    "snapshot-fallback",        # PIT asked, date uncovered: snapshot + warning
    "prices-availability",      # every name with local prices on the date
    "caller-list-unvalidated",  # caller-supplied list, never PIT-validated
    "unavailable",              # neither intervals nor snapshot built
]
#: request-side ``universe_basis`` values (validated in the op body)
RequestedBasis = Literal["pit", "snapshot"]
BenchmarkBasis = Literal["snapshot-equal-weight", "caller-supplied"]
PortfolioBasis = Literal["caller-supplied"]
SectorBasis = Literal["snapshot"]
UniverseValidation = Literal["none-no-as-of-date", "single-date-static-list"]
Rebalance = Literal["ME", "W"]
CostClass = Literal["light", "heavy", "write"]
PitPolicy = Literal["required", "fallback_with_warning", "none"]
Profile = Literal["research", "spark", "admin"]
PROFILES: tuple[str, ...] = ("research", "spark", "admin")

#: every provenance stamp key the engine emits, with its meaning
STAMPS: dict[str, str] = {
    "universe_basis": "what the cross-section is (UniverseBasis)",
    "universe": "membership source of a roster (sp500-pit or snapshot)",
    "pit_covered": "the requested date lies inside PIT interval coverage",
    "pit_available": "false on a fail-loud PIT error (no numbers returned)",
    "pit_coverage": "[start, end] of the PIT membership intervals",
    "pit_tail_provisional": "date lies in the censored extension past "
                            "pit_observed_end (disclose as provisional)",
    "pit_observed_end": "last date the intervals were actually observed",
    "pit_extended_to": "date the censored tail was extended to",
    "pit_window_start_clipped_to": "window start moved up to PIT coverage "
                                   "start (no start given)",
    "pit_window_truncated_to": "window end cut to PIT coverage end",
    "member_counts": "members per rebalance / validated date",
    "n_universe_pit": "ever-member count over the window (PIT basis)",
    "n_universe_snapshot": "snapshot constituent count (snapshot basis)",
    "n_priced": "names with prices in the window",
    "in_sample": "metrics are in-sample over the full window",
    "survivorship_biased": "result uses today's constituents historically",
    "tradability_mask": "kernel ranks only member AND price-present names",
    "sector_basis": "sectors come from the current snapshot",
    "sector_excluded_no_sector": "names dropped by sector neutralization",
    "benchmark_basis": "BenchmarkBasis of a Brinson benchmark",
    "portfolio_basis": "PortfolioBasis of a Brinson portfolio",
    "universe_validation": "UniverseValidation of a spark universe_pit list",
    "universe_as_of": "date a spark caller list was validated on",
    "universe_as_of_outside_window": "validation date outside the run window",
    "universe_excluded": "caller names dropped (no local data)",
    "n_requested": "distinct caller names requested",
    "n_validated": "distinct caller names PIT-validated",
    "warning": "human-readable disclosure that must be surfaced",
}


class Stamps(Response):
    """Universe / PIT provenance attached to analytic results."""
    universe_basis: UniverseBasis | None = None
    pit_coverage: list[str | None] | None = None
    member_counts: dict[str, int] | None = None
    pit_tail_provisional: bool | None = None
    pit_observed_end: str | None = None
    pit_extended_to: str | None = None
    pit_window_start_clipped_to: str | None = None
    pit_window_truncated_to: str | None = None
    tradability_mask: bool | None = None
    sector_basis: SectorBasis | None = None
    survivorship_biased: bool | None = None
    warning: str | None = None


# =================================================================== errors
class ErrorKind(str, Enum):
    """Machine-readable error class (``_meta.alpha_engine.error_kind``)."""
    PIT_UNCOVERED = "pit_uncovered"          # PIT intervals missing / not covering
    STALE_DATA = "stale_data"                # data older than its freshness bound
    INVALID_PARAM = "invalid_param"          # bad argument value / combination
    INSUFFICIENT_HISTORY = "insufficient_history"  # too few dates / obs
    NOT_FOUND = "not_found"                  # unknown symbol / id / nothing matched
    DATA_UNAVAILABLE = "data_unavailable"    # store / universe / marts not built
    CONTRACT_VIOLATION = "contract_violation"  # spark §15.2 contract refusal
    SANDBOX_REFUSED = "sandbox_refused"      # sql statement rejected
    TIMEOUT = "timeout"                      # call or query exceeded its limit
    BUSY = "busy"                            # admission queue wait exceeded
    INTERNAL = "internal"                    # unexpected failure


Render = Literal["text", "json", "raise"]


class ErrorEnvelope(Response):
    """Common structured view of any op error."""
    error_kind: ErrorKind
    message: str
    stamps: dict[str, Any] = Field(default_factory=dict)


class OpError(Exception):
    """Typed op failure. ``render`` keeps the tool's historical wire shape:

    * ``text``  -- returned as the tool's plain-string answer (``text``);
    * ``json``  -- returned as a JSON answer (``text`` is the JSON);
    * ``raise`` -- raised as ``ValueError(message)`` (spark contract tools,
      chart argument checks), i.e. an ``isError`` MCP result.
    """

    def __init__(self, kind: ErrorKind | str, message: str, *,
                 render: Render = "text", text: str | None = None,
                 stamps: dict | None = None):
        super().__init__(message)
        self.kind = ErrorKind(kind)
        self.message = message
        self.render: Render = render
        self.text = message if text is None else text
        self.stamps = dict(stamps or {})

    def envelope(self) -> ErrorEnvelope:
        return ErrorEnvelope(error_kind=self.kind, message=self.message,
                             stamps=self.stamps)


def fail(kind: ErrorKind | str, text: str) -> OpError:
    """Plain-string error answer (``raise fail(...)``)."""
    return OpError(kind, text, render="text")


def fail_json(kind: ErrorKind | str, payload: dict, **dumps_kw) -> OpError:
    """JSON error answer; ``payload["error"]`` is the message."""
    text = json.dumps(payload, **dumps_kw)
    stamps = {k: v for k, v in payload.items() if k != "error"}
    return OpError(kind, str(payload.get("error", "")), render="json",
                   text=text, stamps=stamps)


def pit_error(exc: BaseException | str) -> OpError:
    """Fail-loud PIT error (JSON, no numbers, never a snapshot fallback)."""
    return fail_json(ErrorKind.PIT_UNCOVERED, {
        "error": f"PIT unavailable: {exc}",
        "universe_basis": "sp500-pit",
        "pit_available": False,
    }, default=str, indent=2)


def contract_error(message: str,
                   kind: ErrorKind | str = ErrorKind.CONTRACT_VIOLATION
                   ) -> OpError:
    """Raised (``ValueError``) error: spark §15.2 contract, chart args."""
    return OpError(kind, message, render="raise")


def classify_exception(exc: BaseException) -> ErrorKind:
    """Best-effort ErrorKind of an arbitrary raised exception."""
    kind = getattr(exc, "error_kind", None) or getattr(exc, "ae_error_kind",
                                                       None)
    if kind:
        try:
            return ErrorKind(kind)
        except ValueError:
            pass
    cause = exc.__cause__ or exc.__context__
    if cause is not None and cause is not exc:
        inner = getattr(cause, "error_kind", None)
        if inner:
            return ErrorKind(inner)
    name = type(exc).__name__
    if name == "ValidationError":
        return ErrorKind.INVALID_PARAM
    if isinstance(exc, TimeoutError):
        return ErrorKind.TIMEOUT
    text = str(exc)
    if "PIT unavailable" in text:
        return ErrorKind.PIT_UNCOVERED
    return ErrorKind.INTERNAL


# ================================================================= entities
class Instrument(Frozen):
    ticker: str
    name: str | None = None
    gics_sector: str | None = None


class Membership(Frozen):
    """One PIT membership interval (``[start, end)``; end None = current)."""
    ticker: str
    start: str
    end: str | None = None


class Universe(Frozen):
    """A dated roster and how it was resolved."""
    as_of: str | None
    basis: UniverseBasis
    tickers: tuple[str, ...]
    pit_tail_provisional: bool = False


class SnapshotRef(Frozen):
    """An immutable data snapshot (``data/snapshots/<id>``)."""
    snapshot_id: str
    created_at: str | None = None
    code_hash: str | None = None
    config_hash: str | None = None
    inputs_hash: str | None = None


class Signal(Frozen):
    """A cross-sectional signal: a builtin name or a factor-DSL expression."""
    signal_name: str = ""
    expression: str = ""


class Expression(Frozen):
    """Factor DSL expression over CLOSE/OPEN/HIGH/LOW/VOLUME panels."""
    text: str


class Strategy(Frozen):
    """Cross-sectional top-N momentum (the engine's reference strategy)."""
    lookback_days: int = 126
    top_n: int = 20
    rebalance: Rebalance = "ME"
    fees: float = 0.0005
    universe_basis: RequestedBasis = "pit"


class Portfolio(Frozen):
    """Fixed weights (renormalized by ops that need it)."""
    weights: dict[str, float]


class Book(Frozen):
    """A spark-side book: exactly one source among id / holdings / returns."""
    book_id: str | None = None
    holdings: dict[str, float] | None = None
    returns: dict[str, float] | None = None


class Provenance(Frozen):
    """What produced a result (KB projection, cache key inputs). Carried
    on every op answer as ``_meta.alpha_engine.provenance``."""
    op: str
    params: dict[str, Any] = Field(default_factory=dict)
    params_hash: str
    snapshot_id: str | None
    as_of: str | None = None          # AsOf.data_end the op computed under
    code_hash: str | None = None
    config_hash: str | None = None
    env: dict[str, Any] = Field(default_factory=dict)   # python, lock_hash
    computed_at: str | None = None    # ISO-8601 UTC, informational only


class AsOf(Frozen):
    """What one computation may see: a snapshot, a window inside it, and
    the date "today" means for it -- the snapshot's last data date, never
    the wall clock (F18). Readers (``store.read_wide`` / ``read_panels``)
    never return a row past ``end``."""
    snapshot_id: str | None
    data_end: date                    # last date with data in the snapshot
    start: date | None = None
    end: date                         # <= data_end

    @property
    def today(self) -> date:
        """'Today' for default windows: the snapshot's data end."""
        return self.data_end

    def window(self, start=None, end=None) -> "AsOf":
        """Narrow to [start, end] (ISO strings / dates; None keeps the
        bound). ``end`` never moves past this AsOf's end."""
        s = _as_date(start) if start is not None else self.start
        e = _as_date(end) if end is not None else self.end
        return AsOf(snapshot_id=self.snapshot_id, data_end=self.data_end,
                    start=s, end=min(e, self.end))

    def iso(self) -> dict[str, str | None]:
        return {"snapshot_id": self.snapshot_id,
                "data_end": self.data_end.isoformat(),
                "start": self.start.isoformat() if self.start else None,
                "end": self.end.isoformat()}


def _as_date(x) -> date:
    if isinstance(x, datetime):
        return x.date()
    if isinstance(x, date):
        return x
    if hasattr(x, "date") and callable(x.date):    # pandas Timestamp
        return x.date()
    return date.fromisoformat(str(x)[:10])


class Experiment(Frozen):
    """A recorded op run: request + provenance (+ stamps of the result)."""
    provenance: Provenance
    request: dict[str, Any]
    stamps: dict[str, Any] = Field(default_factory=dict)


ENTITIES: tuple[type[BaseModel], ...] = (
    Instrument, Membership, Universe, SnapshotRef, Signal, Expression,
    Strategy, Portfolio, Book, Provenance, Experiment)


# =============================================================== requests
D = Field  # short alias: D(default, description=...)


# ---- data
class GetFactorHistoryRequest(Request):
    factors: str = D(description="comma-separated factor_ids")
    start: str | None = D(None, description="YYYY-MM-DD")
    end: str | None = D(None, description="YYYY-MM-DD")
    limit: int = D(1000, description="rows per factor (tail, cap 5000)")


class EngineStatusRequest(Request):
    pass


class ListInstrumentsRequest(Request):
    query: str = D("", description="ticker/name substring")
    limit: int = D(100, description="max rows")


class GetPriceHistoryRequest(Request):
    symbol: str = D(description="ticker")
    start: str | None = D(None, description="YYYY-MM-DD")
    end: str | None = D(None, description="YYYY-MM-DD")
    limit: int = D(250, description="last N rows (cap 5000)")


class GetLatestQuotesRequest(Request):
    symbols: str = D(description="comma-separated tickers (max 500)")
    limit: int = D(50, description="max rows")


class GetLseHistoryRequest(Request):
    symbol: str = D(description="ticker")
    start: str | None = D(None, description="YYYY-MM-DD")
    end: str | None = D(None, description="YYYY-MM-DD")
    limit: int = D(250, description="last N rows (cap 5000)")


class GetLseYieldsRequest(Request):
    symbols: str = D("US10Y", description="comma-separated tenor codes")
    start: str | None = D(None, description="YYYY-MM-DD")
    end: str | None = D(None, description="YYYY-MM-DD")
    limit: int = D(250, description="last N rows per series (cap 5000)")


class GetLseFundamentalsRequest(Request):
    symbol: str = D(description="ticker")
    report_type: str = D("", description="'' | income | balance | cashflow")
    limit: int = D(200, description="last N rows (cap 2000)")


class UniverseMembersAsOfRequest(Request):
    as_of: str | None = D(None, description="YYYY-MM-DD (default today)")


class CrossSectionReturnsRequest(Request):
    days: int = D(1, description="return horizon in trading days")
    date: str | None = D(None, description="as-of YYYY-MM-DD (default latest)")
    universe: str | None = D(None, description="comma-separated ticker filter")


class SqlRequest(Request):
    query: str = D(description="one read-only DuckDB statement")
    max_rows: int = D(1000, description="row cap (max 5000)")
    timeout_s: float = D(30.0, description="interrupt after (max 120 s)")


class DescribeRequest(Request):
    detail: bool = D(False, description="full schemas/columns instead of "
                                        "the compact index")
    name: str = D("", description="limit to one op or dataset")


# ---- research
class RunMomentumBacktestRequest(Request):
    lookback_days: int = D(126, description="trailing return window (5..756)")
    top_n: int = D(20, description="names held (1..100)")
    rebalance: str = D("ME", description="ME (monthly) | W (weekly)")
    start: str | None = D(None, description="YYYY-MM-DD")
    end: str | None = D(None, description="YYYY-MM-DD")
    fees: float = D(0.0005, description="cost per unit traded notional")
    universe_basis: str = D("pit", description="pit | snapshot")


class RunFactorAnalysisRequest(Request):
    expression: str = D("", description="factor-DSL expression")
    signal_name: str = D("", description="builtin signal name")
    q: int = D(5, description="quantile bins")
    horizon_days: int = D(21, description="forward return horizon")
    rebalance: str = D("ME", description="ME | W")
    sector_neutralize: bool = D(False, description="demean within sectors")
    universe_basis: str = D("pit", description="pit | snapshot")


class RunParamSweepRequest(Request):
    lookbacks: str = D("21,63,126,189,252", description="comma list (5..756)")
    top_ns: str = D("10,20,30,50", description="comma list (1..200)")
    use_gpu: bool = D(False, description="float32 CUDA screening path")
    universe_basis: str = D("pit", description="pit | snapshot")
    start: str | None = D(None, description="YYYY-MM-DD")
    fees: float = D(0.0005, description="cost per unit traded notional")


class MlSignalScoresRequest(Request):
    features: str = D(description="comma-separated builtins / DSL exprs")
    horizon: int = D(21, description="forward return horizon (1..126)")
    model: str = D("ridge", description="ridge | ols | rf")
    rebalance: str = D("ME", description="ME | W")
    refit_every: int = D(1, description="refit every N rebalances")
    min_train_dates: int = D(504, description="history before first score")
    top_k: int = D(10, description="names shown at each end")


# ---- portfolio
class OptimizePortfolioRequest(Request):
    symbols: str = D(description="comma-separated tickers")
    method: str = D("max_sharpe", description="max_sharpe | min_volatility | "
                                              "max_return | hrp | "
                                              "black_litterman")
    max_weight: float | None = D(None, description="single-name cap (0, 1]")


class AttributePortfolioRequest(Request):
    symbols_weights: str = D(description="'AAPL:0.25,MSFT:0.75'")
    factors: str = D("ff_mkt_rf,ff_smb,ff_hml,ff_mom",
                     description="comma-separated factor_ids")


class PortfolioRiskDecompositionRequest(Request):
    symbols_weights: str = D(description="'AAPL:0.25,MSFT:0.75'")
    lookback_days: int = D(756, description="252..2520")
    cov_method: str = D("ewma", description="ewma | sample")
    halflife: int = D(66, description="EWMA half-life (>= 10)")
    newey_west_lags: int | None = D(None, description="Newey-West lags")


class BrinsonAttributionRequest(Request):
    portfolio_rows: str = D(description="'DATE:TICK:w,TICK:w;DATE:...'")
    benchmark_rows: str = D("", description="same format; '' = snapshot EW")


# ---- viz
class ChartBarsRequest(Request):
    title: str = D(description="chart title")
    labels: list[str] = D(description="2..24 unique labels")
    values: list[float] = D(description="one value per label")
    signed: bool = D(False, description="show +/- signs (deltas only)")


class ChartFundamentalsRequest(Request):
    symbol: str = D(description="ticker")


class ChartFanRequest(Request):
    title: str = D(description="chart title")
    labels: list[str] = D(description="2..12 x labels")
    bear: list[float] = D(description="bear path")
    base: list[float] = D(description="base path")
    bull: list[float] = D(description="bull path")


class ChartPriceRequest(Request):
    symbol: str = D(description="ticker")
    start: str | None = D(None, description="YYYY-MM-DD")
    end: str | None = D(None, description="YYYY-MM-DD")
    style: str = D("line", description="line | candles")


class RenderReportRequest(Request):
    report: str = D(description="backtest | factor | single_name | portfolio")
    signal_name: str = D("mom_126d", description="factor: builtin signal")
    expression: str = D("", description="factor: DSL expression")
    q: int = D(5, description="factor: quantile bins")
    horizon: int = D(21, description="factor: horizon days")
    rebalance: str = D("ME", description="ME | W")
    lookback_days: int = D(126, description="backtest: lookback")
    top_n: int = D(10, description="backtest: names held")
    fees: float = D(0.0005, description="backtest: fees")
    start: str | None = D(None, description="YYYY-MM-DD")
    offline: bool = D(False, description="inline plotly.js")
    png_dir: str | None = D(None, description="also export PNGs here")
    theme: str | None = D(None, description="quantflow-dark | quantflow-light")
    symbol: str = D("", description="single_name: ticker")
    weights: str = D("", description="portfolio: 'TICK:w,...'")
    bench_weights: str = D("", description="portfolio: benchmark weights")
    risk_json: str = D("", description="portfolio: risk decomposition JSON")
    brinson_json: str = D("", description="portfolio: Brinson JSON")
    intro: str = D("", description="narrative lead-in")


# ---- admin
class RefreshDataRequest(Request):
    symbols: str | None = D(None, description="comma-separated subset")


# ---- spark §15.2
class RunBacktestRequest(Request):
    hypothesis_id: str = D(description="caller id, echoed")
    signal_ref: str = D(description="caller ref, echoed")
    params: dict = D(description="{type, lookback, holding, turnover}")
    universe_pit: str = D(description="'SYM1,SYM2[,...]@YYYY-MM-DD'")
    dates: dict = D(description="{is_start, is_end, oos_start, oos_end}")
    costs: dict = D(description="{bps, slippage, borrow}")
    splits: dict = D(description="{purge, embargo}")
    seed: int = D(0, description="echoed")


class CausalTestRequest(Request):
    episode_id: str = D(description="caller id, echoed")
    targets: list[str] = D(description=">= 2 tickers")
    conditioning: list[str] | None = D(None, description="extra regressors")
    method: str = D("granger", description="granger (pcmci-* refused)")
    lags: dict | None = D(None, description="{min_lag, max_lag}")


class RiskDecomposeRequest(Request):
    book_id: str | None = D(None, description="refused (no registry)")
    holdings_uri: str | None = D(None, description="JSON or 'T:w,...'")
    returns_uri: str | None = D(None, description="JSON or 'T:r,...'")
    factor_model: str = D("ff5+momentum", description="'+'-joined tokens")


# ============================================================== responses
Row = dict[str, Any]


class Records(RootModel[list[Row]]):
    """JSON array of row objects (``df.to_json(orient="records")``)."""


class FactorHistoryRow(Response):
    factor_id: str
    date: str
    ret: float | None
    frequency: str
    source: str


class FactorHistory(RootModel[list[FactorHistoryRow]]):
    pass


class InstrumentRows(RootModel[list[Instrument]]):
    pass


class PriceRow(Response):
    ticker: str
    date: str
    open: float | None = None
    high: float | None = None
    low: float | None = None
    close: float | None
    adj_close: float | None
    volume: float | None = None


class PriceHistory(RootModel[list[PriceRow]]):
    pass


class QuoteRow(Response):
    ticker: str
    date: str
    close: float | None
    adj_close: float | None
    volume: float | None


class Quotes(RootModel[list[QuoteRow]]):
    pass


class LseCandleRow(Response):
    ticker: str
    date: str
    close: float | None


class LseHistory(RootModel[list[LseCandleRow]]):
    pass


class YieldRow(Response):
    symbol: str
    date: str
    value: float | None


class LseYields(RootModel[list[YieldRow]]):
    pass


class StatementRow(Response):
    symbol: str
    date: str
    report_type: str
    metric: str
    val: float | None


class LseFundamentals(RootModel[list[StatementRow]]):
    pass


class EngineStatus(Response):
    version: str
    catalog: dict
    marts: dict
    storage: dict
    freshness: dict


class MembersAsOf(Response):
    as_of: str | None
    universe: str
    universe_basis: UniverseBasis
    pit_covered: bool
    pit_tail_provisional: bool
    pit_observed_end: str | None
    pit_extended_to: str | None
    n: int
    tickers: list[str]
    warning: str | None = None


class CrossSection(Response):
    as_of: str
    universe_basis: Literal["prices-availability"]
    pit_covered: Literal[False]
    days: int
    n_stocks: int
    gini: float | None
    returns: list[Row]


class SqlResult(Response):
    snapshot_id: str | None = None
    columns: list[Row]
    rows: list[list[Any]]
    row_count: int
    truncated: bool


class Describe(Response):
    ops: list[Row] | dict[str, Row]
    datasets: list[Row] | dict[str, Row]
    error_kinds: list[str]


class BacktestResult(Stamps):
    metrics: dict[str, Any]
    equity_head: dict[str, float]
    equity_tail: dict[str, float]
    universe_basis: UniverseBasis


class FactorAnalysis(Stamps):
    ic: dict[str, Any]
    quantiles: Any
    universe_basis: UniverseBasis
    sector_basis: SectorBasis


class ParamSweep(Stamps):
    device: str
    n_combos: int
    results: list[Row]
    universe_basis: UniverseBasis
    tradability_mask: Literal[True]


class MlScores(Stamps):
    model: str
    horizon_days: int
    features: list[str]
    n_scored_dates: int
    latest_date: str
    top: dict[str, float]
    bottom: dict[str, float]
    universe_basis: UniverseBasis


class Optimization(Response):
    weights: dict[str, float]
    equal_weight_benchmark: dict[str, Any]
    universe_basis: Literal["caller-list-unvalidated"]


class FactorAttribution(Response):
    portfolio: dict[str, float]
    universe_basis: Literal["caller-list-unvalidated"]
    factors: Any
    r2: float | None


class RiskDecomposition(Stamps):
    total_vol: float
    common_vol: float
    specific_vol: float
    weights: dict[str, float]
    factor_exposures: dict[str, Any]
    universe_basis: UniverseBasis


class Brinson(Response):
    benchmark_basis: BenchmarkBasis
    portfolio_basis: PortfolioBasis
    survivorship_biased: bool
    periods: list[Row]
    cumulative_active: dict[str, float]


class ChartArtifact(Response):
    path: str


class Report(Response):
    path: str
    charts: Any
    meta: dict[str, Any]


class Refresh(Response):
    ingested: int
    failed: Any
    budget: Any
    catalog: dict


class SparkBacktest(Response):
    sr: float | None
    T: int
    simulated: Literal[False]
    provider: Literal["alpha_engine"]
    universe_basis: UniverseBasis
    universe_validation: UniverseValidation


class SparkCausal(Response):
    p_values: dict[str, float | None]
    simulated: Literal[False]
    provider: Literal["alpha_engine"]
    universe_basis: Literal["caller-list-unvalidated"]


class SparkRisk(Response):
    exposures: dict[str, float | None]
    specific_risk: float | None
    simulated: Literal[False]
    provider: Literal["alpha_engine"]
    universe_basis: Literal["caller-list-unvalidated"]
