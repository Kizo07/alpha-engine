"""Golden case catalogue: every MCP tool, key CLI commands, library API.

Case ids are ``<surface>.<target>.<label>``. Changing a case's target/args
invalidates its corpus entry (the parity test reports
``definition-changed``); re-record that case with
``record.py --only <id>``.

Placeholders in args: ``{TMP}`` -> per-case scratch tmp dir, ``{DATA}`` ->
per-case data clone.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .harness import Case

# ------------------------------------------------------------------ MCP
_M = []


def m(tool: str, label: str, note: str = "", **args) -> None:
    _M.append(Case(f"mcp.{tool}.{label}", "mcp", tool, args, note))


SPARK_DATES = {"is_start": "2019-01-02", "is_end": "2021-12-31",
               "oos_start": "2022-01-03", "oos_end": "2023-12-29"}
SPARK_COSTS = {"bps": 1.0, "slippage": 0.5, "borrow": 0.0}
SPARK_SPLITS = {"purge": 5, "embargo": 5}
BOOK6 = "AAPL:0.25,MSFT:0.25,XOM:0.2,JPM:0.3"

# data reads
m("get_factor_history", "two_factors_tail", factors="ff_mkt_rf,ff_smb", limit=5)
m("get_factor_history", "window_monthly", factors="aqr_qmj_us,ff_hml",
  start="2020-01-01", end="2020-12-31", limit=50)
m("get_factor_history", "unknown_id", factors="no_such_factor")
m("get_factor_history", "empty_list", factors=" , ")
m("engine_status", "default")
m("list_instruments", "default")
m("list_instruments", "query_bank", query="bank", limit=20)
m("list_instruments", "query_none", query="ZZZZQQ")
m("get_price_history", "aapl_window", symbol="aapl", start="2024-01-01",
  end="2024-03-31")
m("get_price_history", "msft_default_tail", symbol="MSFT")
m("get_price_history", "unknown", symbol="NOPE")
m("get_latest_quotes", "three", symbols="AAPL,MSFT,XOM")
m("get_latest_quotes", "unknown", symbols="NOPE1,NOPE2")
m("get_latest_quotes", "schema_type_error", note="pydantic arg validation",
  symbols=5)
m("get_lse_history", "aapl_window", symbol="AAPL", start="2025-01-01",
  end="2025-02-28")
m("get_lse_history", "unknown", symbol="NOPE")
m("get_lse_yields", "default")
m("get_lse_yields", "two_window", symbols="US10Y,US2Y", start="2025-06-01",
  end="2025-06-30")
m("get_lse_fundamentals", "aapl_income", symbol="AAPL", report_type="income",
  limit=20)
m("get_lse_fundamentals", "msft_all_default", symbol="MSFT")
m("get_lse_fundamentals", "unknown", symbol="NOPE")
# charts (figure JSON via spy; PNG only as dims/metadata)
m("chart_bars", "basic", title="Factor betas", labels=["MKT", "SMB", "HML", "MOM"],
  values=[1.05, -0.21, 0.33, 0.12])
m("chart_bars", "signed", title="Attribution (bps)", labels=["Alloc", "Select", "Inter"],
  values=[12.5, -4.0, 1.25], signed=True)
m("chart_bars", "length_mismatch", labels=["a", "b"], values=[1.0],
  title="bad")
m("chart_bars", "duplicate_labels", labels=["a", "a", "b"],
  values=[1.0, 2.0, 3.0], title="dupes")
m("chart_bars", "too_few", labels=["a"], values=[1.0], title="one")
m("chart_fundamentals", "aapl", symbol="AAPL")
m("chart_fundamentals", "unknown", symbol="NOPE")
m("chart_fan", "basic", title="NVDA scenarios", labels=["2026", "2027", "2028"],
  bear=[90.0, 80.0, 70.0], base=[100.0, 110.0, 120.0], bull=[110.0, 135.0, 160.0])
m("chart_fan", "bad_lengths", title="x", labels=["a", "b"], bear=[1.0],
  base=[1.0, 2.0], bull=[1.0, 2.0])
m("chart_price", "aapl_line_default", symbol="AAPL")
m("chart_price", "msft_candles_window", symbol="MSFT", start="2025-01-01",
  end="2025-06-30", style="candles")
m("chart_price", "bad_style", symbol="AAPL", style="bars")
m("chart_price", "unknown", symbol="NOPE")
# PIT / cross-section
m("universe_members_as_of", "default_today")
m("universe_members_as_of", "2010_mid", as_of="2010-06-30")
m("universe_members_as_of", "pre_coverage", as_of="1990-01-02")
m("universe_members_as_of", "provisional_tail", as_of="2026-10-01")
m("cross_section_returns", "default")
m("cross_section_returns", "dated_5d", days=5, date="2024-06-28")
m("cross_section_returns", "filtered_dated", date="2025-03-14",
  universe="AAPL,MSFT,XOM,JPM,NVDA",
  note="records current SQL param-count bug on the dated+filtered path")
m("cross_section_returns", "filtered_latest", days=3,
  universe="AAPL,MSFT,XOM,JPM,NVDA")
m("cross_section_returns", "no_data", date="1980-01-02")
# backtests
m("run_momentum_backtest", "default", note="F5: default start predates PIT")
m("run_momentum_backtest", "snapshot_2015_lb126_top20",
  note="F17 reference case", universe_basis="snapshot", start="2015-01-01")
m("run_momentum_backtest", "pit_2010", note="F17: PIT from 2010",
  start="2010-01-01")
m("run_momentum_backtest", "pit_weekly_window", lookback_days=63, top_n=10,
  rebalance="W", start="2018-01-01", end="2020-12-31", fees=0.001)
m("run_momentum_backtest", "pit_start_before_coverage", start="1990-01-01")
m("run_momentum_backtest", "bad_basis", universe_basis="survivor")
m("run_momentum_backtest", "bad_rebalance", rebalance="Q")
m("run_param_sweep", "default", note="F5: default start predates PIT")
m("run_param_sweep", "snapshot_default_grid", universe_basis="snapshot")
m("run_param_sweep", "snapshot_cpu_small", lookbacks="63,126",
  top_ns="10,20", use_gpu=False, universe_basis="snapshot")
m("run_param_sweep", "invalid_lists", lookbacks="1,2", top_ns="")
# factor research
m("run_factor_analysis", "default", note="F5: default start predates PIT")
m("run_factor_analysis", "pit_mom_63d", note="F5: PIT unreachable (no start)",
  signal_name="mom_63d")
m("run_factor_analysis", "snapshot_mom_126d", signal_name="mom_126d",
  universe_basis="snapshot")
m("run_factor_analysis", "snapshot_expr_weekly",
  expression="CLOSE / @mavg(CLOSE, 1y) - 1", q=4, horizon_days=10,
  rebalance="W", universe_basis="snapshot")
m("run_factor_analysis", "snapshot_sector_neutral", signal_name="vol_63d",
  sector_neutralize=True, universe_basis="snapshot")
m("run_factor_analysis", "unknown_signal", signal_name="nope_1d",
  universe_basis="snapshot")
m("run_factor_analysis", "bad_basis", universe_basis="x")
m("ml_signal_scores", "ridge_two", features="mom_63d,vol_63d")
m("ml_signal_scores", "ols_weekly", features="mom_126d,rsi_14,reversal_5d",
  model="ols", rebalance="W", horizon=5, min_train_dates=252, top_k=5)
m("ml_signal_scores", "expr_comma_split",
  features="mom_126d,CLOSE / @mavg(CLOSE, 1y) - 1",
  note="comma inside a DSL call is split as a feature separator")
m("ml_signal_scores", "bad_model", features="mom_63d", model="xgb")
m("ml_signal_scores", "bad_feature", features="not_a_signal(")
# portfolio
m("optimize_portfolio", "max_sharpe", symbols="AAPL,MSFT,XOM,JPM,JNJ,PG")
m("optimize_portfolio", "min_vol_capped", symbols="AAPL,MSFT,XOM,JPM,JNJ,PG",
  method="min_volatility", max_weight=0.3)
m("optimize_portfolio", "max_return_capped", symbols="AAPL,MSFT,XOM,JPM,JNJ,PG",
  method="max_return", max_weight=0.4)
m("optimize_portfolio", "hrp", symbols="AAPL,MSFT,XOM,JPM,JNJ,PG,KO,NVDA",
  method="hrp")
m("optimize_portfolio", "black_litterman", symbols="AAPL,MSFT,XOM,JPM,JNJ,PG",
  method="black_litterman", max_weight=0.35)
m("optimize_portfolio", "unknown_method", symbols="AAPL,MSFT", method="kelly")
m("optimize_portfolio", "bad_max_weight", symbols="AAPL,MSFT", max_weight=1.5)
m("optimize_portfolio", "no_symbols", symbols=" ")
m("attribute_portfolio", "default_factors", symbols_weights=BOOK6)
m("attribute_portfolio", "custom_factors", symbols_weights="AAPL,MSFT,NVDA",
  factors="ff_mkt_rf,ff_rmw,ff_cma,no_such")
m("attribute_portfolio", "unknown_names", symbols_weights="NOPE:1")
m("portfolio_risk_decomposition", "ewma_default", symbols_weights=BOOK6)
m("portfolio_risk_decomposition", "sample_nw", symbols_weights=BOOK6,
  lookback_days=504, cov_method="sample", newey_west_lags=5)
m("portfolio_risk_decomposition", "bad_cov", symbols_weights=BOOK6,
  cov_method="ledoit")
m("brinson_attribution", "default_bench",
  portfolio_rows="2024-01-31:AAPL:0.3,MSFT:0.4,XOM:0.3;"
                 "2024-06-28:AAPL:0.5,JPM:0.25,XOM:0.25;"
                 "2024-12-31:NVDA:0.5,JPM:0.5")
m("brinson_attribution", "caller_bench",
  portfolio_rows="2024-01-31:AAPL:0.6,XOM:0.4;2024-06-28:AAPL:0.3,XOM:0.7",
  benchmark_rows="2024-01-31:AAPL:0.5,XOM:0.5;2024-06-28:AAPL:0.5,XOM:0.5")
m("brinson_attribution", "undated_row", portfolio_rows="AAPL:0.5,MSFT:0.5")
m("brinson_attribution", "single_row", portfolio_rows="2024-01-31:AAPL:1.0")
# reports
m("render_report", "backtest_2015_dark", report="backtest", start="2015-01-01",
  theme="quantflow-dark", intro="Golden backtest", note="F17 (equity path)")
m("render_report", "factor_pit_2012", report="factor",
  signal_name="mom_63d", start="2012-01-01", q=4)
m("render_report", "single_name_png", report="single_name", symbol="AAPL",
  start="2024-01-01", png_dir="{TMP}/png", theme="quantflow-light")
m("render_report", "portfolio_full", report="portfolio",
  weights="AAPL:0.4,MSFT:0.3,XOM:0.3", bench_weights="AAPL:0.2,MSFT:0.2,XOM:0.6",
  risk_json='{"total_vol": 0.21, "common_vol": 0.17, "specific_vol": 0.12, '
            '"factor_exposures": {"MOMENTUM": 0.4, "VOLATILITY": -0.2}}',
  brinson_json='{"periods": [{"index": "2024-06-28", "allocation": 0.01, '
               '"selection": -0.004, "interaction": 0.001, '
               '"active": 0.007}], "cumulative_active": {"2024-06-28": 0.007}}')
m("render_report", "single_name_missing_symbol", report="single_name")
m("render_report", "bad_kind", report="pdf")
# refresh_data: never executed (network). Covered by tools/list schema only.
# spark-mcp §15.2 contract
m("run_backtest", "momentum_unvalidated", hypothesis_id="h-1",
  signal_ref="mom20", params={"type": "momentum", "lookback": 20,
                              "holding": 1, "turnover": 1.0},
  universe_pit="AAPL,MSFT,XOM,JPM,JNJ,PG,KO,NVDA", dates=SPARK_DATES,
  costs=SPARK_COSTS, splits=SPARK_SPLITS, seed=7)
m("run_backtest", "reversal_validated", hypothesis_id="h-2",
  signal_ref="rev5", params={"type": "reversal", "lookback": 5, "holding": 3},
  universe_pit="AAPL,MSFT,XOM,JPM,JNJ,PG@2020-06-30", dates=SPARK_DATES,
  costs=SPARK_COSTS, splits={"purge": 0, "embargo": 0})
m("run_backtest", "non_member_raises", hypothesis_id="h-3", signal_ref="x",
  params={"type": "momentum"}, universe_pit="AAPL,MSFT,TSLA,XOM@2015-06-30",
  dates=SPARK_DATES, costs=SPARK_COSTS, splits=SPARK_SPLITS)
m("run_backtest", "uncovered_date_raises", hypothesis_id="h-4", signal_ref="x",
  params={"type": "momentum"}, universe_pit="AAPL,MSFT,XOM@1990-01-02",
  dates=SPARK_DATES, costs=SPARK_COSTS, splits=SPARK_SPLITS)
m("run_backtest", "unknown_type_raises", hypothesis_id="h-5", signal_ref="x",
  params={"type": "carry"}, universe_pit="AAPL,MSFT,XOM", dates=SPARK_DATES,
  costs=SPARK_COSTS, splits=SPARK_SPLITS)
m("run_backtest", "missing_dates_key_raises", hypothesis_id="h-6",
  signal_ref="x", params={"type": "momentum"}, universe_pit="AAPL,MSFT,XOM",
  dates={"is_start": "2019-01-02"}, costs=SPARK_COSTS, splits=SPARK_SPLITS)
m("run_backtest", "too_few_symbols_raises", hypothesis_id="h-7",
  signal_ref="x", params={"type": "momentum"}, universe_pit="AAPL,NOPE1,NOPE2",
  dates=SPARK_DATES, costs=SPARK_COSTS, splits=SPARK_SPLITS)
m("run_backtest", "schema_missing_params", note="pydantic arg validation",
  hypothesis_id="h-8", signal_ref="x", universe_pit="AAPL,MSFT,XOM",
  dates=SPARK_DATES, costs=SPARK_COSTS, splits=SPARK_SPLITS)
m("causal_test", "granger_three", episode_id="e-1",
  targets=["AAPL", "MSFT", "NVDA"])
m("causal_test", "conditioned_lags", episode_id="e-2", targets=["XOM", "JPM"],
  conditioning=["AAPL"], lags={"min_lag": 2, "max_lag": 4})
m("causal_test", "pcmci_refused", episode_id="e-3", targets=["AAPL", "MSFT"],
  method="pcmci-plus")
m("causal_test", "one_target_raises", episode_id="e-4", targets=["AAPL"])
m("risk_decompose", "holdings_json", holdings_uri='{"AAPL": 0.4, "MSFT": 0.3, "JPM": 0.3}')
m("risk_decompose", "returns_comma_ff3", returns_uri="AAPL:0.5,XOM:0.5",
  factor_model="ff3")
m("risk_decompose", "book_id_refused", book_id="book-1")
m("risk_decompose", "two_sources_holdings_wins", holdings_uri="AAPL:1",
  returns_uri="MSFT:1", note="caller-guaranteed exclusivity is not enforced")
m("risk_decompose", "unknown_factor_raises", holdings_uri="AAPL:1",
  factor_model="ff5+bogus")

MCP_CASES = [Case("mcp_meta.tools_list.all", "mcp_meta", "tools/list", {})] + _M

# ------------------------------------------------------------------ CLI
_C = []


def c(label: str, *argv: str, note: str = "", unordered: tuple = ()) -> None:
    _C.append(Case(f"cli.{label}", "cli", argv[0], list(argv), note,
                   unordered))


c("status", "status")
c("datasets_list", "datasets", "list")
c("factors_list", "factors", "list", unordered=("stdout",),
  note="ORDER BY factor_id only: daily/monthly rows of one id tie")
c("ext_list", "ext", "list")
c("demo_default", "demo", note="F17: PIT from 2010 (vectorbt runner)")
c("demo_rf", "demo", "--rf", note="F17: PIT from 2010 with rf")
c("factor_report_builtin_snapshot", "factor-report", "--signal", "mom_63d",
  "--start", "2015-01-01", "--universe-basis", "snapshot")
c("factor_report_expr_pit", "factor-report", "--expr",
  "CLOSE / @mavg(CLOSE, 1y) - 1", "--start", "2012-01-01", "--q", "4")
c("factor_report_pit_default", "factor-report",
  note="F5-like: default start predates PIT")
c("sweep_pit_2010", "sweep", "--start", "2010-01-01", "--lookbacks", "63,126",
  "--top-ns", "10,20", "--no-gpu")
c("attribute", "attribute", "--symbols", BOOK6)
c("report_backtest", "report", "backtest", "--start", "2015-01-01",
  note="F17 (equity path)")
c("report_single_name", "report", "single_name", "--symbol", "MSFT",
  "--start", "2025-01-01", "--out", "{TMP}/sn.html")

CLI_CASES = list(_C)

# ------------------------------------------------------------------ LIB
LIB: dict = {}
_L = []


def lib(key: str, label: str, note: str = "", **args):
    def deco(fn):
        LIB[key] = fn
        return fn
    _L.append(Case(f"lib.{key}.{label}", "lib", key, args, note))
    return deco


def _rng(seed: int = 7) -> np.random.Generator:
    return np.random.default_rng(seed)


def _px(n: int = 160, seed: int = 7, start: str = "2024-01-02") -> pd.Series:
    idx = pd.bdate_range(start, periods=n)
    return pd.Series(100 * np.exp(np.cumsum(_rng(seed).normal(0.0004, 0.015, n))),
                     index=idx, name="px")


def _store_prices(ticks, start, end):
    from alpha_engine.catalog import adj_close_matrix
    return adj_close_matrix(ticks, start=start, end=end)


@lib("performance_report", "synthetic")
def _perf(ws, rf_percent: bool = False):
    from alpha_engine.backtest.metrics import performance_report
    eq = _px(300, 3)
    if rf_percent:
        return performance_report(eq, rf=5.0)  # percent, not decimal: raises
    rf = pd.Series(0.0001, index=eq.index[::5])
    return {"plain": performance_report(eq),
            "rf_scalar": performance_report(eq, rf=0.0001),
            "rf_series": performance_report(eq, rf=rf)}


_L.append(Case("lib.performance_report.rf_percent_raises", "lib",
               "performance_report", {"rf_percent": True}))


@lib("run_weighted", "store_monthly")
def _rw(ws):
    from alpha_engine.backtest.engine import run_weighted
    prices = _store_prices(["AAPL", "MSFT", "XOM", "JPM", "JNJ", "PG"],
                           "2018-01-01", "2020-12-31")
    w = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
    ms = prices.groupby(prices.index.to_period("M")).tail(1).index
    for i, d in enumerate(ms):
        cols = list(prices.columns[(i % 2)::2])
        w.loc[d:, :] = 0.0
        w.loc[d:, cols] = 1.0 / len(cols)
    out = run_weighted(prices, w, fees=0.001)
    return out


@lib("run_sma_cross", "store_aapl",
     note="P3a: recorded on backtesting.py; replayed on the numba engine")
def _sma(ws):
    from alpha_engine.backtest.backtesting_runner import run_sma_cross
    from alpha_engine.catalog import price_history
    raw = price_history("AAPL", start="2012-01-01", end="2024-12-31")
    raw["date"] = pd.to_datetime(raw["date"])
    ohlc = raw.set_index("date").sort_index()
    out = {}
    for fast, slow, cash, comm in ((20, 50, 1_000_000, 0.0005),
                                   (5, 30, 10_000, 0.002)):
        res = run_sma_cross(ohlc, fast=fast, slow=slow, cash=cash,
                            commission=comm)
        out[f"{fast}_{slow}"] = {"metrics": res["metrics"],
                                 "equity_monthly": res["equity"].iloc[::21]}
    return out


@lib("optimize_skfolio", "store_10")
def _osk(ws):
    from alpha_engine.optimize import optimize_skfolio
    prices = _store_prices(["AAPL", "MSFT", "XOM", "JPM", "JNJ", "PG", "KO",
                            "NVDA", "BRK-B", "GOOGL"], "2019-01-01", "2023-12-31")
    return optimize_skfolio(prices, max_weight=0.3)


@lib("FactorRegistry", "roundtrip_eval")
def _freg(ws):
    from alpha_engine.factors.expressions import FactorRegistry
    path = ws.tmp / "factors.yaml"
    reg = FactorRegistry(path)
    reg.define("VALUEISH=CLOSE / @mavg(CLOSE, 21d) - 1")
    reg.define("rng", "HIGH / LOW - 1")
    reg.save()
    reg2 = FactorRegistry.load(path)
    idx = pd.bdate_range("2024-01-02", periods=80)
    r = _rng(11)
    close = pd.DataFrame(100 * np.exp(np.cumsum(r.normal(0, 0.01, (80, 3)), 0)),
                         index=idx, columns=["A", "B", "C"])
    env = {"CLOSE": close, "HIGH": close * 1.01, "LOW": close * 0.99}
    errs = {}
    for bad in ("1BAD=CLOSE", "NOEQUALS", "FUT=@shift(CLOSE, -5)"):
        try:
            FactorRegistry(path).define(bad)
            errs[bad] = None
        except Exception as e:  # noqa: BLE001
            errs[bad] = f"{type(e).__name__}: {e}"
    return {"factors": reg2.factors, "file": path.read_text(),
            "VALUEISH": reg2.evaluate("valueish", env),
            "RNG": reg2.evaluate("RNG", env), "errors": errs}


@lib("Portfolio", "store_roundtrip")
def _pf(ws):
    from alpha_engine.portfolio import Portfolio
    prices = _store_prices(["AAPL", "MSFT", "XOM", "JPM"], "2021-01-01",
                           "2022-12-30")
    long = pd.DataFrame({
        "date": ["2021-01-29"] * 3 + ["2021-06-30"] * 2 + ["2022-01-31"] * 4,
        "ticker": ["AAPL", "MSFT", "XOM", "AAPL", "JPM", "AAPL", "MSFT",
                   "XOM", "JPM"],
        "weight": [2, 1, 1, 1, 1, 1, 1, 1, 1]})
    p = Portfolio.from_long(long, name="golden", params={"src": "golden"})
    p.append("2022-06-30", ["XOM", "JPM"], [0.6, 0.4])
    path = p.save(ws.tmp / "pf.json")
    p2 = Portfolio.load(path)
    return {"weights": p2.weights, "params": p2.params, "name": p2.name,
            "long": p2.to_long(), "daily_returns": p2.daily_returns(prices),
            "turnover": p2.turnover_series(), "summary": p2.summary(prices),
            "equal_weight": Portfolio.equal_weight(
                ["AAPL", "MSFT"], ["2021-01-29", "2021-02-26"]).weights}


# ----- viz: every public builder, rotating themes ------------------------
THEMES = [None, "quantflow-dark", "quantflow-light", "ledger-dark",
          "ledger-light", "studio-white"]


def _theme(i: int):
    return THEMES[i % len(THEMES)]


def _viz_builders():
    r = _rng(5)
    px = _px(160, 5)
    idx = px.index
    rets = px.pct_change().dropna()
    ohlc = pd.DataFrame({"open": px * 0.998, "high": px * 1.01,
                         "low": px * 0.99, "close": px})
    me = pd.date_range("2021-01-31", periods=36, freq="ME")
    return {
        "equity_drawdown": lambda t: dict(
            equity=px, benchmark=_px(160, 9), title="Equity", theme=t),
        "ic_series": lambda t: dict(
            ic=pd.Series(r.normal(0.02, 0.05, 36), index=me), rolling=6, theme=t),
        "ic_decay": lambda t: dict(
            decay_df=pd.DataFrame({"horizon": [1, 5, 10, 21, 63],
                                   "ic_mean": [0.03, 0.025, 0.02, 0.015, 0.01],
                                   "ic_ir": [0.3, 0.25, 0.2, 0.18, 0.1]}),
            theme=t),
        "quantile_wealth": lambda t: dict(
            wealth=pd.DataFrame({str(b): np.linspace(1, 1 + b / 10, 50)
                                 for b in range(1, 6)},
                                index=pd.bdate_range("2024-01-02", periods=50)),
            theme=t),
        "coverage": lambda t: dict(
            coverage_series=pd.Series(np.arange(400, 436), index=me), theme=t),
        "metrics_table": lambda t: dict(
            metrics={"cagr": 0.12, "sharpe": 1.1, "max_drawdown": -0.25,
                     "n_days": 2520, "start": "2015-01-02"}, theme=t),
        "price_technicals": lambda t: dict(
            price=px, volume=pd.Series(r.integers(1e6, 5e6, 160).astype(float),
                                       index=idx), theme=t),
        "price_technicals_ohlc": lambda t: dict(price=px, ohlc=ohlc, theme=t),
        "waterfall_bridge": lambda t: dict(
            labels=["Start", "Rev", "Cost", "Tax", "End"],
            values=[100.0, 25.0, -10.0, -5.0, 110.0], theme=t),
        "scenario_fan": lambda t: dict(
            projections=pd.DataFrame({"bear": [90, 80], "base": [100, 110],
                                      "bull": [110, 130]},
                                     index=["2026", "2027"]), theme=t),
        "attribution_bars": lambda t: dict(
            contrib={"MKT": 0.04, "SMB": -0.01, "HML": 0.005}, theme=t),
        "comps_bars": lambda t: dict(
            values={"AAPL": 30.1, "MSFT": 35.2, "GOOGL": 22.0},
            metric_name="P/E", highlight=["AAPL"], theme=t),
        "event_timeline": lambda t: dict(
            events=[("2024-03-01", "Earnings $1B"), ("2024-05-15", "Investor day")],
            price=px, theme=t),
        "returns_dist": lambda t: dict(returns=rets, bins=30, theme=t),
        "price_levels": lambda t: dict(
            price=px, levels={"support": 95.0, "resistance": 115.0}, theme=t),
        "scatter_xy": lambda t: dict(
            x=list(r.normal(0, 1, 20)), y=list(r.normal(0, 1, 20)),
            labels=[f"N{i}" for i in range(20)], theme=t),
        "corr_heatmap": lambda t: dict(
            matrix=pd.DataFrame(np.corrcoef(r.normal(0, 1, (4, 50))),
                                index=list("ABCD"), columns=list("ABCD")),
            theme=t),
        "seasonality_grid": lambda t: dict(
            monthly=pd.Series(r.normal(0, 0.03, 36), index=me), theme=t),
        "distribution_box": lambda t: dict(
            groups={"bull": r.normal(0.01, 0.03, 100),
                    "bear": r.normal(-0.01, 0.05, 100)}, mode="violin", theme=t),
        "treemap_weights": lambda t: dict(
            weights={"AAPL": 0.35, "MSFT": 0.30, "NVDA": 0.20, "XOM": 0.15},
            groups={"AAPL": "Tech", "MSFT": "Tech", "NVDA": "Tech",
                    "XOM": "Energy"}, theme=t),
        "mix_area": lambda t: dict(
            mix=pd.DataFrame({"a": np.linspace(0.2, 0.6, 12),
                              "b": np.linspace(0.8, 0.4, 12)},
                             index=pd.date_range("2023-01-31", periods=12,
                                                 freq="ME")), theme=t),
        "radar_profile": lambda t: dict(
            profiles={"MSFT": [0.8, 0.6, 0.9, 0.4, 0.7],
                      "AAPL": [0.7, 0.5, 0.6, 0.9, 0.2]},
            categories=["value", "mom", "quality", "size", "lowvol"], theme=t),
        "coef_intervals": lambda t: dict(
            coefs={"MKT": 1.02, "SMB": -0.2}, lower={"MKT": 0.9, "SMB": -0.35},
            upper={"MKT": 1.14, "SMB": -0.05}, theme=t),
        "brinson_effects": lambda t: dict(
            periods=pd.DataFrame({"allocation": [0.01, -0.002],
                                  "selection": [0.004, 0.003],
                                  "interaction": [0.0005, -0.001]},
                                 index=pd.to_datetime(["2024-06-28",
                                                       "2024-12-31"])),
            cumulative=pd.Series([0.0145, 0.0145],
                                 index=pd.to_datetime(["2024-06-28",
                                                       "2024-12-31"])),
            theme=t),
        "risk_decomposition": lambda t: dict(
            decomp={"total_vol": 0.2, "common_vol": 0.16, "specific_vol": 0.12,
                    "factor_exposures": {"MOMENTUM": 0.3, "SIZE": -0.1}},
            theme=t),
        "weights_donut": lambda t: dict(
            weights={f"T{i}": w for i, w in enumerate(
                [0.2, 0.15, 0.1, 0.1, 0.1, 0.08, 0.07, 0.06, 0.05, 0.05, 0.04])},
            top_n=8, theme=t),
        "sector_allocation": lambda t: dict(
            portfolio={"Tech": 0.5, "Energy": 0.2, "Health": 0.3},
            benchmark={"Tech": 0.3, "Energy": 0.1, "Health": 0.2,
                       "Utilities": 0.4}, theme=t),
        "rolling_risk": lambda t: dict(returns=rets, window=21, theme=t),
        "financials_trend": lambda t: dict(
            df=pd.DataFrame({"revenue": [100.0, 120.0, 150.0],
                             "eps": [1.1, 1.4, 1.9]},
                            index=["FY23", "FY24", "FY25"]),
            bar_cols=["revenue"], theme=t),
        "dataframe_table": lambda t: dict(
            df=pd.DataFrame({"ticker": ["AAPL", "MSFT"], "weight": [0.6, 0.4]}),
            title="Holdings", theme=t),
    }


def _viz_call(ws, builder: str, theme_idx: int = 0):
    from alpha_engine import viz
    kwargs = _viz_builders()[builder](_theme(theme_idx))
    fn = getattr(viz, builder.replace("_ohlc", ""))
    return fn(**kwargs)


LIB["viz"] = _viz_call
for _i, _b in enumerate(_viz_builders()):
    _L.append(Case(f"lib.viz.{_b}", "lib", "viz",
                   {"builder": _b, "theme_idx": _i}))


@lib("viz_helpers", "themes_formatters")
def _viz_helpers(ws):
    import plotly.graph_objects as go

    from alpha_engine import viz
    out = {"themes": {k: v for k, v in viz.QUANTFLOW_THEMES.items()},
           "THEME": viz.THEME,
           "fmt": [viz.fmt_pct(0.1234), viz.fmt_pct(-0.05, 2), viz.fmt_bps(0.0012),
                   viz.fmt_mult(12.345), viz.fmt_pct(float("nan"))],
           "caption": viz.caption("2026-11-13", "alpha_engine"),
           "metrics_markdown": viz.metrics_markdown(
               {"cagr": 0.1, "sharpe": 1.2, "n": 5}, caption_text="cap"),
           "template_dark": viz.quantflow_template(True).to_plotly_json(),
           "template_light": viz.quantflow_template("quantflow-light").to_plotly_json()}
    fig = go.Figure(go.Scatter(x=[1, 2, 3], y=[3, 1, 2]))
    viz.apply_quantflow(fig, dark=False, title="applied")
    viz.stamp(fig, asof="2026-11-13", source="golden", params={"k": 1})
    out["applied_fig"] = fig
    return out


@lib("viz_save_figure", "png_export")
def _viz_save(ws):
    from alpha_engine import viz
    fig = viz.attribution_bars({"A": 0.1, "B": -0.05}, theme="ledger-dark")
    return viz.save_figure(fig, ws.tmp / "bars.png", width=800, height=520,
                           caption_text=viz.caption("2026-11-13", "golden"))


LIB_CASES = list(_L)

ALL_CASES = MCP_CASES + CLI_CASES + LIB_CASES


def by_id() -> dict:
    out = {}
    for case in ALL_CASES:
        if case.id in out:
            raise ValueError(f"duplicate case id {case.id}")
        out[case.id] = case
    return out
