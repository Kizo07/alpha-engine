"""TDD: spark-mcp §15.2 provider tools contract.

run_backtest / causal_test / risk_decompose must:
- return a JSON object (string) with the contract keys, simulated=False
  and provider="alpha_engine"
- compute on the real local store (never simulated)
- refuse with ValueError: unknown signal type, pcmci-* methods,
  book_id source, <3 resolvable symbols, unknown factor token
"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.localdata

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def _call_tool(name, kwargs):
    import alpha_engine.mcp_server as m

    async def call():
        return await m.mcp.call_tool(name, kwargs)

    result = asyncio.run(call())
    return json.loads(result.content[0].text)


_BT_KWARGS = {
    "hypothesis_id": "hyp_test",
    "signal_ref": "test",
    "params": {"type": "momentum", "lookback": 20, "holding": 1,
               "turnover": 1.0},
    "universe_pit": "AAPL,MSFT,JPM,XOM,NVDA@2024-12-31",
    "dates": {"is_start": "2023-01-03", "is_end": "2023-12-29",
              "oos_start": "2024-01-02", "oos_end": "2024-12-31"},
    "costs": {"bps": 5.0, "slippage": 2.0, "borrow": 0.0},
    "splits": {"purge": 2, "embargo": 2},
    "seed": 7,
}


def test_run_backtest_happy_path():
    payload = _call_tool("run_backtest", _BT_KWARGS)
    for key in ("sr", "T", "skew", "kurt", "gross_sr", "cost_drag",
                "ic_mean", "ic_series_uri", "symbols", "oos_sr", "oos_T",
                "simulated", "provider"):
        assert key in payload, key
    assert payload["simulated"] is False
    assert payload["provider"] == "alpha_engine"
    for key in ("sr", "skew", "kurt", "gross_sr", "cost_drag", "ic_mean",
                "oos_sr"):
        assert isinstance(payload[key], float), key
    assert isinstance(payload["T"], int) and payload["T"] >= 10
    assert isinstance(payload["oos_T"], int) and payload["oos_T"] > 0
    assert payload["symbols"] == 5
    assert payload["cost_drag"] > 0  # costs strictly reduce Sharpe


def test_run_backtest_reversal_runs():
    kw = dict(_BT_KWARGS, params={"type": "reversal", "lookback": 5})
    payload = _call_tool("run_backtest", kw)
    assert payload["simulated"] is False
    assert payload["T"] >= 10


def test_causal_test_happy_path():
    payload = _call_tool("causal_test", {
        "episode_id": "ep_test",
        "targets": ["AAPL", "MSFT", "JPM"],
        "conditioning": [],
        "method": "granger",
        "lags": {"min_lag": 1, "max_lag": 5},
    })
    for key in ("method", "targets", "conditioning", "lags", "p_values",
                "window", "simulated", "provider"):
        assert key in payload, key
    assert payload["simulated"] is False
    assert payload["provider"] == "alpha_engine"
    assert payload["method"] == "granger"
    assert set(payload["p_values"]) == {
        "AAPL->MSFT", "AAPL->JPM", "MSFT->AAPL", "MSFT->JPM",
        "JPM->AAPL", "JPM->MSFT"}
    assert all(0.0 <= p <= 1.0 for p in payload["p_values"].values())
    win = payload["window"]
    assert {"start", "end", "obs"} <= set(win)
    assert win["obs"] > 500


def test_risk_decompose_happy_path():
    payload = _call_tool("risk_decompose", {
        "book_id": None,
        "holdings_uri": '{"AAPL": 0.4, "MSFT": 0.3, "JPM": 0.3}',
        "returns_uri": None,
        "factor_model": "ff5+momentum",
    })
    for key in ("factor_model", "book", "exposures", "specific_risk",
                "window", "simulated", "provider"):
        assert key in payload, key
    assert payload["simulated"] is False
    assert payload["provider"] == "alpha_engine"
    assert set(payload["exposures"]) == {
        "ff_mkt_rf", "ff_smb", "ff_hml", "ff_rmw", "ff_cma", "ff_mom"}
    assert all(isinstance(b, float) for b in payload["exposures"].values())
    assert payload["specific_risk"] > 0.0
    assert payload["window"]["obs"] >= 60
    # weights already sum to 1 -> no normalization reported
    assert payload["normalized"] is False


def test_risk_decompose_comma_spec_normalizes():
    payload = _call_tool("risk_decompose", {
        "book_id": None,
        "holdings_uri": "AAPL:2,MSFT:1,JPM:1",  # sums to 4
        "returns_uri": None,
        "factor_model": "ff3",
    })
    assert payload["simulated"] is False
    assert payload["normalized"] is True
    assert set(payload["exposures"]) == {"ff_mkt_rf", "ff_smb", "ff_hml"}
    assert abs(sum(payload["weights"].values()) - 1.0) < 1e-6


# --- named refusals (ValueError per the contract) ---


def test_run_backtest_unknown_signal_type():
    from alpha_engine import spark_bridge

    with pytest.raises(ValueError, match="supported types"):
        spark_bridge.run_backtest(**{**_BT_KWARGS,
                                     "params": {"type": " astrology "}})


def test_run_backtest_too_few_symbols():
    from alpha_engine import spark_bridge

    with pytest.raises(ValueError, match=">= 3 symbols"):
        spark_bridge.run_backtest(
            **{**_BT_KWARGS, "universe_pit": "AAPL,ZZZNOPE1,ZZZNOPE2"})


def test_causal_test_pcmci_refused():
    from alpha_engine import spark_bridge

    with pytest.raises(ValueError, match="use method='granger'"):
        spark_bridge.causal_test(
            episode_id="ep", targets=["AAPL", "MSFT"], conditioning=[],
            method="pcmci-parcorr", lags={"min_lag": 1, "max_lag": 5})


def test_causal_test_too_few_targets():
    from alpha_engine import spark_bridge

    with pytest.raises(ValueError, match=">= 2 resolvable targets"):
        spark_bridge.causal_test(
            episode_id="ep", targets=["AAPL", "ZZZNOPE"], conditioning=[],
            method="granger", lags={"min_lag": 1, "max_lag": 5})


def test_risk_decompose_book_id_refused():
    from alpha_engine import spark_bridge

    with pytest.raises(ValueError, match="no book registry"):
        spark_bridge.risk_decompose(
            book_id="book_123", holdings_uri=None, returns_uri=None,
            factor_model="ff5+momentum")


def test_risk_decompose_bad_spec_and_factor():
    from alpha_engine import spark_bridge

    with pytest.raises(ValueError, match="unsupported book spec"):
        spark_bridge.risk_decompose(
            book_id=None, holdings_uri="/nonexistent/holdings.parquet",
            returns_uri=None, factor_model="ff5+momentum")
    with pytest.raises(ValueError, match="unknown factor token"):
        spark_bridge.risk_decompose(
            book_id=None, holdings_uri="AAPL:0.5,MSFT:0.5",
            returns_uri=None, factor_model="ff5+astrology")


# --- PIT stamps (B.5.4): validated static list, fail-loud on non-member ---


def test_run_backtest_pit_stamps_validated():
    from alpha_engine.universe import members_on, pit_coverage

    payload = _call_tool("run_backtest", _BT_KWARGS)
    assert payload["universe_as_of"] == "2024-12-31"
    assert payload["universe_basis"] == "sp500-pit"
    assert payload["universe_validation"] == "single-date-static-list"
    assert payload["pit_coverage"] == pit_coverage()
    expected_n = len(members_on("2024-12-31", strict=True))
    assert payload["member_counts"] == {"2024-12-31": expected_n}
    assert payload["n_requested"] == 5
    assert payload["n_validated"] == 5
    assert payload["universe_excluded"] == []
    assert payload["symbols"] == 5


def test_run_backtest_nonmember_fails_loud():
    from alpha_engine import spark_bridge

    kw = {**_BT_KWARGS,
          "universe_pit": "AAPL,ENRNQ,ZZZNOPE@2001-06-01"}
    with pytest.raises(ValueError, match="not PIT members") as exc:
        spark_bridge.run_backtest(**kw)
    # ENRNQ was a member in 2001: only the never-member is named
    assert "ZZZNOPE" in str(exc.value)
    assert "ENRNQ" not in str(exc.value)


def test_run_backtest_uncovered_date_fails_loud():
    from alpha_engine import spark_bridge

    kw = {**_BT_KWARGS, "universe_pit": "AAPL,MSFT,JPM@1990-01-01"}
    with pytest.raises(ValueError, match="PIT unavailable"):
        spark_bridge.run_backtest(**kw)


def test_run_backtest_no_date_unvalidated():
    kw = dict(_BT_KWARGS, universe_pit="AAPL,MSFT,JPM,XOM,NVDA")
    payload = _call_tool("run_backtest", kw)
    assert payload["universe_as_of"] is None
    assert payload["universe_basis"] == "caller-list-unvalidated"
    assert payload["member_counts"] == {}
    assert payload["n_validated"] is None
    assert payload["universe_excluded"] is None
    assert payload["symbols"] == 5


def test_run_backtest_tail_provisional_stamps():
    from alpha_engine.universe import pit_coverage_detail

    detail = pit_coverage_detail()
    kw = dict(_BT_KWARGS, universe_pit="AAPL,MSFT,JPM@2026-11-06")
    payload = _call_tool("run_backtest", kw)
    assert payload["universe_basis"] == "sp500-pit"
    assert payload["pit_observed_end"] == detail["pit_observed_end"]
    assert payload["pit_extended_to"] == detail["pit_extended_to"]
    assert payload["pit_tail_provisional"] is True
    assert payload["member_counts"] == {
        "2026-11-06": payload["member_counts"]["2026-11-06"]}
    assert payload["n_validated"] == 3
