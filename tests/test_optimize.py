"""Optimizer input validation: bad price rows (zero adj_close blocks
from a vendor dividend glitch) must fail fast naming the tickers —
never as an inscrutable cvxpy "NaN or Inf" traceback."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alpha_engine.optimize import optimize_mvo  # noqa: E402


def _prices(n=200, bad_leader=30):
    idx = pd.bdate_range("2020-01-01", periods=n)
    good = 100.0 + np.arange(n) * 0.05 + np.sin(np.arange(n)) * 0.5
    bad = np.concatenate(
        [np.zeros(bad_leader),
         np.linspace(10.0, 20.0, n - bad_leader)])
    return pd.DataFrame({"AAA": good, "BBB": bad}, index=idx)


def test_mvo_rejects_nonfinite_inputs_naming_tickers():
    with pytest.raises(ValueError) as ei:
        optimize_mvo(_prices())
    assert "BBB" in str(ei.value)
    assert "NaN or Inf" not in str(ei.value)


def test_mvo_rejects_empty_history_set():
    idx = pd.bdate_range("2020-01-01", periods=50)
    prices = pd.DataFrame({"AAA": np.linspace(10.0, 12.0, 50)},
                          index=idx)
    with pytest.raises(ValueError, match="enough history"):
        optimize_mvo(prices)


def test_mvo_clean_data_weights_sum_to_one():
    idx = pd.bdate_range("2020-01-01", periods=200)
    prices = pd.DataFrame({
        "AAA": 100.0 + np.arange(200) * 0.05 + np.sin(np.arange(200)),
        "CCC": 50.0 + np.arange(200) * 0.02 + np.cos(np.arange(200)),
    }, index=idx)
    res = optimize_mvo(prices)
    assert sum(res["weights"].values()) == pytest.approx(1.0, abs=1e-2)
