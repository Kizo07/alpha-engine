import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alpha_engine.factors_thematic import (
    UNIVERSE_COLUMNS,
    construct_single_excess,
    construct_theme_basket,
    load_universe,
    thematic_weights,
)

REAL_UNIVERSE = ROOT / "data" / "factors" / "etf_universe.csv"


@pytest.fixture
def universe():
    """Small synthetic universe mirroring the real file's schema."""
    rows = [
        # ticker, bucket, inception, inclusion_start, first_return
        ("ROBO", "theme", "2013-10-21", "2013-10-22", "2013-10-23"),
        ("BOTZ", "theme", "2016-09-12", "2016-09-13", "2016-09-14"),
        ("SOXX", "infra", "2001-07-12", "2001-07-13", "2001-07-16"),
        ("SMH", "infra", "2000-06-02", "2000-06-05", "2000-06-06"),
        ("USO", "oil_px", "2006-04-07", "2006-04-10", "2006-04-11"),
        ("XLE", "oil_eq", "1998-12-21", "1998-12-22", "1998-12-23"),
        ("XOP", "oil_eq", "2006-06-21", "2006-06-22", "2006-06-23"),
        ("AIEQ", "excluded", "2017-10-17", "2017-10-18", "2017-10-19"),
    ]
    uni = pd.DataFrame(rows, columns=["ticker", "bucket", "inception_date",
                                      "inclusion_start_date",
                                      "first_return_date"])
    for col in ("inception_date", "inclusion_start_date", "first_return_date"):
        uni[col] = pd.to_datetime(uni[col])
    return uni.set_index("ticker").sort_index()


@pytest.fixture
def panel():
    """6 bdays of returns/AUM for the synthetic universe members."""
    idx = pd.bdate_range("2024-01-01", periods=6)
    cols = ["ROBO", "BOTZ", "SOXX", "SMH", "USO", "XLE", "XOP", "AIEQ"]
    rng = np.random.default_rng(5)
    rets = pd.DataFrame(rng.normal(0.0005, 0.01, (6, 8)),
                        index=idx, columns=cols)
    aum = pd.DataFrame({"ROBO": 100.0, "BOTZ": 300.0, "SOXX": 5000.0,
                        "SMH": 4000.0, "USO": 2000.0, "XLE": 6000.0,
                        "XOP": 1500.0, "AIEQ": 999.0},
                       index=idx)
    rf = pd.Series(0.0001, index=idx)
    return idx, rets, aum, rf


# ---------------------------------------------------------------- universe


def test_load_universe_real_file():
    uni = load_universe(REAL_UNIVERSE)
    assert list(uni.columns) == UNIVERSE_COLUMNS[1:]
    assert len(uni) == 14
    assert uni.index.is_unique and uni.index.is_monotonic_increasing
    # spec buckets and members
    assert set(uni.loc[uni.bucket == "theme"].index) == {
        "BOTZ", "IRBO", "ROBO", "AIQ", "THNQ", "WTAI", "ARKQ"}
    assert set(uni.loc[uni.bucket == "infra"].index) == {"SOXX", "SMH"}
    assert set(uni.loc[uni.bucket == "oil_px"].index) == {"USO", "BNO", "DBO"}
    assert set(uni.loc[uni.bucket == "oil_eq"].index) == {"XLE", "XOP"}
    assert not (uni.bucket == "excluded").any()
    # date sanity, verifiable against yfinance first bars
    fr = uni["first_return_date"]
    assert (fr >= uni["inception_date"]).all()
    assert (fr > uni["inclusion_start_date"] - pd.Timedelta(days=1)).all()
    assert fr.min() == fr["XLE"]  # 1998-12-23, oldest constituent


def test_load_universe_validation(tmp_path):
    bad = pd.DataFrame([("ZZZ", "nope", "2020-01-01", "2020-01-01",
                         "2020-01-02")], columns=UNIVERSE_COLUMNS)
    p = tmp_path / "u.csv"
    bad.to_csv(p, index=False)
    with pytest.raises(ValueError):
        load_universe(p)
    bad.iloc[0, 1] = "theme"
    bad.iloc[0, 4] = "2019-01-01"  # first_return before inception
    bad.to_csv(p, index=False)
    with pytest.raises(ValueError):
        load_universe(p)


# ---------------------------------------------------------------- weights


def test_weights_sum_to_one(panel, universe):
    _, _, aum, _ = panel
    theme = ["ROBO", "BOTZ"]
    w = thematic_weights(aum[theme], universe)
    # rows 1..5 have lagged AUM for both ETFs -> sum exactly 1
    assert np.allclose(w.iloc[1:].sum(axis=1), 1.0)
    assert w.notna().all(axis=1).iloc[1:].all()
    # row 0: no lagged AUM exists yet -> all NaN (never fake weights)
    assert w.iloc[0].isna().all()
    # ratio mirrors lagged AUM: ROBO 100 vs BOTZ 300 -> 0.25 / 0.75
    assert np.allclose(w["ROBO"].iloc[1:], 0.25)
    assert np.allclose(w["BOTZ"].iloc[1:], 0.75)


def test_weights_no_lookahead(panel, universe):
    """Weights at t depend only on AUM through t-1."""
    idx, _, aum, _ = panel
    theme = ["ROBO", "BOTZ"]
    w0 = thematic_weights(aum[theme], universe)
    aum2 = aum[theme].copy()
    aum2.iloc[3] = [999.0, 1.0]  # shock AUM on day 3
    w1 = thematic_weights(aum2, universe)
    assert w1.iloc[:4].equals(w0.iloc[:4])     # day-3 weights unaffected
    # day-4 weights absorb the shock, day-3 weights do not
    assert w1["ROBO"].iloc[3] == w0["ROBO"].iloc[3]
    assert abs(w1["ROBO"].iloc[4] - 999.0 / 1000.0) < 1e-12


def test_weights_drop_missing_aum(panel, universe):
    idx, _, aum, _ = panel
    # BOTZ AUM never observed -> dropped; ROBO carries all weight from day 1
    aum2 = aum[["ROBO", "BOTZ"]].copy()
    aum2["BOTZ"] = np.nan
    w = thematic_weights(aum2, universe)
    assert np.allclose(w["ROBO"].iloc[1:], 1.0)
    assert w["BOTZ"].isna().all()
    # stale AUM ffills indefinitely once observed (reference behavior):
    # BOTZ observed only on day 0 -> weights stay 0.25/0.75 forever after
    aum3 = aum[["ROBO", "BOTZ"]].copy()
    aum3.iloc[1:, 1] = np.nan
    w3 = thematic_weights(aum3, universe)
    assert np.allclose(w3.iloc[1:].sum(axis=1), 1.0)
    assert np.allclose(w3["ROBO"].iloc[1:], 0.25)


# ---------------------------------------------------------------- basket


def test_theme_basket_matches_hand_math(panel, universe):
    idx, rets, aum, rf = panel
    out = construct_theme_basket(rets, aum, rf, universe, bucket="theme")
    assert list(out.columns) == ["factor", "n_active"]
    # hand math for day t: w from lagged AUM (0.25 ROBO / 0.75 BOTZ)
    for t in range(1, 6):
        w = {"ROBO": 0.25, "BOTZ": 0.75}
        expect = sum(w[c] * (rets[c].iloc[t] - rf.iloc[t]) for c in w)
        assert abs(out["factor"].iloc[t] - expect) < 1e-12
        assert out["n_active"].iloc[t] == 2
    # day 0: no lagged AUM for anyone -> NaN, never 0.0
    assert np.isnan(out["factor"].iloc[0])
    assert out["n_active"].iloc[0] == 0


def test_theme_basket_nan_before_inception(universe):
    """ROBO enters 2013-10-23, BOTZ 2016-09-14: factor NaN before, one
    constituent in between, two after."""
    idx = pd.bdate_range("2013-10-21", periods=4)  # Mon..Thu of ROBO week
    rets = pd.DataFrame(0.01, index=idx, columns=["ROBO", "BOTZ"])
    aum = pd.DataFrame({"ROBO": 100.0, "BOTZ": 300.0}, index=idx)
    rf = pd.Series(0.0, index=idx)
    out = construct_theme_basket(rets, aum, rf, universe, bucket="theme")
    # first two dates precede ROBO's first_return_date (2013-10-23)
    assert out["factor"].iloc[:2].isna().all()
    assert (out["n_active"].iloc[:2] == 0).all()
    # 2013-10-23: ROBO's first return date, but t-1 (2013-10-22) is
    # pre-inception so no lagged AUM exists yet -> still NaN (point-in-time:
    # an ETF cannot be weighted on its very first return day)
    assert out["n_active"].iloc[2] == 0
    assert np.isnan(out["factor"].iloc[2])
    # 2013-10-24: lagged AUM from the first active day -> ROBO alone, w=1
    assert out["n_active"].iloc[3] == 1
    assert abs(out["factor"].iloc[3] - 0.01) < 1e-12  # rf = 0


def test_theme_basket_all_returns_missing_is_nan(panel, universe):
    """min_count semantics: all active constituents' returns NaN -> NaN."""
    idx, rets, aum, rf = panel
    rets2 = rets.copy()
    rets2.loc[rets2.index[4], ["ROBO", "BOTZ"]] = np.nan
    out = construct_theme_basket(rets2, aum, rf, universe, bucket="theme")
    assert np.isnan(out["factor"].iloc[4])
    assert out["n_active"].iloc[4] == 2  # weights existed; returns missing
    # neighbors unaffected
    assert not np.isnan(out["factor"].iloc[3])
    assert not np.isnan(out["factor"].iloc[5])


def test_theme_basket_excludes_other_buckets(panel, universe):
    idx, rets, aum, rf = panel
    out = construct_theme_basket(rets, aum, rf, universe, bucket="theme")
    # perturbing non-theme returns must not move the theme factor
    rets2 = rets.copy()
    rets2[["SOXX", "SMH", "USO", "XLE", "XOP", "AIEQ"]] += 1.0
    out2 = construct_theme_basket(rets2, aum, rf, universe, bucket="theme")
    pd.testing.assert_frame_equal(out, out2)


# ---------------------------------------------------------- single excess


def test_single_excess_math(panel, universe):
    idx, rets, _, rf = panel
    f = construct_single_excess(rets, rf, universe, "SOXX")
    pd.testing.assert_series_equal(f, rets["SOXX"] - rf, check_names=False)
    f2 = construct_single_excess(rets, rf, universe, "XLE")
    pd.testing.assert_series_equal(f2, rets["XLE"] - rf, check_names=False)


def test_single_excess_alt_fallback_and_inception(universe):
    """Primary starts late -> alt fills the gap; before both, NaN."""
    idx = pd.bdate_range("2024-01-01", periods=4)
    rets = pd.DataFrame({"SOXX": [np.nan, np.nan, 0.02, 0.03],
                         "SMH": [0.01, 0.011, 0.012, 0.013],
                         "XLE": [0.005] * 4,
                         "XOP": [0.004] * 4}, index=idx)
    # force SOXX to be inactive for the first two dates via universe mask
    uni = universe.copy()
    uni.loc["SOXX", "first_return_date"] = pd.Timestamp("2024-01-03")
    rf = pd.Series(0.0001, index=idx)
    f = construct_single_excess(rets, rf, uni, "SOXX", alt="SMH")
    assert not np.isnan(f.iloc[0])  # SMH covers day 0
    assert abs(f.iloc[0] - (0.01 - 0.0001)) < 1e-12
    assert abs(f.iloc[1] - (0.011 - 0.0001)) < 1e-12
    # from SOXX's first_return_date the primary takes over
    assert abs(f.iloc[2] - (0.02 - 0.0001)) < 1e-12
    assert abs(f.iloc[3] - (0.03 - 0.0001)) < 1e-12


def test_single_excess_nan_before_any_return(universe):
    idx = pd.bdate_range("2024-01-01", periods=3)
    rets = pd.DataFrame({"XLE": [np.nan, 0.01, 0.02],
                         "XOP": [np.nan, np.nan, 0.03]}, index=idx)
    rf = pd.Series(0.0, index=idx)
    f = construct_single_excess(rets, rf, universe, "XLE", alt="XOP")
    assert np.isnan(f.iloc[0])  # neither has a return; NaN, never 0.0
    assert abs(f.iloc[1] - 0.01) < 1e-12
    assert abs(f.iloc[2] - 0.02) < 1e-12  # primary wins on overlap
    with pytest.raises(KeyError):
        construct_single_excess(rets, rf, universe, "NOPE")


def test_single_excess_never_uses_data_before_first_return(universe):
    idx = pd.bdate_range("2024-01-01", periods=3)
    rets = pd.DataFrame({"SOXX": [0.9, 0.02, 0.03],
                         "SMH": [0.05, 0.9, 0.013]}, index=idx)
    uni = universe.copy()
    uni.loc["SOXX", "first_return_date"] = pd.Timestamp("2024-01-02")
    rf = pd.Series(0.0, index=idx)
    f = construct_single_excess(rets, rf, uni, "SOXX", alt="SMH")
    # day 0 pre-inception SOXX value (0.9) must be masked out; SMH fills
    assert abs(f.iloc[0] - 0.05) < 1e-12  # SMH's value, not SOXX's 0.9
    assert abs(f.iloc[1] - 0.02) < 1e-12
