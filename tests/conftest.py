import ipaddress
import os
import socket
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


# --- offline guard -----------------------------------------------------------
# Tests not marked ``network`` must never reach the internet (a P2 incident:
# an unmarked test fetched Yahoo/Wikipedia data into data/). In-process:
# connect() to any non-loopback inet address and DNS lookups of non-local
# names raise. Subprocesses (daemon, CLI, dbt) inherit an unreachable proxy
# so requests/httpx/urllib fail fast instead of fetching. AF_UNIX and
# loopback are always allowed.

class NetworkBlocked(RuntimeError):
    pass


_LOCAL_NAMES = {"localhost", "localhost.localdomain", "ip6-localhost", ""}
_real_connect = socket.socket.connect
_real_connect_ex = socket.socket.connect_ex
_real_getaddrinfo = socket.getaddrinfo


def _is_local(host) -> bool:
    if host is None:
        return True
    if isinstance(host, bytes):
        host = host.decode()
    host = str(host).strip("[]").lower()
    if host in _LOCAL_NAMES:
        return True
    try:
        ip = ipaddress.ip_address(host.split("%")[0])
    except ValueError:
        return False
    return ip.is_loopback or ip.is_unspecified


#: attempts of the running test (a fetch whose error the code under test
#: swallows must still fail the test, at teardown)
_BLOCKED: list[str] = []


def _block(what: str):
    _BLOCKED.append(what)
    return NetworkBlocked(f"{what} blocked: mark the test with "
                          "@pytest.mark.network")


def _check_addr(sock, address):
    if sock.family in (socket.AF_INET, socket.AF_INET6) and isinstance(
            address, tuple) and not _is_local(address[0]):
        raise _block(f"outbound connection to {address[0]!r}")


def _guarded_connect(self, address):
    _check_addr(self, address)
    return _real_connect(self, address)


def _guarded_connect_ex(self, address):
    _check_addr(self, address)
    return _real_connect_ex(self, address)


def _guarded_getaddrinfo(host, *args, **kwargs):
    if not _is_local(host):
        raise _block(f"DNS lookup of {host!r}")
    return _real_getaddrinfo(host, *args, **kwargs)


_PROXY_ENV = {
    "HTTP_PROXY": "http://127.0.0.1:9", "HTTPS_PROXY": "http://127.0.0.1:9",
    "http_proxy": "http://127.0.0.1:9", "https_proxy": "http://127.0.0.1:9",
    "ALL_PROXY": "http://127.0.0.1:9",
    "NO_PROXY": "localhost,127.0.0.1,::1", "no_proxy": "localhost,127.0.0.1,::1",
}


_GUARD_SITE = Path(__file__).resolve().parent / "_netguard"


def pytest_addoption(parser):
    parser.addoption("--network", action="store_true", default=False,
                     help="run tests marked `network` (off by default)")


def pytest_collection_modifyitems(config, items):
    """`network` tests are opt-in: a bare `pytest` (no -m) used to run
    them and they fetched into the live data/ (P2 incident)."""
    if config.getoption("--network") or "network" in (
            config.getoption("-m") or "").replace("not network", ""):
        return
    skip = pytest.mark.skip(reason="network test: pass --network or "
                                   "-m network to run it")
    for item in items:
        if item.get_closest_marker("network"):
            item.add_marker(skip)


@pytest.fixture(autouse=True)
def _offline_guard(request, monkeypatch, tmp_path_factory):
    if request.node.get_closest_marker("network"):
        yield
        return
    monkeypatch.setattr(socket.socket, "connect", _guarded_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", _guarded_connect_ex)
    monkeypatch.setattr(socket, "getaddrinfo", _guarded_getaddrinfo)
    for k, v in _PROXY_ENV.items():
        monkeypatch.setenv(k, v)
    # Python subprocesses load tests/_netguard/sitecustomize.py
    log = tmp_path_factory.getbasetemp() / "netguard.log"
    log.unlink(missing_ok=True)
    monkeypatch.setenv("ALPHA_ENGINE_NETGUARD", "1")
    monkeypatch.setenv("ALPHA_ENGINE_NETGUARD_LOG", str(log))
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(
        p for p in (str(_GUARD_SITE), os.environ.get("PYTHONPATH", "")) if p))
    _BLOCKED.clear()
    yield
    if log.exists():
        _BLOCKED.extend(log.read_text().splitlines())
        log.unlink(missing_ok=True)
    if _BLOCKED:
        hits = sorted(set(_BLOCKED))
        _BLOCKED.clear()
        pytest.fail(f"test attempted network access (offline guard): {hits}",
                    pytrace=False)

PRICE_COLS = ["ticker", "source", "open", "high", "low", "close", "adj_close",
              "volume", "dividends", "splits"]


def make_synthetic_store(tmp_path: str | Path, n_tickers: int = 5,
                         n_days: int = 400, seed: int = 21) -> pd.DataFrame:
    """Write a tiny parquet store (prices/universe/stats) under tmp_path/data.

    Tickers T000..T00(n-1); T000 gets 20 dropped rows mid-series to create
    a calendar gap. One legacy parquet (T001) omits the `source` column to
    exercise union_by_name + NULL backfill. Returns the wide adj_close matrix.
    """
    tmp_path = Path(tmp_path)
    prices_dir = tmp_path / "data" / "prices"
    meta = tmp_path / "data" / "meta"
    prices_dir.mkdir(parents=True, exist_ok=True)
    meta.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-03", periods=n_days)
    frames = {}
    for i in range(n_tickers):
        tic = f"T{i:03d}"
        idx = dates
        if i == 0:  # trading gap: drop 20 sessions mid-series
            idx = dates.delete(np.arange(150, 170))
        rets = rng.normal(0.0005, 0.012, size=len(idx))
        adj = 100 * np.exp(np.cumsum(rets))
        df = pd.DataFrame({
            "ticker": tic, "source": "yahoo",
            "open": adj * 0.999, "high": adj * 1.01, "low": adj * 0.99,
            "close": adj, "adj_close": adj, "volume": 1_000_000.0,
            "dividends": 0.0, "splits": 0.0,
        }, index=idx)
        df.index.name = "date"
        if i == 1:  # legacy file without `source`
            df = df.drop(columns=["source"])
        df.to_parquet(prices_dir / f"{tic}.parquet")
        frames[tic] = pd.Series(adj, index=idx)

    uni = pd.DataFrame({
        "ticker": [f"T{i:03d}" for i in range(n_tickers)],
        "name": [f"Company {i}" for i in range(n_tickers)],
        "gics_sector": ["Technology"] * n_tickers,
        "headquarters_location": ["US"] * n_tickers,
        "date_added": ["2020-01-01"] * n_tickers,
        "cik": [100000 + i for i in range(n_tickers)],
        "founded": ["2000"] * n_tickers,
        "universe": ["sp500"] * n_tickers,
    })
    uni.to_parquet(meta / "universe.parquet", index=False)
    stats = pd.DataFrame({
        "ticker": [f"T{i:03d}" for i in range(n_tickers)],
        "last_price": [100.0 + i for i in range(n_tickers)],
        "avg_dollar_volume": [5e7 + i for i in range(n_tickers)],
    })
    stats.to_parquet(meta / "ticker_stats.parquet", index=False)

    # --- factor sources (vendor shapes) ---
    fdir = tmp_path / "data" / "factors"
    fdir.mkdir(parents=True, exist_ok=True)
    fdates = pd.bdate_range("2022-01-03", periods=n_days)
    ff = pd.DataFrame({
        "date": fdates,
        "mkt_rf": 0.05 + rng.normal(0, 0.4, n_days),
        "smb": rng.normal(0, 0.2, n_days),
        "hml": rng.normal(0, 0.2, n_days),
        "rmw": rng.normal(0, 0.15, n_days),
        "cma": rng.normal(0, 0.15, n_days),
        "rf": 0.012,
        "mom": rng.normal(0, 0.3, n_days),
        "st_rev": rng.normal(0, 0.25, n_days),
        "lt_rev": rng.normal(0, 0.2, n_days),
    })
    ff.to_parquet(fdir / "ff_factors_daily.parquet", index=False)
    thematic = pd.DataFrame({
        "date": fdates,
        "ai_theme": rng.normal(0, 0.4, n_days),
        "ai_infra": rng.normal(0, 0.3, n_days),
        "oil_px": rng.normal(0, 0.35, n_days),
        "oil_eq": rng.normal(0, 0.25, n_days),
        "ai_theme_n": 7,
        "ai_infra_n": 1,
        "oil_px_n": 3,
        "oil_eq_n": 1,
    })
    thematic.to_parquet(fdir / "thematic_factors_daily.parquet", index=False)
    ust = pd.DataFrame({"date": fdates})
    for c in ("y_1m", "y_2m", "y_3m", "y_4m", "y_6m", "y_1y", "y_2y", "y_3y",
               "y_5y", "y_7y", "y_10y", "y_20y", "y_30y"):
        ust[c] = 0.5 + rng.uniform(0, 3, n_days)
    ust.to_parquet(fdir / "ust_yields_daily.parquet", index=False)
    pd.DataFrame(columns=["series", "date", "value"]).astype(
        {"series": "str", "date": "datetime64[ns]", "value": "float64"}
    ).to_parquet(fdir / "fred_series.parquet", index=False)
    months = pd.date_range("2021-12-31", periods=20, freq="ME")
    aqr = pd.DataFrame({
        "factor_id": ["qmj_us"] * 12 + ["bab_us"] * 12,
        "date": list(months[:12]) + list(months[:12]),
        "ret": rng.normal(0.005, 0.02, 24),
    })
    aqr.to_parquet(fdir / "aqr_factors_monthly.parquet", index=False)
    jkp = pd.DataFrame({
        "location": ["usa"] * 26,
        "name": ["be_me"] * 13 + ["mom_12_2"] * 13,
        "freq": ["monthly"] * 26,
        "weighting": ["vw"] * 26,
        # duplicate (name, date) rows with different n_factors: staging must
        # keep the LARGEST n_factors row per (name, date)
        "n_factors": [1, 3] + [3] * 11 + [3] * 13,
        "date": (list(months[:1]) * 2 + list(months[1:12])
                 + list(months[:12]) + [months[11]]),
        "ret": rng.normal(0.004, 0.02, 26),
    })
    jkp.loc[0, "ret"] = -0.99   # small-n_factors dup row (must be dropped)
    jkp.loc[1, "ret"] = 0.05    # max-n_factors row (must survive)
    jkp.to_parquet(fdir / "jkp_factors_monthly.parquet", index=False)

    # --- extension-layer sources (ext/, fundamentals/, meta/) ---
    xdir = tmp_path / "data" / "ext"
    fund = tmp_path / "data" / "fundamentals"
    for d in (xdir, fund):
        d.mkdir(parents=True, exist_ok=True)
    gq = pd.DataFrame({
        "date": fdates,
        "factor_id": "gq_r_mkt_r_f",
        "ret": rng.normal(0.004, 0.01, n_days),
        "frequency": "daily",
    })
    gq.to_parquet(xdir / "globalq_factors.parquet", index=False)
    pd.DataFrame(columns=["series", "date", "value"]).astype(
        {"series": "str", "date": "datetime64[ns]", "value": "float64"}
    ).to_parquet(xdir / "cboe_vol_indices.parquet", index=False)
    pd.DataFrame(columns=["series", "date", "value"]).astype(
        {"series": "str", "date": "datetime64[ns]", "value": "float64"}
    ).to_parquet(xdir / "macro_sentiment.parquet", index=False)
    pd.DataFrame(columns=["meeting_date", "doc_type", "url"]).to_parquet(
        xdir / "fomc_calendar.parquet", index=False)
    ind_cols = {f"ind49_{i:02d}": rng.normal(0, 0.01, n_days)
                for i in range(1, 50)}
    pd.DataFrame({"date": fdates, **ind_cols}).to_parquet(
        xdir / "french_industries_daily.parquet", index=False)
    pd.DataFrame(columns=["ticker", "settlement_date",
                          "short_interest_shares"]).to_parquet(
        xdir / "finra_short_interest.parquet", index=False)
    pd.DataFrame(columns=["market_and_exchange_names",
                          "cftc_contract_market_code", "open_interest_all",
                          "noncomm_positions_long_all",
                          "noncomm_positions_short_all",
                          "comm_positions_long_all",
                          "comm_positions_short_all",
                          "report_date"]).to_parquet(
        xdir / "cftc_cot.parquet", index=False)
    pd.DataFrame(columns=["ticker", "month", "views"]).astype(
        {"ticker": "str", "month": "datetime64[ns]", "views": "int64"}
    ).to_parquet(xdir / "pageviews_monthly.parquet", index=False)
    pd.DataFrame(columns=[
        "ticker", "earnings_date", "eps_estimate", "reported_eps",
        "surprise_pct"]).to_parquet(
        xdir / "earnings_dates.parquet", index=False)
    pd.DataFrame(columns=["snapshot_date", "ticker"]).astype(
        {"snapshot_date": "datetime64[ns]", "ticker": "str"}).to_parquet(
        meta / "sp500_membership_pit.parquet", index=False)
    pd.DataFrame(columns=["ticker", "start", "end"]).astype(
        {"ticker": "str", "start": "datetime64[ns]",
         "end": "datetime64[ns]"}).to_parquet(
        meta / "sp500_membership_intervals.parquet", index=False)
    cf_cols = ["ticker", "cik", "entity", "taxonomy", "tag", "end", "start",
               "val", "accn", "fy", "fp", "form", "filed"]
    cf = pd.DataFrame([{**{c: None for c in cf_cols},
                        "ticker": "T000", "taxonomy": "us-gaap",
                        "tag": "Assets", "end": "2022-12-31", "val": 100.0}])
    cf.to_parquet(fund / "companyfacts.parquet", index=False)
    pd.DataFrame(columns=[
        "ticker", "insider_name", "is_director", "is_officer",
        "officer_title", "security_title", "transaction_date",
        "acquired_disposed", "shares", "price", "direct_or_indirect",
        "period_of_report"]).to_parquet(
        fund / "form4_transactions.parquet", index=False)
    pd.DataFrame(columns=[
        "institution_cik", "institution_name", "period_of_report",
        "cusip", "name_of_issuer", "shares", "value_usd"]).to_parquet(
        fund / "thirteenf_holdings.parquet", index=False)

    # LSE extension-layer fixtures (one row each; views project the contract)
    lse = tmp_path / "data" / "lse"
    lse.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{
        "ticker": "T000", "date": pd.Timestamp("2024-01-02"),
        "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5,
        "volume": 1000.0}]).to_parquet(lse / "stocks_daily.parquet",
                                       index=False)
    pd.DataFrame([{
        "symbol": "US10Y", "date": pd.Timestamp("2024-01-02"),
        "value": 4.2}]).to_parquet(lse / "yields_daily.parquet",
                                   index=False)
    pd.DataFrame([{
        "symbol": "T000", "report_type": "income", "period": "FY",
        "fiscal_year": "2024", "date": pd.Timestamp("2024-09-28"),
        "metric": "revenue", "val": 100.0}]).to_parquet(
        lse / "fundamentals_reports.parquet", index=False)
    pd.DataFrame([{
        "symbol": "T000", "transaction_date": pd.Timestamp("2024-01-02"),
        "form_type": "4", "reporting_name": "DOE JANE",
        "securities_transacted": 100.0, "price": 10.0}]).to_parquet(
        lse / "insider_trades.parquet", index=False)

    # benchmark with a verbatim ticker (dash must survive staging)
    bdir = tmp_path / "data" / "benchmarks"
    bdir.mkdir(parents=True, exist_ok=True)
    bdf = pd.DataFrame({
        "ticker": "DX-Y.NYB", "source": "yahoo",
        "open": 100.0, "high": 101.0, "low": 99.0,
        "close": 100.5, "adj_close": 100.5, "volume": 0.0,
        "dividends": 0.0, "splits": 0.0,
    }, index=fdates)
    bdf.index.name = "date"
    bdf.to_parquet(bdir / "DX-Y.NYB.parquet")

    return pd.DataFrame(frames)


def synthetic_cfg(tmp_path: str | Path) -> dict:
    return {"data_dir": str(Path(tmp_path) / "data"),
            "datasets_dir": "datasets",
            "dbt": {"project_dir": "dbt_alpha"}}


@pytest.fixture
def synthetic_store(tmp_path):
    wide = make_synthetic_store(tmp_path)
    return tmp_path, synthetic_cfg(tmp_path), wide
