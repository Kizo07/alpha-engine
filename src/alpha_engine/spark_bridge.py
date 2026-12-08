"""spark-mcp §15.2 provider bridge.

Real-computation backends for the three tools spark-mcp delegates to
alpha_engine: ``run_backtest``, ``causal_test`` and ``risk_decompose``.
Each function accepts the plain-dict kwargs spark-mcp sends
(``spec.model_dump(mode="json")``) and returns a JSON-serializable dict
carrying ``"simulated": False`` and ``"provider": "alpha_engine"``.
Contract violations raise ``ValueError`` with a clear message.

PIT honesty: no price/factor row after the requested evaluation end date
is ever read; signals are strictly causal (trailing windows only) and
forward-return labels use only days strictly after the signal day, still
inside the evaluation window. `run_backtest` additionally validates a
caller list carrying `@YYYY-MM-DD` against point-in-time membership on
that single date (strict, fail-loud) and stamps the basis; see
`_spark_universe_stamps`.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy import stats

from .attribution import factor_attribution
from .catalog import _connect_ro, adj_close_matrix, get_factor_history
from .config import resolve_config

PROVIDER = "alpha_engine"
_TRADING_DAYS = 252
_SIGNAL_TYPES = ("momentum", "reversal")

# factor_model token -> marts.factors_daily factor_ids (daily frequency)
_FACTOR_ALIASES: dict[str, list[str]] = {
    "ff3": ["ff_mkt_rf", "ff_smb", "ff_hml"],
    "ff5": ["ff_mkt_rf", "ff_smb", "ff_hml", "ff_rmw", "ff_cma"],
    "carhart": ["ff_mkt_rf", "ff_smb", "ff_hml", "ff_mom"],
    "momentum": ["ff_mom"],
    "mom": ["ff_mom"],
}


def _trailing_window_start(cfg: dict) -> str:
    """Start of the trailing ~3-year default window: counted back from
    the snapshot's data end (AsOf), never from the wall clock (F18)."""
    from .store import as_of_today
    today = pd.Timestamp(as_of_today(cfg))
    return (today - pd.Timedelta(days=int(3 * 365.25) + 14)
            ).strftime("%Y-%m-%d")


def _sharpe(r: pd.Series) -> float:
    """Annualized Sharpe (mean/std(ddof=1) * sqrt(252)); 0.0 when degenerate."""
    r = pd.Series(r).dropna()
    if len(r) < 2:
        return 0.0
    sd = float(r.std(ddof=1))
    if not np.isfinite(sd) or sd <= 0.0:
        return 0.0
    return float(r.mean() / sd * np.sqrt(_TRADING_DAYS))


def _parse_universe_pit(universe_pit: str) -> tuple[list[str], str | None]:
    """Split 'SYM1,SYM2[,…]@YYYY-MM-DD' into (tickers, as_of|None)."""
    head, _, as_of = (universe_pit or "").partition("@")
    ticks = [s.strip().upper() for s in head.split(",") if s.strip()]
    if not ticks:
        raise ValueError(
            f"universe_pit '{universe_pit}' names no symbols; want "
            "'SYM1,SYM2[,…]@YYYY-MM-DD'.")
    if as_of:
        try:
            pd.Timestamp(as_of)
        except ValueError as e:
            raise ValueError(
                f"universe_pit as-of date '{as_of}' is not YYYY-MM-DD.") from e
    return ticks, as_of or None


def _spark_universe_stamps(ticks: list[str], as_of: str | None,
                           cfg: dict | None = None) -> dict:
    """Validate a caller list against PIT membership on `as_of` (strict).

    With an `@date`, every requested ticker must be a member on that
    date (`members_on(..., strict=True)`): an uncovered date propagates
    the strict ``ValueError`` (date + coverage + build hint) and any
    non-member raises ``ValueError`` naming only the excluded tickers.
    The caller's list is never silently expanded or shrunk — the run
    either proceeds on exactly that list with the stamps below, or it
    does not run. Validation is single-date by contract: a list valid
    on `as_of` may still hold names that leave mid-window, which the
    ``universe_validation`` stamp discloses instead of fixing by
    re-basing the run.

    Without `@date` no membership claim is made: the basis is honestly
    labelled ``caller-list-unvalidated`` and the validation counts are
    null. `member_counts` maps the single validated date to the full
    PIT roster size that day (B.2 vocabulary); `pit_coverage` is the
    queryable intervals range, with the censored-tail ends alongside.
    """
    from .universe import members_on, pit_coverage_detail

    # Counts describe distinct names: duplicate tickers in the caller
    # list must not inflate n_requested/n_validated (the price pivot
    # de-duplicates columns, so the stamp must agree with it).
    uniq = list(dict.fromkeys(ticks))
    n_requested = len(uniq)
    if as_of is None:
        try:
            detail = pit_coverage_detail(cfg)
            coverage: list[str] | None = detail["pit_coverage"]
            observed = detail["pit_observed_end"]
            extended = detail["pit_extended_to"]
        except Exception:
            coverage, observed, extended = None, None, None
        return {
            "universe_basis": "caller-list-unvalidated",
            "universe_validation": "none-no-as-of-date",
            "pit_coverage": coverage,
            "member_counts": {},
            "n_requested": n_requested,
            "n_validated": None,
            "universe_excluded": None,
            "pit_tail_provisional": False,
            "pit_observed_end": observed,
            "pit_extended_to": extended,
        }
    members_df = members_on(as_of, cfg=cfg, strict=True)
    members = set(members_df["ticker"].astype(str))
    excluded = [t for t in uniq if t not in members]
    n_validated = sum(1 for t in uniq if t in members)
    if excluded:
        try:
            detail = pit_coverage_detail(cfg)
            cov = f"{detail['pit_coverage'][0]}..{detail['pit_coverage'][1]}"
        except Exception:
            cov = "see pit_coverage"
        raise ValueError(
            f"universe_pit tickers not PIT members on {as_of}: "
            f"{', '.join(excluded)} (universe_basis=sp500-pit; requested "
            f"{n_requested}, validated {n_validated}; {len(members)} "
            f"members on {as_of}, pit_coverage {cov}). Fix the list or "
            f"the as-of date; spark run_backtest validates the caller "
            f"list on a single date and never silently drops names.")
    if "pit_tail_provisional" in members_df.columns:
        provisional = bool(members_df["pit_tail_provisional"].iloc[0])
        observed = str(members_df["pit_observed_end"].iloc[0])
        extended = str(members_df["pit_extended_to"].iloc[0])
        coverage = pit_coverage_detail(cfg)["pit_coverage"]
    else:
        detail = pit_coverage_detail(cfg)
        coverage = detail["pit_coverage"]
        observed = detail["pit_observed_end"]
        extended = detail["pit_extended_to"]
        provisional = bool(
            detail["pit_tail_provisional"]
            and pd.Timestamp(as_of) > pd.Timestamp(observed))
    return {
        "universe_basis": "sp500-pit",
        "universe_validation": "single-date-static-list",
        "pit_coverage": coverage,
        "member_counts": {as_of: int(len(members))},
        "n_requested": n_requested,
        "n_validated": int(n_validated),
        "universe_excluded": [],
        "pit_tail_provisional": provisional,
        "pit_observed_end": observed,
        "pit_extended_to": extended,
    }


def run_backtest(hypothesis_id: str, signal_ref: str, params: dict,
                 universe_pit: str, dates: dict, costs: dict,
                 splits: dict, seed: int = 0,
                 cfg: dict | None = None) -> dict:
    """Cross-sectional signal backtest on real daily store returns.

    Signal semantics: daily simple returns per symbol; signal[t] = trailing
    `lookback`-day sum of returns ending at t (strictly causal; "reversal"
    negates it); forward[t] = sum of returns over days t+1..t+holding. Per
    day the strategy earns the cross-sectional mean of z-scored signal x
    forward return; IC is the per-day cross-sectional Pearson corr of
    signal and forward. Prices are fetched with a trailing warmup buffer
    of ~`lookback` trading days before is_start so the signal is defined
    from is_start on; nothing after oos_end is read, and the last
    `holding` in-window days have no label (forward is NaN) so they can
    never be signal days.

    Split semantics: from the evaluation grid (store trading days in
    [is_start, oos_end]) the first `purge` days after is_start and the
    last `embargo` days before oos_end are excluded; sr/T cover the
    remaining full window, oos_sr/oos_T the [oos_start, oos_end] part.
    At `holding=1` the final grid day already has no forward label, so
    the effective T reduction is `embargo-1` (purge reduces by exactly
    `purge`). The result also stamps `universe_as_of_outside_window`
    when the validated `@date` lies outside [is_start, oos_end] —
    single-date validation is then disclosed as window-irrelevant
    rather than silently implying window coverage.

    Universe semantics (B.5.4): `universe_pit` is caller-list by contract.
    When it carries `@YYYY-MM-DD`, every ticker is validated against
    point-in-time membership on that single date (`members_on` strict)
    before any price is read: a non-member or an uncovered date raises
    ValueError and no numbers are returned; the list is never silently
    expanded or shrunk. A successful run stamps `universe_basis`,
    `pit_coverage`, `member_counts` (full roster size on the validated
    date), `n_requested`/`n_validated`/`universe_excluded` and the
    censored-tail disclosure beside `universe_as_of`. Without `@date`
    the run is stamped `caller-list-unvalidated` with null validation
    counts. Single-date validation does not make the run time-varying
    survivorship-free: names valid on `as_of` may leave mid-window.

    Daily cost drag = (bps + slippage + borrow) / 1e4 * turnover; the
    strategy is deterministic, so `seed` is accepted (and echoed) but
    unused. Raises ValueError on unknown signal type, <3 resolvable
    symbols or <10 usable trading days.
    """
    p = dict(params or {})
    sig_type = str(p.get("type", "momentum")).strip().lower()
    if sig_type not in _SIGNAL_TYPES:
        raise ValueError(
            f"unknown signal type '{sig_type}'; supported types: "
            f"{', '.join(_SIGNAL_TYPES)}.")
    lookback = int(p.get("lookback", 20))
    holding = int(p.get("holding", 1))
    turnover = float(p.get("turnover", 1.0))
    if lookback < 1 or holding < 1:
        raise ValueError("lookback and holding must be >= 1 trading days.")
    if turnover < 0:
        raise ValueError("turnover must be >= 0.")

    d = dict(dates or {})
    try:
        is_start = pd.Timestamp(d["is_start"])
        oos_start = pd.Timestamp(d["oos_start"])
        oos_end = pd.Timestamp(d["oos_end"])
    except KeyError as e:
        raise ValueError(
            f"dates missing key {e}; want is_start/is_end/oos_start/oos_end."
        ) from e

    c = dict(costs or {})
    daily_cost = (float(c.get("bps", 0.0)) + float(c.get("slippage", 0.0))
                  + float(c.get("borrow", 0.0))) / 1e4 * turnover
    sp = dict(splits or {})
    purge = max(0, int(sp.get("purge", 0)))
    embargo = max(0, int(sp.get("embargo", 0)))

    ticks, as_of = _parse_universe_pit(universe_pit)
    stamps = _spark_universe_stamps(ticks, as_of, cfg=cfg)
    if as_of is not None:
        stamps["universe_as_of_outside_window"] = bool(
            not (is_start <= pd.Timestamp(as_of) <= oos_end))
    else:
        stamps["universe_as_of_outside_window"] = False
    warmup_days = int((lookback + 5) * 1.6) + 10
    fetch_start = (is_start - pd.Timedelta(days=warmup_days)).strftime(
        "%Y-%m-%d")
    prices = adj_close_matrix(ticks, start=fetch_start,
                              end=oos_end.strftime("%Y-%m-%d"), cfg=cfg)
    prices = prices.dropna(axis=1, how="all")
    if prices.shape[1] < 3:
        raise ValueError(
            f"need >= 3 symbols with local data; resolved "
            f"{prices.shape[1]} of {ticks} in the store.")

    rets = prices.pct_change()
    signal = rets.rolling(lookback, min_periods=lookback).sum()
    if sig_type == "reversal":
        signal = -signal
    forward = sum(rets.shift(-k) for k in range(1, holding + 1))

    grid = prices.index[(prices.index >= is_start)
                        & (prices.index <= oos_end)]
    if purge:
        grid = grid[purge:]
    if embargo:
        grid = grid[:-embargo]

    strat: dict[pd.Timestamp, float] = {}
    ics: dict[pd.Timestamp, float] = {}
    for day in grid:
        s = signal.loc[day]
        f = forward.loc[day]
        both = pd.concat([s, f], axis=1).dropna()
        if len(both) < 3:
            continue
        sv = both.iloc[:, 0]
        sd = float(sv.std(ddof=0))
        if not np.isfinite(sd) or sd <= 0.0:
            continue  # no cross-sectional dispersion that day
        z = (sv - float(sv.mean())) / sd
        strat[day] = float((z * both.iloc[:, 1]).mean())
        ics[day] = float(sv.corr(both.iloc[:, 1]))

    gross = pd.Series(strat).sort_index()
    if len(gross) < 10:
        raise ValueError(
            f"fewer than 10 usable trading days ({len(gross)}); widen the "
            "date window or add symbols.")
    net = gross - daily_cost
    oos = net[net.index >= oos_start]

    return {
        "sr": _sharpe(net),
        "T": int(len(net)),
        "skew": float(stats.skew(net.to_numpy(), bias=False)),
        "kurt": float(stats.kurtosis(net.to_numpy(), fisher=False,
                                     bias=False)),
        "gross_sr": _sharpe(gross),
        "cost_drag": _sharpe(gross) - _sharpe(net),
        "ic_mean": float(pd.Series(ics).mean()) if ics else 0.0,
        "ic_series_uri": None,
        "symbols": int(prices.shape[1]),
        "oos_sr": _sharpe(oos),
        "oos_T": int(len(oos)),
        "simulated": False,
        "provider": PROVIDER,
        "hypothesis_id": hypothesis_id,
        "signal_ref": signal_ref,
        "params": {"type": sig_type, "lookback": lookback,
                   "holding": holding, "turnover": turnover},
        "universe_as_of": as_of,
        **stamps,
        "daily_cost": float(daily_cost),
        "window": {"start": str(net.index.min().date()),
                   "end": str(net.index.max().date())},
        "seed": int(seed),
    }


def causal_test(episode_id: str, targets: list[str],
                conditioning: list[str] | None, method: str = "granger",
                lags: dict | None = None,
                cfg: dict | None = None) -> dict:
    """Pairwise Granger-causality F-tests on real daily store returns.

    Daily returns for every target/conditioning symbol over the trailing
    ~3 years available in the store, aligned on complete cases. For each
    ordered pair (A, B), A != B: unrestricted OLS
    B_t ~ const + lags(B) + lags(A) + lags(each conditioning series) vs.
    restricted without the A lags, where the lag set is the integers
    max(1, min_lag)..max_lag inclusive for every regressor block.
    F = ((RSS_r - RSS_u)/q) / (RSS_u/(n - k_u)) with q A-lag terms;
    p = scipy.stats.f.sf(F, q, n - k_u). Degenerate cases (zero variance,
    n <= k_u, RSS_u ~ 0) return p = 1.0 with a "warnings" note.
    """
    method = (method or "granger").lower()
    if method.startswith("pcmci"):
        raise ValueError(
            "pcmci-* not supported by alpha_engine; use method='granger'")
    if method != "granger":
        raise ValueError(
            f"unknown method '{method}'; supported: granger "
            "(pcmci-* not supported by alpha_engine).")

    lg = dict(lags or {})
    min_lag = int(lg.get("min_lag", 0))
    max_lag = int(lg.get("max_lag", 1))
    if min_lag < 0 or max_lag < 1:
        raise ValueError("lags must satisfy min_lag >= 0 and max_lag >= 1.")
    lo, hi = max(1, min_lag), max_lag
    if hi < lo:
        raise ValueError(
            f"lag set is empty: max_lag ({hi}) < max(1, min_lag) ({lo}).")
    lag_set = list(range(lo, hi + 1))
    q = len(lag_set)

    tgt = [str(t).strip().upper() for t in (targets or []) if str(t).strip()]
    cnd = [str(t).strip().upper()
           for t in (conditioning or []) if str(t).strip()]
    warnings: list[str] = []

    cfg = resolve_config(cfg)
    start = _trailing_window_start(cfg)
    prices = adj_close_matrix(sorted(set(tgt + cnd)), start=start, cfg=cfg)
    have = set(prices.columns)
    tgt_r = [t for t in tgt if t in have]
    cnd_r = [t for t in cnd if t in have]
    for t in cnd:
        if t not in have:
            warnings.append(f"conditioning symbol {t} not in store; dropped")
    if len(tgt_r) < 2:
        raise ValueError(
            f"need >= 2 resolvable targets; resolved {tgt_r} of {tgt}.")

    rets = prices.pct_change()[tgt_r + cnd_r].dropna()
    if len(rets) <= hi + q + 2:
        raise ValueError(
            f"not enough aligned return observations ({len(rets)}) for "
            f"max_lag={hi}.")
    window = {"start": str(rets.index.min().date()),
              "end": str(rets.index.max().date()),
              "obs": int(len(rets))}

    arr = {sym: rets[sym].to_numpy(dtype=float) for sym in rets.columns}
    n = len(rets) - hi

    def _lags(sym: str) -> np.ndarray:
        return np.column_stack([arr[sym][hi - l:len(rets) - l]
                                for l in lag_set])

    def _rss(X: np.ndarray, y: np.ndarray) -> float:
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        return float(np.sum((y - X @ beta) ** 2))

    p_values: dict[str, float] = {}
    for a in tgt_r:
        for b in tgt_r:
            if a == b:
                continue
            key = f"{a}->{b}"
            y = arr[b][hi:]
            base = [np.ones(n), _lags(b)] + [_lags(c) for c in cnd_r]
            X_r = np.column_stack(base)
            X_u = np.column_stack(base + [_lags(a)])
            k_u = X_u.shape[1]
            if float(np.std(y)) <= 0.0 or float(np.std(arr[a][hi:])) <= 0.0:
                p_values[key] = 1.0
                warnings.append(f"{key}: zero-variance series; p=1.0")
                continue
            if n <= k_u:
                p_values[key] = 1.0
                warnings.append(
                    f"{key}: n ({n}) <= k_u ({k_u}); p=1.0")
                continue
            rss_u = _rss(X_u, y)
            if rss_u <= 1e-20:
                p_values[key] = 1.0
                warnings.append(f"{key}: degenerate fit (RSS_u~0); p=1.0")
                continue
            rss_r = _rss(X_r, y)
            f_stat = max(((rss_r - rss_u) / q) / (rss_u / (n - k_u)), 0.0)
            p_values[key] = float(stats.f.sf(f_stat, q, n - k_u))

    out = {
        "method": method,
        # Caller-supplied targets/conditioning, never PIT-validated:
        # labelled so the quant-analyst UNIVERSE RULE (scoped to
        # stamped surfaces) discloses rather than rejects them.
        "universe_basis": "caller-list-unvalidated",
        "targets": tgt_r,
        "conditioning": cnd_r,
        "lags": {"min_lag": min_lag, "max_lag": max_lag},
        "p_values": p_values,
        "window": window,
        "simulated": False,
        "provider": PROVIDER,
        "episode_id": episode_id,
        "lag_set": lag_set,
    }
    if warnings:
        out["warnings"] = warnings
    return out


def _parse_book(spec: str) -> dict[str, float]:
    """Parse an inline book: JSON object string '{"AAPL": 0.4, …}' or the
    comma spec 'AAPL:0.4,MSFT:0.3'. Anything else -> ValueError naming
    what was received."""
    s = (spec or "").strip()
    if s.startswith("{"):
        try:
            obj = json.loads(s)
        except json.JSONDecodeError as e:
            raise ValueError(
                f"could not parse book spec as JSON ({e}); received "
                f"{spec!r}.") from e
        if not isinstance(obj, dict) or not obj:
            raise ValueError(
                f"book JSON must be a non-empty object; received {spec!r}.")
        try:
            return {str(k).strip().upper(): float(v)
                    for k, v in obj.items()}
        except (TypeError, ValueError) as e:
            raise ValueError(
                f"book weights must be numeric; received {spec!r}.") from e
    out: dict[str, float] = {}
    ok = bool(s) and all(":" in part for part in s.split(","))
    if ok:
        try:
            for part in s.split(","):
                tick, _, wt = part.rpartition(":")
                out[tick.strip().upper()] = float(wt)
        except ValueError:
            ok = False
    if not ok or not out:
        raise ValueError(
            f"unsupported book spec {spec!r}: pass an inline JSON object "
            "string ('{\"AAPL\": 0.4, \"MSFT\": 0.3}') or a comma spec "
            "('AAPL:0.4,MSFT:0.3'); file paths are not supported.")
    return out


def _resolve_factor_ids(factor_model: str, cfg: dict) -> list[str]:
    """Map a 'ff5+momentum' style string to marts.factors_daily factor_ids.

    Tokens split on '+', matched case-insensitively against aliases
    (ff3/ff5/carhart/momentum/mom) then against daily-frequency factor_ids
    in the factor store. Unknown token -> ValueError listing what's
    available."""
    tokens = [t.strip().lower()
              for t in (factor_model or "").split("+") if t.strip()]
    if not tokens:
        raise ValueError("factor_model names no factors "
                         "(e.g. 'ff5+momentum').")
    con = _connect_ro(cfg)
    if con is None:
        raise ValueError(
            "factor store unavailable; run `alpha-engine factors refresh` "
            "then `alpha-engine build`.")
    try:
        rows = con.execute(
            "SELECT DISTINCT factor_id FROM marts.factors_daily "
            "WHERE frequency = 'daily' ORDER BY 1").fetchall()
    except Exception as e:
        raise ValueError(
            "factor store unavailable (marts not built?); run "
            "`alpha-engine factors refresh` then `alpha-engine build`."
        ) from e
    finally:
        con.close()
    available = sorted(r[0] for r in rows)
    if not available:
        raise ValueError(
            "factor store has no daily factors; run `alpha-engine factors "
            "refresh` then `alpha-engine build`.")
    have = set(available)
    ids: list[str] = []
    for tok in tokens:
        if tok in _FACTOR_ALIASES:
            cand = _FACTOR_ALIASES[tok]
        elif tok in have:
            cand = [tok]
        else:
            raise ValueError(
                f"unknown factor token '{tok}'; available factors: "
                f"{', '.join(available)}; aliases: "
                f"{', '.join(sorted(_FACTOR_ALIASES))}.")
        missing = [f for f in cand if f not in have]
        if missing:
            raise ValueError(
                f"factor token '{tok}' needs {missing}, absent from the "
                f"factor store; available: {', '.join(available)}.")
        ids.extend(f for f in cand if f not in ids)
    return ids


def risk_decompose(book_id: str | None = None,
                   holdings_uri: str | None = None,
                   returns_uri: str | None = None,
                   factor_model: str = "ff5+momentum",
                   cfg: dict | None = None) -> dict:
    """Factor-exposure decomposition of a book via time-series regression.

    Exactly one of book_id/holdings_uri/returns_uri is non-null (enforced:
    more than one raises ValueError); book_id has no registry here and is
    refused. holdings_uri
    / returns_uri accept an inline JSON object string or the comma spec
    'TIC:w,…'. For returns_uri the mapping values are interpreted as
    pre-computed return contributions; since a scalar mapping carries no
    time series, contributions are normalized and treated exactly like
    holdings weights — the book is the resulting fixed-weight portfolio.
    Weights are normalized to sum 1 when they do not ("normalized": true).

    Book daily returns come from the local store over the trailing ~3
    years; factor returns are the daily rows of marts.factors_daily for
    the resolved factor_model. Exposures are the OLS betas of the book
    returns on the factor returns (via attribution.factor_attribution);
    specific_risk is the annualized std of the regression residuals.
    """
    given = [n for n, v in (("book_id", book_id),
                            ("holdings_uri", holdings_uri),
                            ("returns_uri", returns_uri)) if v is not None]
    if len(given) > 1:
        raise ValueError(
            "exactly one of book_id/holdings_uri/returns_uri must be "
            f"non-null; got {len(given)}: {', '.join(given)}.")
    if book_id is not None:
        raise ValueError(
            "book_id source not supported by alpha_engine (no book "
            "registry); pass holdings_uri or returns_uri")
    source, kind = (holdings_uri, "holdings") if holdings_uri is not None \
        else (returns_uri, "returns")
    if source is None:
        raise ValueError(
            "exactly one of book_id/holdings_uri/returns_uri must be "
            "non-null; got all null.")

    raw = _parse_book(source)
    total = float(sum(raw.values()))
    if not np.isfinite(total) or abs(total) < 1e-12:
        raise ValueError(f"book weights sum to ~0; received {source!r}.")
    normalized = abs(total - 1.0) > 1e-6
    w = {t: v / total for t, v in raw.items()}

    cfg = resolve_config(cfg)
    fids = _resolve_factor_ids(factor_model, cfg)

    start = _trailing_window_start(cfg)
    prices = adj_close_matrix(sorted(w), start=start, cfg=cfg)
    missing = [t for t in w if t not in prices.columns]
    if missing:
        if len(missing) == len(w):
            raise ValueError(
                f"no local data for any holding: {sorted(w)}.")
        for t in missing:
            del w[t]
        renorm = float(sum(w.values()))
        w = {t: v / renorm for t, v in w.items()}
        normalized = True

    rets = prices.pct_change()
    port = rets.mul(pd.Series(w)).sum(axis=1, min_count=1).dropna()
    if len(port) < 60:
        raise ValueError(
            f"not enough book return history ({len(port)}); need >= 60.")

    hist = get_factor_history(fids, start=start, cfg=cfg)
    hist = hist[hist["frequency"] == "daily"]
    if hist.empty:
        raise ValueError(
            f"no daily factor returns for {fids}; run `alpha-engine "
            "factors refresh` then `alpha-engine build`.")
    wide = hist.pivot_table(index="date", columns="factor_id", values="ret")
    wide.index = pd.to_datetime(wide.index)
    wide = wide.sort_index()
    aligned = pd.concat([port.rename("port"), wide], axis=1,
                        join="inner").dropna()
    if len(aligned) < 60:
        raise ValueError(
            f"not enough overlapping book/factor observations "
            f"({len(aligned)}); need >= 60.")

    reg = factor_attribution(aligned["port"],
                             aligned.drop(columns=["port"]))
    exposures = {f: float(reg["factors"][f]["beta"]) for f in fids}
    return {
        "factor_model": factor_model,
        # Caller-supplied book, never PIT-validated (see causal_test).
        "universe_basis": "caller-list-unvalidated",
        "book": source,
        "exposures": exposures,
        "specific_risk": float(reg["residual_vol_annualized"]),
        "window": {"start": str(aligned.index.min().date()),
                   "end": str(aligned.index.max().date()),
                   "obs": int(len(aligned))},
        "simulated": False,
        "provider": PROVIDER,
        "normalized": bool(normalized),
        "weights": {t: round(float(v), 8) for t, v in w.items()},
        "source_kind": kind,
        "alpha_annualized": float(reg["alpha_annualized"]),
        "r2": float(reg["r2"]),
    }
