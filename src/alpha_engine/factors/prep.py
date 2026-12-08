"""Cross-sectional factor preparation utilities.

Panels are wide DataFrames: rows = dates, columns = tickers, values = float.
Missing data stays NaN; every function preserves shape unless documented.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..indicators import rebalance_dates

TRADING_DAYS = {"d": 1, "w": 5, "m": 21, "q": 63, "y": 252}


def window_to_days(window: str | int) -> int:
    """Translate a window spec ('1m','2w','1q','1y','20d', int) to trading days."""
    if isinstance(window, int):
        return max(1, window)
    s = str(window).strip().lower()
    if s.endswith(("e", "s")) and s[:-1].isdigit():
        raise ValueError(f"invalid window: {window}")
    m = ""
    while m == "" or (s and s[0].isdigit()):
        if not s:
            break
        if s[0].isdigit():
            m += s[0]
            s = s[1:]
        else:
            break
    n = int(m) if m else 1
    unit = s.lstrip()
    if unit.endswith(("e", "s")):
        unit = unit[:-1]
    if unit not in TRADING_DAYS:
        raise ValueError(f"unknown window unit in {window!r}")
    return max(1, n * TRADING_DAYS[unit])


def forward_returns(prices: pd.DataFrame,
                    horizons: int | list[int] = 21) -> pd.DataFrame | dict:
    """Forward total-return panels keyed at the decision date.

    FR[t] = price[t+h] / price[t] - 1, so joining signal[t] with FR[t]
    never leaks future information into the signal side.
    """
    if isinstance(horizons, int):
        horizons = [horizons]
    out = {}
    for h in horizons:
        out[h] = prices.shift(-h) / prices - 1.0
    return out[horizons[0]] if len(horizons) == 1 else out


def winsorize(panel: pd.DataFrame, limit: float = 3.0) -> pd.DataFrame:
    """Cross-sectional winsorization: clamp values beyond +/-limit std devs."""
    import warnings

    vals = panel.to_numpy(dtype=float)
    has_data = np.isfinite(vals).any(axis=1, keepdims=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        mu = np.nanmean(vals, axis=1, keepdims=True)
        sd = np.nanstd(vals, axis=1, keepdims=True)
    lo = mu - limit * sd
    hi = mu + limit * sd
    out = np.clip(vals, np.where(has_data, lo, np.nan),
                  np.where(has_data, hi, np.nan))
    return pd.DataFrame(out, index=panel.index, columns=panel.columns)


def rank_norm(panel: pd.DataFrame, ascending: bool = True) -> pd.DataFrame:
    """Percentile rank in [0, 1] across each date (robust to outliers)."""
    return panel.rank(axis=1, ascending=ascending, pct=True)


def zscore_norm(panel: pd.DataFrame, limit: float | None = 3.0) -> pd.DataFrame:
    """Cross-sectional z-score; winsorizes first when limit is set."""
    p = winsorize(panel, limit) if limit else panel
    return p.sub(p.mean(axis=1), axis=0).div(p.std(axis=1), axis=0)


def group_neutralize(panel: pd.DataFrame,
                     groups: pd.Series | pd.DataFrame) -> pd.DataFrame:
    """Demean within groups each date (sector/industry neutrality).

    `groups`: ticker -> group label Series (constant membership), or a panel
    aligned to `panel` holding the numeric group code per date/ticker.
    """
    if isinstance(groups, pd.Series):
        grp = groups.reindex(panel.columns)
        if bool(grp.isna().any()):
            gidx = np.asarray(grp.index.to_numpy())
            gmask = np.asarray(grp.isna().to_numpy(), dtype=bool)
            missing = [str(t) for t in gidx[gmask]]
            raise KeyError(f"groups missing tickers: {missing[:5]}")
        codes_arr = grp.to_numpy()
        vals = panel.to_numpy(dtype=float)
        out = np.full_like(vals, np.nan)
        for code in pd.unique(codes_arr):
            sel = codes_arr == code
            if not sel.any():
                continue
            gmean = np.nanmean(vals[:, sel], axis=1, keepdims=True)
            out[:, sel] = vals[:, sel] - gmean
        return pd.DataFrame(out, index=panel.index, columns=panel.columns)
    codes = groups.reindex(index=panel.index, columns=panel.columns)
    vals = panel.to_numpy(dtype=float)
    cvals = codes.to_numpy()
    means = np.full_like(vals, np.nan)
    for i in range(vals.shape[0]):
        row = vals[i]
        rc = cvals[i]
        ok = np.isfinite(row)
        for code in pd.unique(rc[ok]):
            sel = ok & (rc == code)
            means[i, sel] = np.nanmean(row[sel])
    out = vals - means
    return pd.DataFrame(out, index=panel.index, columns=panel.columns)


def _ols_residuals(y: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """OLS with intercept; y may contain NaN (pairwise-complete only).

    Returns (residual vector with NaN kept, coefficient vector incl. intercept).
    """
    ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
    coef = np.full(X.shape[1] + 1, np.nan)
    resid = np.full_like(y, np.nan)
    if ok.sum() <= X.shape[1] + 1:
        return resid, coef
    Xd = np.column_stack([np.ones(ok.sum()), X[ok]])
    yd = y[ok]
    coef, *_ = np.linalg.lstsq(Xd, yd, rcond=None)
    resid[ok] = yd - Xd @ coef
    return resid, coef


def regress_neutralize(y: pd.DataFrame, controls: dict[str, pd.DataFrame],
                       ) -> dict:
    """Per-date cross-sectional regression neutralization.

    Regresses y[t] on [1, controls[t]] for each date; returns
    {"residual": panel, "coef": DataFrame (date x names+intercept),
     "tstat": DataFrame} where t-stats use HC0 robust standard errors.
    Names: 'intercept' plus control keys in insertion order.
    """
    names = ["intercept"] + list(controls.keys())
    idx = y.index.intersection(pd.concat(controls.values(), axis=1).index)
    idx = idx.intersection(y.dropna(how="all").index)
    cols = y.columns
    resid = pd.DataFrame(np.nan, index=y.index, columns=cols)
    coef_rows: dict[str, list[float]] = {n: [] for n in names}
    tstat_rows: dict[str, list[float]] = {n: [] for n in names}
    dates: list = []
    ctrl_list = [controls[k].reindex(index=idx, columns=cols).to_numpy()
                 for k in controls]
    Xfull = np.stack(ctrl_list, axis=-1) if ctrl_list else None
    Y = y.reindex(index=idx, columns=cols).to_numpy()
    for i in range(len(idx)):
        Xi = Xfull[i] if Xfull is not None else np.zeros((len(cols), 0))
        r, c = _ols_residuals(Y[i], Xi)
        resid.iloc[i] = r
        dates.append(idx[i])
        k = len(names)
        coefs = np.full(k, np.nan)
        ses = np.full(k, np.nan)
        kk = min(len(c), k)
        coefs[:kk] = c[:kk]
        ok = np.isfinite(r) & np.isfinite(Xi).all(axis=1)
        if ok.sum() > kk and np.isfinite(coefs[:kk]).all():
            Xd = np.column_stack([np.ones(int(ok.sum())), Xi[ok]])[:, :kk]
            u = r[ok]
            H = Xd * (Xd[:, [0]] * 0 + 1.0)
            bread_inv = np.linalg.pinv(Xd.T @ Xd)
            meat = Xd.T @ (Xd * (u ** 2)[:, None])
            V = bread_inv @ meat @ bread_inv
            d = np.sqrt(np.clip(np.diag(V), 0, None))
            ses[:kk] = np.where(d > 0, d, np.nan)
        for j, n in enumerate(names):
            coef_rows[n].append(coefs[j])
            se = ses[j]
            tstat_rows[n].append(
                coefs[j] / se if np.isfinite(se) and se > 0 else np.nan)
    coef = pd.DataFrame(coef_rows, index=pd.DatetimeIndex(dates))
    tstat = pd.DataFrame(tstat_rows, index=pd.DatetimeIndex(dates))
    return {"residual": resid, "coef": coef, "tstat": tstat}


def beta_vs_universe(returns: pd.DataFrame, market: pd.Series | None = None,
                     window: int = 252, min_obs: int | None = None) -> pd.DataFrame:
    """Rolling beta of each name vs the equal-weight universe (or `market`).

    cov(r_i, m) / var(m) via rolling raw moments (fully vectorized);
    NaN where the market variance is degenerate over the window.
    """
    m = returns.mean(axis=1) if market is None else market.reindex(returns.index)
    min_obs = min_obs or max(20, window // 4)
    R = returns.to_numpy(dtype=float)
    mv = m.to_numpy(dtype=float)
    er = np.asarray(pd.DataFrame(R).rolling(window, min_periods=min_obs).mean())
    emr = np.asarray(pd.DataFrame(R * mv[:, None])
                     .rolling(window, min_periods=min_obs).mean())
    em = np.asarray(pd.Series(mv).rolling(window, min_periods=min_obs).mean())
    vm = np.asarray(pd.Series(mv).rolling(window, min_periods=min_obs).var())
    cov = emr - er * em[:, None]
    beta = cov / vm[:, None]
    beta[np.broadcast_to((vm <= 1e-16)[:, None], beta.shape)] = np.nan
    return pd.DataFrame(beta, index=returns.index, columns=returns.columns)


def idio_vol(returns: pd.DataFrame, market: pd.Series | None = None,
             window: int = 252, min_obs: int | None = None) -> pd.DataFrame:
    """Annualized idiosyncratic vol: residual std after market removal.

    Var(r_i - a - b*m) = Var(r_i) - b^2 * Var(m); clipped at zero.
    """
    m = returns.mean(axis=1) if market is None else market.reindex(returns.index)
    min_obs = min_obs or max(20, window // 4)
    beta = np.asarray(beta_vs_universe(returns, market=m, window=window,
                                       min_obs=min_obs))
    R = returns.to_numpy(dtype=float)
    mv = m.to_numpy(dtype=float)
    vr = np.asarray(pd.DataFrame(R).rolling(window, min_periods=min_obs).var())
    vm = np.asarray(pd.Series(mv).rolling(window, min_periods=min_obs).var())
    resid_var = np.clip(vr - beta ** 2 * vm[:, None], 0.0, None)
    out = np.sqrt(resid_var) * float(np.sqrt(252.0))
    return pd.DataFrame(out, index=returns.index, columns=returns.columns)


def universe_mask(mask: pd.DataFrame, *panels: pd.DataFrame) -> list[pd.DataFrame]:
    """Apply a boolean membership panel (True = tradable today) to panels;
    masked-out cells become NaN (point-in-time discipline)."""
    out = []
    for p in panels:
        p = p.reindex(index=mask.index, columns=mask.columns)
        out.append(p.where(mask))
    return out


def rebalance_schedule(index: pd.Index, freq: str = "ME",
                       offset: int = 0) -> pd.DatetimeIndex:
    """Trading-day rebalance schedule (thin wrapper kept for API symmetry)."""
    return rebalance_dates(pd.DatetimeIndex(index), freq=freq, offset=offset)
