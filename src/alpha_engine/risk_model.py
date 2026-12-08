"""Linear factor risk model.

Given exposure panels and an asset-return panel, estimates:
  - time series of factor returns (per-date cross-sectional regressions)
  - a factor covariance matrix (sample / EWMA / Newey-West adjusted)
  - specific (idiosyncratic) risk per asset
and provides portfolio risk decomposition: total variance split into
common (factor) and specific parts.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _design(exposures: dict[str, pd.DataFrame], d, cols,
            sector_of: pd.Series | None):
    mats = []
    names = []
    for k in exposures:
        mats.append(exposures[k].loc[d].reindex(cols).to_numpy(dtype=float))
        names.append(k.upper())
    if sector_of is not None:
        sec = sector_of.reindex(cols)
        dummies = pd.get_dummies(sec.astype("category"), drop_first=True,
                                 dtype=float)
        for c in dummies.columns:
            mats.append(dummies[c].to_numpy())
            names.append(f"SECTOR_{c}")
    return np.column_stack(mats), names


def _cross_sectional_fit(y: np.ndarray, X: np.ndarray):
    ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
    n, k = ok.sum(), X.shape[1]
    if n <= k + 1:
        return None
    Xd = X[ok]
    yd = y[ok]
    XtX = Xd.T @ Xd
    b = np.linalg.solve(XtX + 1e-10 * np.eye(k), Xd.T @ yd)
    r = yd - Xd @ b
    return ok, b, r


def estimate_factor_returns(returns: pd.DataFrame,
                            exposures: dict[str, pd.DataFrame],
                            sector_of: pd.Series | None = None,
                            min_names: int | None = None) -> dict:
    """Rolling cross-sectional regression of returns on exposures.

    Returns {"factor_returns": DataFrame (date x factors incl. sectors),
             "residuals": panel aligned to `returns`,
             "r2": Series}.
    """
    idx = returns.index.intersection(
        pd.concat(list(exposures.values()), axis=1).index)
    cols = returns.columns
    recs: list[dict[str, float]] = []
    resid = pd.DataFrame(np.nan, index=returns.index, columns=cols)
    r2_rows: list[float] = []
    dates: list = []
    min_names = min_names or max(20, len(exposures) * 4)
    for d in idx:
        X, names = _design(exposures, d, cols, sector_of)
        fit = _cross_sectional_fit(returns.loc[d].to_numpy(dtype=float), X)
        if fit is None or int(fit[0].sum()) < min_names:
            continue
        ok, b, r = fit
        recs.append({nm: float(bi) for nm, bi in zip(names, b)})
        rr = np.full(len(cols), np.nan)
        rr[np.where(ok)[0]] = r
        resid.loc[d] = rr
        yv = returns.loc[d].to_numpy(dtype=float)[ok]
        ss_tot = float(np.sum((yv - yv.mean()) ** 2))
        ss_res = float(np.sum(r ** 2))
        r2_rows.append(1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan)
        dates.append(d)
    fr = pd.DataFrame(recs, index=pd.DatetimeIndex(dates))
    fr.index.name = "date"
    r2 = pd.Series(r2_rows, index=pd.DatetimeIndex(dates), name="r2")
    return {"factor_returns": fr, "residuals": resid, "r2": r2}


def factor_covariance(factor_returns: pd.DataFrame,
                      method: str = "ewma", halflife: int = 66,
                      newey_west_lags: int | None = None,
                      min_obs: int = 24) -> pd.DataFrame:
    """Factor covariance matrix; annualized (x252).

    method 'ewma' weights recent dates exponentially; 'sample' is plain.
    `newey_west_lags` adds Bartlett-kernel autocovariance terms.
    """
    fr = factor_returns.dropna(how="all").fillna(0.0)
    if len(fr) < min_obs:
        raise ValueError(f"not enough factor-return observations ({len(fr)})")
    if method == "ewma":
        cov = fr.ewm(halflife=halflife, min_periods=min_obs).cov().iloc[
            -len(fr.columns):]
        cov.index = fr.columns
        cov.columns = fr.columns
    elif method == "sample":
        cov = pd.DataFrame(fr.cov().to_numpy(),
                           index=fr.columns, columns=fr.columns)
    else:
        raise ValueError(f"unknown covariance method: {method}")
    cov = cov * 252.0
    if newey_west_lags:
        T = len(fr)
        arr = fr.to_numpy()
        c = cov.to_numpy() / 252.0
        for l in range(1, newey_west_lags + 1):
            w = 1.0 - l / (newey_west_lags + 1.0)
            ac = (arr[l:].T @ arr[:-l]) / T
            c += 2.0 * w * w * ac
        cov = pd.DataFrame(c, index=cov.index, columns=cov.columns) * 252.0
    # enforce symmetry + PSD floor
    sym = (cov.to_numpy() + cov.to_numpy().T) / 2.0
    eigval, eigvec = np.linalg.eigh(sym)
    eigval = np.clip(eigval, 0.0, None)
    psd = eigvec @ np.diag(eigval) @ eigvec.T
    return pd.DataFrame(psd, index=cov.index, columns=cov.columns)


def specific_risk(residuals: pd.DataFrame, halflife: int = 66,
                  min_obs: int = 60) -> pd.Series:
    """Annualized idiosyncratic vol per name from residual returns."""
    def _one(col: pd.Series) -> float:
        x = col.dropna()
        if len(x) < min_obs:
            return float("nan")
        ewm_std = x.iloc[-min_obs:].ewm(halflife=halflife).std().iloc[-1]
        return float(ewm_std) * float(np.sqrt(252.0))
    vals = residuals.apply(_one, axis=0)
    out = pd.Series(np.asarray(vals, dtype=float), index=residuals.columns,
                    name="specific_vol")
    return out


def portfolio_risk(weights: pd.Series, exposure_row: pd.DataFrame,
                   fcov: pd.DataFrame, spec_vol: pd.Series,
                   ) -> dict:
    """Decompose portfolio vol into common + specific parts at one date.

    exposure_row: DataFrame indexed by ticker with one column per style
    factor (sector dummies optional); must cover fcov's non-sector factors.
    """
    w = weights.reindex(spec_vol.index).fillna(0.0)
    common_cols = [c for c in fcov.columns if not c.startswith("SECTOR_")]
    X = exposure_row.reindex(w.index).reindex(columns=common_cols).fillna(0.0)
    b = (w.to_numpy()[:, None] * X.to_numpy()).sum(axis=0)  # portfolio exposures
    fvar = float(b @ fcov.loc[common_cols, common_cols].to_numpy() @ b)
    svar = float(np.sum((w.to_numpy() *
                         np.asarray(spec_vol.reindex(w.index),
                                      dtype=float)) ** 2))
    total = fvar + svar
    return {
        "total_vol": float(np.sqrt(total)),
        "common_vol": float(np.sqrt(max(fvar, 0.0))),
        "specific_vol": float(np.sqrt(max(svar, 0.0))),
        "factor_exposures": {c: float(v) for c, v in zip(common_cols, b)},
    }
