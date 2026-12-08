"""Portfolio performance attribution.

- Brinson attribution: allocation / selection / interaction by sector
  versus a benchmark over rebalance periods.
- Factor attribution: time-series regression of portfolio returns on
  factor return columns (e.g. marts.factors_daily pivoted wide),
  reporting betas, annualized contributions and R^2.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _period_returns(prices: pd.DataFrame, d0, d1) -> pd.Series:
    def _last_px(d) -> pd.Series:
        sub = prices.loc[:d]
        if len(sub) == 0:
            return pd.Series(np.nan, index=prices.columns)
        # pandas >=3 DataFrame.asof is row-wise (needs a fully-valid row);
        # pad per column to keep the documented asof semantics
        return sub.ffill().iloc[-1]

    p0 = np.asarray(_last_px(d0), dtype=float)
    p1 = np.asarray(_last_px(d1), dtype=float)
    out = p1 / p0 - 1.0
    return pd.Series(out, index=prices.columns)


def brinson_attribution(port_weights: pd.DataFrame,
                        bench_weights: pd.DataFrame,
                        sector_of: pd.Series,
                        prices: pd.DataFrame) -> dict:
    """Multi-period Brinson-Fachler attribution.

    port_weights / bench_weights: rebalance-date rows of weights
    (columns = tickers). Periods run between consecutive shared
    rebalance dates. Returns {"periods", "cumulative"}.
    """
    dates = sorted(set(port_weights.index) & set(bench_weights.index))
    if len(dates) < 2:
        raise ValueError("need at least two shared rebalance dates")
    rows = []
    for i in range(len(dates) - 1):
        d0, d1 = dates[i], dates[i + 1]
        rets = _period_returns(prices, d0, d1)
        okm = np.isfinite(rets.to_numpy())
        live_cols = [c for c, k in zip(rets.index, okm) if k]
        rv = rets.reindex(live_cols).to_numpy(dtype=float)
        wp = port_weights.loc[d0].reindex(live_cols).fillna(0.0).to_numpy(dtype=float)
        wb = bench_weights.loc[d0].reindex(live_cols).fillna(0.0).to_numpy(dtype=float)
        sec = sector_of.reindex(live_cols).fillna("Unknown").to_numpy()

        bench_total = float((rv * wb).sum())
        port_total = float((rv * wp).sum())
        alloc = selection = inter = 0.0
        for s in pd.unique(sec):
            m = sec == s
            w_sum_p = float(wp[m].sum())
            w_sum_b = float(wb[m].sum())
            # sector returns use within-sector NORMALIZED member weights so
            # that sum_s wp_s * rp_s == portfolio total (Brinson-Fachler)
            rp_s = (float((rv[m] * wp[m]).sum()) / w_sum_p
                    if w_sum_p > 0 else 0.0)
            rb_s = (float((rv[m] * wb[m]).sum()) / w_sum_b
                    if w_sum_b > 0 else 0.0)
            alloc += (w_sum_p - w_sum_b) * (rb_s - bench_total)
            selection += w_sum_b * (rp_s - rb_s)
            inter += (w_sum_p - w_sum_b) * (rp_s - rb_s)
        rows.append({
            "date": d1,
            "allocation": alloc,
            "selection": selection,
            "interaction": inter,
            "active_total": port_total - bench_total,
            "portfolio_return": port_total,
            "benchmark_return": bench_total,
        })
    periods = pd.DataFrame(rows).set_index("date")
    cumulative = (1 + periods["active_total"]).cumprod() - 1
    cumulative.name = "cumulative_active"
    return {"periods": periods.round(6), "cumulative": cumulative.round(6)}


def factor_attribution(port_returns: pd.Series, factor_returns: pd.DataFrame,
                       ann: int = 252) -> dict:
    """Regress portfolio returns on factors; annualized contributions."""
    df = pd.concat(
        [port_returns.rename("port"), factor_returns], axis=1, join="inner"
    ).dropna()
    if len(df) < 30:
        raise ValueError(f"not enough overlapping observations ({len(df)})")
    yv = np.asarray(df["port"], dtype=float)
    F = df.drop(columns=["port"])
    X = np.column_stack([np.ones(len(df)),
                         F.to_numpy(dtype=float)])
    coef, *_ = np.linalg.lstsq(X, yv, rcond=None)
    resid = yv - X @ coef
    tss = float(np.sum((yv - yv.mean()) ** 2))
    rss = float(np.sum(resid ** 2))
    r2 = 1.0 - rss / tss if tss > 0 else float("nan")
    dof = max(len(yv) - X.shape[1], 1)
    se = np.sqrt(np.diag(np.linalg.pinv(X.T @ X)) * rss / dof)
    betas = {}
    for j, f in enumerate(F.columns):
        b = float(coef[j + 1])
        fj = np.asarray(F[f], dtype=float)
        betas[str(f)] = {
            "beta": b,
            "tstat": float(b / se[j + 1]) if se[j + 1] > 0 else float("nan"),
            "annualized_contribution": b * float(fj.mean()) * ann,
        }
    return {
        "alpha_annualized": float(coef[0] * ann),
        "alpha_tstat": float(coef[0] / se[0]) if se[0] > 0 else float("nan"),
        "r2": float(r2),
        "residual_vol_annualized": float(resid.std() * np.sqrt(ann)),
        "n_obs": int(len(df)),
        "factors": betas,
    }
