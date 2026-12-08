"""Walk-forward signal combination via cross-sectional models.

For each rebalance date, fit a model of forward returns on a set of feature
panels using only data available strictly before that date, then score the
current cross-section. This mirrors classic two-step research workflows
(rank/normalize inputs -> learn weights -> trade the composite) while
enforcing point-in-time discipline (no look-ahead).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from .prep import forward_returns, rebalance_schedule


def _stack_xy(features: dict[str, pd.DataFrame], target: pd.DataFrame,
              dates: list) -> tuple[np.ndarray, np.ndarray, list[str]]:
    cols = None
    for df in features.values():
        c = set(df.columns)
        cols = c if cols is None else (cols & c)
    cols = sorted(cols) if cols else []
    if not cols:
        raise ValueError("features share no common tickers")
    Xs, ys = [], []
    names = list(features.keys())
    for d in dates:
        rows_x = []
        ok = np.ones(len(cols), dtype=bool)
        for n in names:
            xrow = features[n].loc[d].reindex(cols).to_numpy(dtype=float)
            ok &= np.isfinite(xrow)
            rows_x.append(xrow)
        yrow = target.loc[d].reindex(cols).to_numpy(dtype=float)
        ok &= np.isfinite(yrow)
        if ok.sum() == 0:
            continue
        Xs.append(np.stack(rows_x, axis=-1)[ok])
        ys.append(yrow[ok])
    if not Xs:
        return np.empty((0, len(names))), np.empty(0), names
    return (np.concatenate(Xs, axis=0).reshape(-1, len(names)),
            np.concatenate(ys), names)


def _make_model(model: str, seed: int, n_jobs: int = 1):
    # scikit-learn is imported on first use (keeps server import light)
    if model == "ridge":
        from sklearn.linear_model import Ridge
        return Ridge(alpha=1.0)
    if model == "ols":
        from sklearn.linear_model import Ridge
        return Ridge(alpha=0.0)
    if model == "rf":
        from sklearn.ensemble import RandomForestRegressor

        # bounded pool (F15): n_jobs=-1 spawned one worker per core in
        # every agent process; the shell passes its per-process thread cap
        # (perf.performance_settings). The fit is deterministic for any
        # n_jobs.
        return RandomForestRegressor(
            n_estimators=120, max_depth=6, min_samples_leaf=40,
            random_state=seed, n_jobs=max(1, int(n_jobs)))
    raise ValueError(f"unknown model: {model}")


def walk_forward_scores(features: dict[str, pd.DataFrame],
                        target: pd.DataFrame,
                        horizon: int = 21,
                        model: str = "ridge",
                        min_train_dates: int = 504,
                        train_step: int | None = None,
                        rebalance: str = "ME",
                        refit_every: int = 1,
                        seed: int = 42,
                        n_jobs: int = 1) -> dict:
    """Walk-forward composite scores.

    target: raw prices panel -- forward returns of `horizon` trading days
    are derived internally (shifted so the label at date t only uses data
    through t+horizon; predictions at t therefore never see them).
    refit_every: reuse the fitted model for N consecutive rebalances.
    """
    # align every feature to the target calendar: expression features
    # drop their all-NaN warm-up rows, which must read as "no data"
    # rather than missing dates
    feat = {k.upper(): v.reindex(index=target.index)
            for k, v in features.items()}
    tgt = pd.DataFrame(forward_returns(target, horizon))
    didx = pd.DatetimeIndex(target.index)
    rb = rebalance_schedule(didx, freq=rebalance)
    feat_idx = {}
    for k, v in feat.items():
        feat_idx[k] = v.reindex(didx)

    scores = pd.DataFrame(np.nan, index=didx, columns=target.columns)
    coef_rows: dict[int, dict[str, float]] = {}
    est: list = []
    fitted_on = -10 ** 9

    for i, d in enumerate(rb):
        hist_dates = [x for x in rb[:i]]
        if len(hist_dates) < max(12, min_train_dates // 63):
            continue
        need_refit = (i - fitted_on) >= refit_every or not est
        if need_refit:
            # train on labels whose windows END before d (no overlap leakage):
            # label at date u spans u..u+horizon, require u + horizon < d position
            cutoff_pos = int(didx.get_loc(d))
            usable = [u for u in rb[:i]
                      if int(didx.get_loc(u)) + horizon < cutoff_pos]
            if not usable:
                continue
            X, y, names = _stack_xy(feat, tgt, usable)
            if X.shape[0] < 200 or X.shape[1] == 0:
                continue
            mu = X.mean(axis=0)
            sd = X.std(axis=0)
            sd[sd < 1e-12] = 1.0
            m = _make_model(model, seed, n_jobs)
            m.fit((X - mu) / sd, y)
            est = [(m, mu, sd)]
            fitted_on = i
            coef_rows[i] = {
                **{n: float(c) for n, c in zip(names, getattr(m, "coef_", []))},
                "intercept": float(getattr(m, "intercept_", 0.0)),
                "r2_insample": float(m.score((X - mu) / sd, y)) if model != "rf"
                else float("nan"),
            }
        if not est:
            continue
        m, mu, sd = est[-1]
        try:
            xs, _, _ = _stack_xy(feat, tgt, [d])
        except Exception:
            continue
        if xs.shape[0] == 0:
            continue
        pred = m.predict((xs - mu) / sd)
        # map predictions back to tickers present that date
        cols = sorted(set(feat[list(feat)[0]].columns))
        okmask = np.ones(len(cols), dtype=bool)
        for n in feat:
            xr = feat[n].loc[d].reindex(cols).to_numpy(dtype=float)
            okmask &= np.isfinite(xr)
        live_cols = [c for c, k in zip(cols, okmask) if k]
        if len(live_cols) != len(pred):
            continue
        srow = pd.Series(pred, index=live_cols)
        scores.loc[d, live_cols] = srow.to_numpy()

    coef = pd.DataFrame.from_dict(coef_rows, orient="index").rename_axis("rb_pos")
    return {"scores": scores, "coef": coef, "model": model,
            "horizon": horizon, "refit_every": refit_every}


def combine_scores(scores: dict[str, pd.DataFrame],
                   method: str = "mean_rank") -> pd.DataFrame:
    """Blend multiple score panels (equal-weight mean of cross-sectional ranks).

    Dates where a component is missing are averaged over available
    components; fully-missing rows stay NaN.
    """
    if method != "mean_rank":
        raise ValueError(f"unknown blend method: {method}")
    ranked = [pd.DataFrame(s).rank(axis=1, pct=True) for s in scores.values()]
    stack = pd.concat([r.stack() for r in ranked], axis=1)
    return pd.DataFrame(stack.mean(axis=1, skipna=True).unstack())
