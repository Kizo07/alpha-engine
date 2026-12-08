"""Portfolio optimizers.

Mean-variance (MVO) and Black-Litterman run on cvxpy + numpy. They
reproduce the PyPortfolioOpt 1.6 formulas this module used before v2 P3a,
problem for problem, so the solver sees the same canonical program and
returns the same weights (golden parity, tolerance 1e-6 on weights):

* expected returns: geometric mean of daily returns, annualised over 252
  sessions (``mean_historical_return``);
* covariance: pairwise sample covariance x 252, negative eigenvalues
  clipped when the matrix is not PSD (``sample_cov``);
* ``min_volatility``: minimise w'Sw; ``max_sharpe``: the
  Cornuejols-Tutuncu variable change (minimise y'Sy s.t. (mu-rf)'y = 1,
  sum(y) = k, k >= 0, bounds and linear constraints scaled by k, then
  w = y / k); ``max_return``: maximise mu'w - delta/2 w'Sw with
  delta = 0.1. All long-only with sum(w) = 1 and per-name bounds;
* Black-Litterman: equal-cap market prior pi = 2.5 S w_mkt + rf,
  He-Litterman omega = diag(tau P S P'), posterior returns/covariance by
  linear solves (lstsq when singular), then max Sharpe on the posterior.

HRP and ``optimize_skfolio`` use skfolio.
"""
from __future__ import annotations

from collections import OrderedDict

import cvxpy as cp
import numpy as np
import pandas as pd

from .backtest.metrics import performance_report

TRADING_DAYS = 252


class OptimizationError(Exception):
    """The solver did not return an optimal solution."""

    def __init__(self, *args):
        super().__init__(
            "Please check your objectives/constraints or use a different "
            "solver.", *args)


# ------------------------------------------------------------ estimators
def mean_historical_return(rets: pd.DataFrame,
                           frequency: int = TRADING_DAYS) -> pd.Series:
    """Annualised geometric mean of daily simple returns (per column, over
    its non-missing observations)."""
    return (1 + rets).prod() ** (frequency / rets.count()) - 1


def _is_psd(matrix) -> bool:
    try:
        np.linalg.cholesky(matrix + 1e-16 * np.eye(len(matrix)))
        return True
    except np.linalg.LinAlgError:
        return False


def sample_cov(rets: pd.DataFrame,
               frequency: int = TRADING_DAYS) -> pd.DataFrame:
    """Annualised pairwise sample covariance; spectral PSD repair (negative
    eigenvalues set to 0) when Cholesky fails."""
    S = rets.cov() * frequency
    if _is_psd(S):
        return S
    q, V = np.linalg.eigh(S)
    q = np.where(q > 0, q, 0)
    fixed = V @ np.diag(q) @ V.T
    return pd.DataFrame(fixed, index=S.index, columns=S.index)


def market_implied_prior_returns(market_caps: dict, risk_aversion: float,
                                 cov: pd.DataFrame,
                                 risk_free_rate: float = 0.0) -> pd.Series:
    """Equilibrium returns pi = delta * S w_mkt + rf."""
    mcaps = pd.Series(market_caps)
    mkt_weights = mcaps / mcaps.sum()
    return risk_aversion * cov.dot(mkt_weights) + risk_free_rate


def _solve_or_lstsq(A, b):
    try:
        return np.linalg.solve(A, b)
    except np.linalg.LinAlgError as e:
        if "Singular matrix" in str(e):
            return np.linalg.lstsq(A, b, rcond=None)[0]
        raise


def black_litterman_posterior(cov: pd.DataFrame, pi: pd.Series,
                              views: dict[str, float], tau: float = 0.05
                              ) -> tuple[pd.Series, pd.DataFrame]:
    """Posterior (returns, covariance) for absolute views {ticker: return}
    with the He-Litterman default view uncertainty."""
    if not 0 < tau <= 1:
        raise ValueError("tau should be between 0 and 1")
    tickers = list(cov.columns)
    S = cov.values
    n = len(tickers)
    vs = pd.Series(views)
    Q = np.zeros((len(vs), 1))
    P = np.zeros((len(vs), n))
    for i, t in enumerate(vs.keys()):
        if t not in tickers:
            raise ValueError("Providing a view on an asset not in the universe")
        Q[i] = vs[t]
        P[i, tickers.index(t)] = 1
    pi_v = pi.values.reshape(-1, 1)
    omega = np.diag(np.diag(tau * P @ S @ P.T))
    tau_sigma_P = tau * S @ P.T
    A = (P @ tau_sigma_P) + omega
    post = pi_v + tau_sigma_P @ _solve_or_lstsq(A, Q - P @ pi_v)
    M = tau * S - tau_sigma_P @ _solve_or_lstsq(A, tau_sigma_P.T)
    return (pd.Series(post.flatten(), index=tickers),
            pd.DataFrame(S + M, index=tickers, columns=tickers))


# ------------------------------------------------------- mean-variance
class MeanVariance:
    """Long-only mean-variance problem on cvxpy (one objective per
    instance, like PyPortfolioOpt's EfficientFrontier)."""

    def __init__(self, mu: pd.Series, cov: pd.DataFrame,
                 weight_bounds=(0.0, 1.0)):
        self.tickers = list(mu.index)
        self.mu = np.asarray(mu.values)
        self.cov = cov.values
        n = len(self.tickers)
        if self.cov.shape != (n, n):
            raise ValueError("Covariance matrix does not match expected returns")
        self._w = cp.Variable(n)
        if (len(weight_bounds) == n
                and not isinstance(weight_bounds[0], (float, int))):
            b = np.array(weight_bounds, dtype=float)
            lb = np.nan_to_num(b[:, 0], nan=-np.inf)
            ub = np.nan_to_num(b[:, 1], nan=np.inf)
        else:
            lower, upper = weight_bounds
            lb = np.array([-1 if lower is None else lower] * n)
            ub = np.array([1 if upper is None else upper] * n)
        self._constraints = [self._w >= lb, self._w <= ub]
        self._rf: float | None = None
        self.weights: np.ndarray | None = None

    def add_constraint(self, fn) -> None:
        """fn(w) -> cvxpy linear constraint (e.g. a sector cap)."""
        self._constraints.append(fn(self._w))

    def _solve(self, objective, constraints) -> np.ndarray:
        prob = cp.Problem(cp.Minimize(objective), constraints)
        try:
            prob.solve()
        except (TypeError, cp.DCPError) as e:
            raise OptimizationError from e
        if prob.status not in {"optimal", "optimal_inaccurate"}:
            raise OptimizationError(f"Solver status: {prob.status}")
        return self._w.value

    def min_volatility(self) -> None:
        obj = cp.quad_form(self._w, self.cov, assume_PSD=True)
        self._constraints.append(cp.sum(self._w) == 1)
        self.weights = self._solve(obj, self._constraints).round(16) + 0.0

    def max_quadratic_utility(self, risk_aversion: float = 1.0) -> None:
        if risk_aversion <= 0:
            raise ValueError("risk aversion coefficient must be greater than zero")
        w = self._w
        delta = cp.Parameter(value=risk_aversion, name="risk_aversion",
                             nonneg=True)
        utility = w @ self.mu - 0.5 * delta * cp.quad_form(
            w, self.cov, assume_PSD=True)
        self._constraints.append(cp.sum(w) == 1)
        self.weights = self._solve(-1 * utility,
                                   self._constraints).round(16) + 0.0

    def max_sharpe(self, risk_free_rate: float = 0.0) -> None:
        if not isinstance(risk_free_rate, (int, float)):
            raise ValueError("risk_free_rate should be numeric")
        if max(self.mu) <= risk_free_rate:
            raise ValueError(
                "at least one of the assets must have an expected return "
                "exceeding the risk-free rate")
        self._rf = risk_free_rate
        w = self._w
        obj = cp.quad_form(w, self.cov, assume_PSD=True)
        k = cp.Variable()
        scaled = []
        for c in self._constraints:     # bounds/caps scale with k
            if isinstance(c, cp.constraints.nonpos.Inequality):
                if isinstance(c.args[0], cp.expressions.constants.constant.Constant):
                    scaled.append(c.args[1] >= c.args[0] * k)
                else:
                    scaled.append(c.args[0] <= c.args[1] * k)
            elif isinstance(c, cp.constraints.zero.Equality):
                scaled.append(c.args[0] == c.args[1] * k)
            else:
                raise TypeError(
                    "Please check that your constraints are in a suitable format")
        cons = [(self.mu - risk_free_rate).T @ w == 1,
                cp.sum(w) == k, k >= 0] + scaled
        self._solve(obj, cons)
        self.weights = (w.value / k.value).round(16) + 0.0

    def clean_weights(self, cutoff: float = 1e-4,
                      rounding: int = 5) -> OrderedDict:
        """Zero |w| < cutoff, round to `rounding` decimals."""
        if self.weights is None:
            raise AttributeError("Weights not yet computed")
        w = self.weights.copy()
        w[np.abs(w) < cutoff] = 0
        w = np.round(w, rounding)
        return OrderedDict(zip(self.tickers, (float(x) for x in w)))

    def portfolio_performance(self, risk_free_rate: float = 0.0
                              ) -> tuple[float, float, float]:
        """(expected return, volatility, Sharpe) of the raw solution; the
        max_sharpe risk-free rate wins when one was used."""
        if self._rf is not None:
            risk_free_rate = self._rf
        w = np.asarray(self.weights)
        sigma = np.sqrt(cp.quad_form(w, self.cov, assume_PSD=True).value)
        mu = w @ self.mu
        sharpe = ((mu - risk_free_rate)
                  / cp.sqrt(cp.quad_form(w, self.cov, assume_PSD=True))).value
        return mu, sigma, sharpe


# ------------------------------------------------------------- helpers
def _validate_problem_inputs(prices: pd.DataFrame, rets: pd.DataFrame,
                             mu: pd.Series, S: pd.DataFrame) -> None:
    """Fail fast with ticker attribution instead of a cvxpy traceback.

    Non-finite mu/covariance comes from bad price rows (zero/NaN
    closes, gaps) — the solver's "NaN or Inf" error never says which
    tickers, so name them here.
    """
    if rets.shape[1] == 0:
        raise ValueError(
            "no tickers with enough history "
            f"(need >=120 observations; requested: {list(prices.columns)})")
    bad_mu = [t for t in mu.index if not np.isfinite(mu[t])]
    bad_cov = [t for t in S.columns
               if not bool(np.isfinite(np.asarray(S[t])).all())]
    bad = sorted(set(bad_mu) | set(bad_cov))
    if bad:
        raise ValueError(
            "cannot optimize: non-finite expected returns/covariance for "
            f"{bad}. Check price data for zeros, gaps, or corporate-action "
            "glitches (e.g. zero adj_close rows).")


def _clean_returns(prices: pd.DataFrame, min_obs: int = 120) -> pd.DataFrame:
    rets = prices.pct_change().dropna(how="all")
    return rets.dropna(axis=1, thresh=min_obs)


def _build_ef(prices: pd.DataFrame, objective: str, risk_free: float = 0.0,
              max_weight: float | None = None,
              weight_bounds: tuple | None = None,
              sector_map: dict[str, list[str]] | None = None,
              sector_caps: dict[str, float] | None = None) -> MeanVariance:
    """MeanVariance problem with optional weight/sector constraints."""
    rets = _clean_returns(prices)
    mu = mean_historical_return(rets)
    S = sample_cov(rets)
    _validate_problem_inputs(prices, rets, mu, S)
    tickers = list(rets.columns)
    if weight_bounds is None and max_weight is not None:
        weight_bounds = (0.0, float(max_weight))
    ef = MeanVariance(mu, S, weight_bounds=tuple(weight_bounds or (0.0, 1.0)))
    if sector_map and sector_caps:
        tickers_arr = np.asarray(tickers)
        for sector, cap in sector_caps.items():
            members = [t for t in sector_map.get(sector, []) if t in tickers]
            if not members or float(cap) >= 1.0:
                continue
            selector = np.isin(tickers_arr, members).astype(float)
            ef.add_constraint(
                lambda w, sel=selector, c=float(cap): sel @ w <= c)
    return ef


def _mvo_result(ef: MeanVariance, risk_free: float, objective: str) -> dict:
    w = pd.Series(ef.clean_weights(), dtype=float)
    perf = ef.portfolio_performance(risk_free_rate=risk_free)
    return {
        "weights": w[w > 0].round(4).to_dict(),
        "expected_annual_return": float(perf[0]),
        "annual_volatility": float(perf[1]),
        "sharpe": float(perf[2]),
        "objective": objective,
    }


# ------------------------------------------------------------ public API
def optimize_mvo(
    prices: pd.DataFrame,
    objective: str = "max_sharpe",
    risk_free: float = 0.0,
    max_weight: float | None = None,
    sector_map: dict[str, list[str]] | None = None,
    sector_caps: dict[str, float] | None = None,
) -> dict:
    """Long-only mean-variance optimization (cvxpy).

    objective: max_sharpe | min_volatility | max_return (quadratic utility,
    risk aversion 0.1). Optional `max_weight` caps single names;
    `sector_map`/`sector_caps` add per-sector exposure ceilings
    (e.g. {"Energy": 0.2}).
    """
    ef = _build_ef(prices, objective, risk_free=risk_free,
                   max_weight=max_weight, sector_map=sector_map,
                   sector_caps=sector_caps)
    if objective == "min_volatility":
        ef.min_volatility()
    elif objective == "max_sharpe":
        ef.max_sharpe(risk_free_rate=risk_free)
    elif objective == "max_return":
        ef.max_quadratic_utility(risk_aversion=0.1)
    else:
        raise ValueError(f"unknown objective: {objective}")
    return _mvo_result(ef, risk_free, objective)


def optimize_black_litterman(
    prices: pd.DataFrame,
    views: dict[str, float],
    view_confidences: dict[str, float] | None = None,
    risk_free: float = 0.0,
    tau: float = 0.05,
    max_weight: float | None = None,
) -> dict:
    """Black-Litterman with absolute views {ticker: expected_annual_return}
    on an equal-cap prior, then max Sharpe on the posterior.

    View uncertainty is the He-Litterman default diag(tau P S P').
    `view_confidences` is accepted for API compatibility but does not
    change the result (the PyPortfolioOpt call this replaces never
    enabled Idzorek blending).
    """
    rets = _clean_returns(prices)
    S = sample_cov(rets)
    mu0 = mean_historical_return(rets)
    _validate_problem_inputs(prices, rets, mu0, S)
    tickers = list(rets.columns)
    market_caps = {t: 1.0 for t in tickers}  # equal-cap prior (no caps data)
    prior = market_implied_prior_returns(market_caps, 2.5, S,
                                         risk_free_rate=risk_free)
    view_d = {t: float(v) for t, v in views.items() if t in tickers}
    if not view_d:
        raise ValueError("no valid views")
    ret_bl, S_bl = black_litterman_posterior(S, prior, view_d, tau=tau)
    _validate_problem_inputs(prices, rets, ret_bl, S_bl)
    bounds = (0.0, float(max_weight)) if max_weight is not None else (0.0, 1.0)
    ef = MeanVariance(ret_bl, S_bl, weight_bounds=bounds)
    ef.max_sharpe(risk_free_rate=risk_free)
    res = _mvo_result(ef, risk_free, "black_litterman")
    res["views"] = view_d
    return res


def optimize_hrp(prices: pd.DataFrame) -> dict:
    """Hierarchical Risk Parity via skfolio."""
    from skfolio.optimization import HierarchicalRiskParity
    from skfolio.preprocessing import prices_to_returns

    X = prices_to_returns(prices).dropna(how="all")
    model = HierarchicalRiskParity(portfolio_params=dict(name="hrp"))
    model.fit(X)
    w = pd.Series(model.weights_, index=X.columns)
    rets = X.fillna(0.0)
    port_rets = (rets * w).sum(axis=1)
    equity = (1 + port_rets).cumprod()
    report = performance_report(equity)
    return {
        "weights": w[w > 0.001].round(4).to_dict(),
        "metrics": report,
        "objective": "hrp",
    }


def optimize_skfolio(prices: pd.DataFrame, max_weight: float = 0.1) -> dict:
    """scikit-learn-style optimization via skfolio (max Sharpe)."""
    from skfolio.optimization import MeanRisk, ObjectiveFunction
    from skfolio.preprocessing import prices_to_returns

    X = prices_to_returns(prices).dropna(how="all")
    model = MeanRisk(
        # skfolio validates the enum (the "max_sharpe_ratio" string raised
        # TypeError in every supported skfolio version)
        objective_function=ObjectiveFunction.MAXIMIZE_RATIO,
        max_weights=max_weight,
        portfolio_params=dict(name="max_sharpe"),
    )
    model.fit(X)
    w = pd.Series(model.weights_, index=X.columns)
    rets = X.fillna(0.0)
    port_rets = (rets * w).sum(axis=1)
    equity = (1 + port_rets).cumprod()
    report = performance_report(equity)
    return {
        "weights": w[w > 0.001].round(4).to_dict(),
        "metrics": report,
        "objective": "skfolio_max_sharpe",
    }


def optimize_equal_weight(prices: pd.DataFrame) -> dict:
    """Equal-weight benchmark."""
    rets = _clean_returns(prices)
    w = pd.Series(1.0 / rets.shape[1], index=rets.columns)
    port_rets = (rets.fillna(0.0) * w).sum(axis=1)
    equity = (1 + port_rets).cumprod()
    report = performance_report(equity)
    return {"weights": w.round(4).to_dict(),
            "metrics": report,
            "objective": "equal_weight"}
