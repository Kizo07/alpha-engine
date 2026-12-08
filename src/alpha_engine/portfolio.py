"""Portfolio tracking objects.

A Portfolio is a rebalance weight schedule (dates x tickers) persisted in
long format (date, ticker, weight) plus arbitrary string parameters.
It can price itself against a local adj_close panel: daily returns under
buy-and-hold drift between rebalances, one-way turnover, and a summary
report versus an equal-weight benchmark.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest.metrics import performance_report, sharpe


class Portfolio:
    """Rebalance weight schedule with pricing and persistence."""

    def __init__(self, weights: pd.DataFrame, name: str = "portfolio",
                 params: dict | None = None):
        if not isinstance(weights, pd.DataFrame) or weights.empty:
            raise ValueError("weights must be a non-empty DataFrame")
        w = weights.copy()
        w.index = pd.DatetimeIndex(w.index)
        w.index.name = "date"
        self.weights = w
        self.name = str(name)
        self.params: dict[str, str] = dict(params or {})

    # ---- constructors ----
    @classmethod
    def from_long(cls, df: pd.DataFrame, name: str = "portfolio",
                  params: dict | None = None,
                  normalize: bool = True) -> "Portfolio":
        """Long format: columns date, ticker, weight (extra cols ignored).

        Rows are grouped per date; weights are renormalized to sum to 1
        unless normalize=False (cash remainder allowed).
        """
        need = {"date", "ticker", "weight"}
        if not need.issubset(df.columns):
            raise ValueError(f"long format needs columns {need}")
        d = df[["date", "ticker", "weight"]].copy()
        d["date"] = pd.to_datetime(d["date"])
        wide = d.pivot_table(index="date", columns="ticker",
                             values="weight", aggfunc="sum").sort_index()
        if normalize:
            sums = wide.sum(axis=1)
            wide = wide.div(sums.replace(0.0, np.nan), axis=0).fillna(0.0)
        return cls(wide, name=name, params=params)

    @classmethod
    def equal_weight(cls, tickers: list[str], dates,
                     name: str = "equal_weight") -> "Portfolio":
        w = pd.DataFrame(1.0 / len(tickers), index=pd.DatetimeIndex(dates),
                         columns=list(tickers))
        return cls(w, name=name)

    # ---- mutation (owner operations) ----
    def append(self, date, tickers: list[str], weights: list[float],
               normalize: bool = True) -> None:
        """Add/replace one rebalance row."""
        d = pd.Timestamp(date)
        row = pd.Series(0.0, index=self.weights.columns.union(
            pd.Index(tickers)), dtype=float)
        for t, wt in zip(tickers, weights):
            row[str(t)] += float(wt)
        if normalize:
            s = row.sum()
            if s > 0:
                row = row / s
        self.weights.loc[d] = row.reindex(self.weights.columns)
        self.weights = self.weights.sort_index()

    def set_param(self, key: str, value: str) -> None:
        self.params[str(key)] = str(value)

    def delete_param(self, key: str) -> None:
        self.params.pop(str(key), None)

    # ---- persistence ----
    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        long = self.to_long()
        long.to_parquet(path, index=False)
        meta_path = path.with_suffix(".params.json")
        meta_path.write_text(json.dumps(
            {"name": self.name, "params": self.params}, indent=2))
        return path

    @classmethod
    def load(cls, path: str | Path) -> "Portfolio":
        path = Path(path)
        long = pd.read_parquet(path)
        meta_path = path.with_suffix(".params.json")
        meta = {}
        name = path.stem
        if meta_path.exists():
            data = json.loads(meta_path.read_text())
            meta = data.get("params", {})
            name = data.get("name", name)
        return cls.from_long(long, name=name, params=meta, normalize=False)

    def to_long(self) -> pd.DataFrame:
        arr = self.weights.to_numpy(dtype=float)
        di, ti = np.nonzero(arr != 0.0)
        out = pd.DataFrame({
            "date": self.weights.index.to_numpy()[di],
            "ticker": [str(c) for c in self.weights.columns[ti]],
            "weight": arr[di, ti],
        })
        return out

    # ---- analytics ----
    def daily_returns(self, prices: pd.DataFrame) -> pd.Series:
        """Daily portfolio returns with buy-and-hold drift between rebalances.

        Weights formed at rebalance date t are applied from t+1 onward
        (no look-ahead); holdings drift with relative price moves until
        the next rebalance row.
        """
        idx = pd.DatetimeIndex(prices.index)
        cols = self.weights.columns.intersection(prices.columns)
        rets = prices[cols].pct_change().to_numpy(dtype=float)
        W = np.zeros((len(idx), len(cols)))
        wdf = self.weights[cols]
        rb_positions = [int(idx.searchsorted(d)) for d in wdf.index]
        col_pos = {c: j for j, c in enumerate(cols)}
        for k, d in enumerate(wdf.index):
            # positions formed at d trade at its close; they earn from d+1
            p = min(rb_positions[k] + 1, len(idx))
            row = wdf.loc[d].fillna(0.0).to_numpy(dtype=float)
            end = (min(rb_positions[k + 1] + 1, len(idx))
                   if k + 1 < len(rb_positions) else len(idx))
            if p >= end:
                continue
            # simulate drift within the segment
            seg_rets = rets[p:end]
            w_run = row / row.sum() if row.sum() > 0 else row * 0.0
            for i in range(seg_rets.shape[0]):
                r = np.nan_to_num(seg_rets[i])
                W[p + i] += w_run
                w_run = w_run * (1 + r)
                tot = w_run.sum()
                if tot > 0:
                    w_run = w_run / tot
        port = np.nansum(W * np.nan_to_num(rets), axis=1)
        return pd.Series(port, index=idx, name=self.name)

    def turnover_series(self) -> pd.Series:
        """One-way turnover at each rebalance (fraction sold)."""
        wnz = self.weights.fillna(0.0)
        rows = {}
        prev = None
        for d, row in wnz.iterrows():
            cur = set(row[row > 0].index)
            if prev is not None and prev:
                rows[d] = len(cur - prev) / len(prev)
            else:
                rows[d] = float("nan")
            prev = cur
        return pd.Series(rows, name="one_way_turnover").rename_axis("date")

    def summary(self, prices: pd.DataFrame, benchmark: pd.DataFrame | None = None
                ) -> dict:
        """Performance report plus turnover; optional benchmark comparison."""
        rets = self.daily_returns(prices)
        eq = (1 + rets.fillna(0)).cumprod()
        rep = performance_report(eq)
        to = self.turnover_series()
        rep["avg_one_way_turnover"] = float(np.nanmean(to.to_numpy()))
        rep["sharpe"] = sharpe(rets)
        out: dict = {"metrics": rep}
        if benchmark is not None and not benchmark.empty:
            bcols = benchmark.columns.intersection(prices.columns)
            brets = prices[bcols].reindex(prices.index).pct_change().mean(axis=1)
            beq = (1 + brets.fillna(0)).cumprod()
            brep = performance_report(beq)
            active = rets.fillna(0) - brets.fillna(0)
            out["benchmark_metrics"] = brep
            out["active_return_annualized"] = float(active.mean() * 252)
            out["tracking_error_annualized"] = float(active.std() * np.sqrt(252))
            ir = active.std()
            out["information_ratio"] = float(active.mean() / ir * np.sqrt(252)) \
                if ir and ir > 0 else float("nan")
        return out
