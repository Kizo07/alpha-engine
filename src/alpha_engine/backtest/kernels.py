"""Numba kernels: the one cross-sectional momentum engine + parameter sweeps.

Strategy semantics (owner-approved, F17) shared by every momentum entry
point -- ``engine.run_cross_sectional_momentum`` (MCP
``run_momentum_backtest``, CLI ``demo``, backtest reports), the sweep
(MCP ``run_param_sweep``, CLI ``sweep``) and, for explicit weight
schedules, ``engine.run_weighted``:

  * Decide on the close of each rebalance session ``t0``: rank names that
    are valid (member and priced) at ``t0`` and ``t0 - lookback`` by
    trailing return ``P[t0] / P[t0 - lookback] - 1`` and pick the top-N
    (ties -> lowest column index, i.e. ``nlargest(keep="first")``).
  * Trade to equal weight 1/n at that close. Fees are charged on the
    traded notional ``fees * sum_j |w_target_j - w_drifted_j|`` and
    deducted from equity at ``t0``.
  * Hold buy-and-hold between rebalances: positions drift with their
    returns from ``t0 + 1`` through the next rebalance session inclusive.
    A held name with no valid price on a day earns 0 that day.
  * No selection possible (warm-up / empty cross-section): keep the
    current book (cash before the first selection). The final session
    never trades.
  * Metrics are taken over the full requested window (warm-up included),
    matching ``metrics.performance_report``: CAGR over ``len(equity)/252``
    years, Sharpe/vol from daily equity returns (ddof=1), max drawdown of
    the equity path.

CPU (float64) is the default everywhere and agrees with the runner to
floating-point precision. CUDA (float32 inputs, float64 accumulators) is
used only when explicitly requested (``use_gpu=True``) and is
screening-grade; the compiled CUDA kernel is cached per process.
"""
from __future__ import annotations

import math

import numpy as np

try:
    from numba import njit, prange
    _HAVE_NUMBA = True
except Exception:                                    # pragma: no cover
    _HAVE_NUMBA = False

_MAX_NAMES = 4096   # private-buffer ceiling (covers full US universes)
_MAX_TOPK = 256


def _require_numba() -> None:
    if not _HAVE_NUMBA:                              # pragma: no cover
        raise RuntimeError("numba is required for backtest kernels")


if _HAVE_NUMBA:

    @njit(cache=True)
    def _select_topk(P, valid, t0, base, top_k, scores, chosen):
        """Top-k names by P[t0]/P[base]-1 among names valid at both dates.
        Fills `chosen[:taken]` (descending score); returns `taken`."""
        n_names = P.shape[1]
        for j in range(n_names):
            if valid[t0, j] and valid[base, j]:
                scores[j] = P[t0, j] / P[base, j] - 1.0
            else:
                scores[j] = -np.inf
        taken = 0
        for _ in range(top_k):
            best = -np.inf
            bi = -1
            for j in range(n_names):
                if scores[j] > best:
                    best = scores[j]
                    bi = j
            if bi < 0:
                break
            chosen[taken] = bi
            taken += 1
            scores[bi] = -np.inf
        return taken

    @njit(cache=True)
    def momentum_path(P, rets, valid, rb_idx, lookback, top_k, fees,
                      equity, sel):
        """Equal-weight top-k momentum book with drift and turnover fees.

        P: (T, N) prices (NaN where invalid); rets: (T, N) daily simple
        returns (0 where unavailable); valid: (T, N) bool. Writes the
        equity path (start 1.0) into `equity` (T,) and the selection per
        rebalance into `sel` (n_rb, top_k), -1 padded (all -1 when nothing
        was selectable). A selection on the final session is recorded but
        not traded."""
        T, N = P.shape
        n_rb = rb_idx.shape[0]
        scores = np.empty(N, np.float64)
        chosen = np.empty(top_k, np.int64)
        held = np.empty(top_k, np.int64)
        val = np.zeros(top_k, np.float64)   # market value per held name
        n_held = 0
        cash = 1.0
        for r in range(n_rb):
            for k in range(top_k):
                sel[r, k] = -1
        r = 0
        while r < n_rb and rb_idx[r] < 0:
            r += 1
        equity[0] = 1.0
        for t in range(T):
            if t > 0:
                eq = cash
                for k in range(n_held):
                    j = held[k]
                    if valid[t, j]:
                        val[k] *= 1.0 + rets[t, j]
                    eq += val[k]
                equity[t] = eq
            # rebalance at the close of t; the final session only records
            # its selection (there is no later session to trade into)
            while r < n_rb and rb_idx[r] < t:
                r += 1
            if r < n_rb and rb_idx[r] == t:
                if t >= lookback:
                    taken = _select_topk(P, valid, t, t - lookback, top_k,
                                         scores, chosen)
                    if taken > 0 and t == T - 1:
                        for c in range(taken):
                            sel[r, c] = chosen[c]
                    elif taken > 0:
                        eq = equity[t]
                        target = 1.0 / taken
                        traded = 0.0
                        # sold / resized names
                        for k in range(n_held):
                            w_old = val[k] / eq if eq != 0.0 else 0.0
                            keep = False
                            for c in range(taken):
                                if chosen[c] == held[k]:
                                    keep = True
                                    break
                            traded += abs((target if keep else 0.0) - w_old)
                        # new names
                        for c in range(taken):
                            new = True
                            for k in range(n_held):
                                if held[k] == chosen[c]:
                                    new = False
                                    break
                            if new:
                                traded += target
                        eq = eq * (1.0 - fees * traded)
                        equity[t] = eq
                        for c in range(taken):
                            held[c] = chosen[c]
                            val[c] = eq * target
                            sel[r, c] = chosen[c]
                        n_held = taken
                        cash = 0.0
                r += 1

    @njit(cache=True)
    def weighted_path(rets, W, is_rb, fees, equity):
        """Explicit target-weight schedule with drift and turnover fees.

        W: (T, N) target weights; a rebalance happens at the close of every
        session flagged in `is_rb` (the target row changed). Between
        rebalances positions drift; unallocated weight is cash (0 return).
        Same timing/fee convention as `momentum_path`."""
        T, N = W.shape
        val = np.zeros(N, np.float64)
        cash = 1.0
        equity[0] = 1.0
        for t in range(T):
            if t > 0:
                eq = cash
                for j in range(N):
                    if val[j] != 0.0:
                        val[j] *= 1.0 + rets[t, j]
                        eq += val[j]
                equity[t] = eq
            if is_rb[t] and t < T - 1:
                eq = equity[t]
                traded = 0.0
                for j in range(N):
                    w_old = val[j] / eq if eq != 0.0 else 0.0
                    traded += abs(W[t, j] - w_old)
                eq = eq * (1.0 - fees * traded)
                equity[t] = eq
                alloc = 0.0
                for j in range(N):
                    val[j] = eq * W[t, j]
                    alloc += W[t, j]
                cash = eq * (1.0 - alloc)

    @njit(cache=True)
    def sma_cross_path(open_, close, fast_ma, slow_ma, start, cash0,
                       commission, size_frac, equity, stats):
        """Single-asset long/flat signal book in whole units.

        Signal on the close of bar i (fast > slow: enter when flat;
        fast < slow: exit when long); the order fills at the open of
        i + 1. An entry buys int(size_frac * equity // (open * (1 + c)))
        units; `commission` is charged on entry and exit notional. Equity
        is marked at each close from bar `start` (earlier bars carry the
        starting cash). stats <- [closed trades, winning trades] (a
        trade's P&L includes both commissions; an open position at the
        end is not counted)."""
        T = close.shape[0]
        cash = cash0
        units = 0
        entry = 0.0
        pending = 0          # 1 = buy at next open, -1 = close at next open
        n_closed = 0
        wins = 0
        for i in range(T):
            equity[i] = cash0
        for i in range(start, T):
            px = open_[i]
            if pending == 1:
                apc = px + (abs(size_frac) * px * commission) / abs(size_frac)
                avail = cash if cash > 0.0 else 0.0
                u = int((avail * 1.0 * abs(size_frac)) // apc)
                if u > 0 and not (u * apc > avail * 1.0):
                    units = u
                    entry = px
                    cash -= u * px * commission
            elif pending == -1:
                cash += units * (px - entry) - units * px * commission
                pnl = units * (px - entry) - (units * px * commission
                                              + units * entry * commission)
                n_closed += 1
                if pnl > 0:
                    wins += 1
                units = 0
            pending = 0
            # mark-to-market as close * units - cost basis (the
            # backtesting.py association, bit-for-bit)
            eq = cash + (close[i] * units - units * entry) if units \
                else cash
            if eq <= 0.0:                    # out of money: liquidate, stop
                for k in range(i, T):
                    equity[k] = 0.0
                if units:
                    n_closed += 1
                    units = 0
                break
            equity[i] = eq
            if fast_ma[i] > slow_ma[i] and units == 0:
                pending = 1
            elif fast_ma[i] < slow_ma[i] and units != 0:
                pending = -1
        stats[0] = n_closed
        stats[1] = wins

    @njit(cache=True)
    def path_metrics(equity, out):
        """[cagr, vol, sharpe, max_drawdown] of an equity path, with the
        conventions of metrics.performance_report (full window)."""
        T = equity.shape[0]
        out[:] = np.nan
        if T < 2:
            return
        total = equity[T - 1] / equity[0]
        years = T / 252.0
        if total > 0:
            out[0] = total ** (1.0 / years) - 1.0
        n = T - 1
        mean = 0.0
        for t in range(1, T):
            mean += equity[t] / equity[t - 1] - 1.0
        mean /= n
        ss = 0.0
        for t in range(1, T):
            d = equity[t] / equity[t - 1] - 1.0 - mean
            ss += d * d
        if n > 1:
            sd = math.sqrt(ss / (n - 1))
            out[1] = sd * math.sqrt(252.0)
            if sd > 0:
                out[2] = mean / sd * math.sqrt(252.0)
        peak = equity[0]
        mdd = 0.0
        for t in range(T):
            if equity[t] > peak:
                peak = equity[t]
            dd = equity[t] / peak - 1.0
            if dd < mdd:
                mdd = dd
        out[3] = mdd

    @njit(cache=True, parallel=True)
    def sweep_cpu(P, rets, valid, rb_idx, lookbacks, topns, fees):
        n_l = lookbacks.shape[0]
        n_k = topns.shape[0]
        T = P.shape[0]
        n_rb = rb_idx.shape[0]
        res = np.full((n_l * n_k, 4), np.nan)
        for g in prange(n_l * n_k):
            li = g // n_k
            ki = g % n_k
            k = int(topns[ki])
            eq = np.empty(T, np.float64)
            sel = np.empty((n_rb, k), np.int64)
            momentum_path(P, rets, valid, rb_idx, int(lookbacks[li]), k,
                          fees, eq, sel)
            buf = np.empty(4, np.float64)
            path_metrics(eq, buf)
            for m in range(4):
                res[g, m] = buf[m]
        return res.reshape(n_l, n_k, 4)


def prepare_panel(prices, membership=None):
    """(P, rets, valid) arrays for the kernels from a wide price frame.

    `membership` (bool dates x tickers) masks non-member cells to NaN
    (after any caller-side ffill), so masked names can neither be ranked
    nor earn returns while masked."""
    if membership is not None:
        aligned = membership.reindex(index=prices.index,
                                     columns=prices.columns)
        aligned = aligned.fillna(False).astype(bool)
        prices = prices.where(aligned)
    P = np.ascontiguousarray(prices.to_numpy(dtype=np.float64))
    valid = np.isfinite(P) & (P > 0)
    rets = np.zeros_like(P)
    with np.errstate(divide="ignore", invalid="ignore"):
        rets[1:] = P[1:] / P[:-1] - 1.0
    rets[~np.isfinite(rets)] = 0.0
    return P, rets, valid


def rebalance_positions(index, freq: str = "ME") -> np.ndarray:
    """Row positions of the rebalance sessions (last weekday per period)."""
    import pandas as pd

    from ..indicators import rebalance_dates
    idx = pd.DatetimeIndex(index)
    dates = rebalance_dates(idx, freq=freq)
    return np.asarray(idx.get_indexer(dates), dtype=np.int64)


def run_sweep(prices, lookbacks: list[int], topns: list[int],
              rebalance_idx: np.ndarray | None = None,
              use_gpu: bool | None = None,
              membership=None, fees: float = 0.0) -> dict:
    """Evaluate a momentum parameter grid; one row per (lookback, top_n).

    Returns {"results": DataFrame indexed by (lookback, top_n) with
    cagr/vol/sharpe/max_drawdown, "device": "cpu"|"cuda"}. Same strategy
    and metric conventions as `run_cross_sectional_momentum` (see module
    docstring); `fees` is the per-unit traded-notional cost (default 0).

    CPU unless `use_gpu=True` is passed explicitly: GPU detection creates
    a CUDA context, so it never happens implicitly. A failed CUDA run
    falls back to CPU.
    """
    import pandas as pd

    P, rets, valid = prepare_panel(prices, membership)
    T, N = P.shape
    if N < 2 or T < 60:
        raise ValueError("price matrix too small for a sweep")
    if N > _MAX_NAMES:
        raise ValueError(f"sweep supports up to {_MAX_NAMES} names")
    lb = np.asarray(sorted(int(x) for x in lookbacks), dtype=np.int64)
    kn = np.asarray(sorted(int(x) for x in topns), dtype=np.int64)
    kn = kn[(kn >= 1) & (kn <= min(_MAX_TOPK, N))]
    if lb.size == 0 or kn.size == 0:
        raise ValueError("no valid lookbacks/top_ns for this universe")

    if rebalance_idx is None:
        rebalance_idx = rebalance_positions(prices.index, "ME")
    rb = np.asarray(rebalance_idx, dtype=np.int64)
    if rb.size < 3:
        raise ValueError("need at least 3 rebalance dates")

    res = None
    device = "cpu"
    if use_gpu:
        from ..perf import gpu_available
        if gpu_available():
            try:
                res = _run_cuda(P, rets, valid, rb, lb, kn, float(fees))
                device = "cuda"
            except Exception:
                res = None
    if res is None:
        _require_numba()
        res = sweep_cpu(P, rets, valid, rb, lb, kn, float(fees))

    rows = []
    for i, l in enumerate(lb):
        for j, k in enumerate(kn):
            rows.append({
                "lookback": int(l), "top_n": int(k),
                "cagr": float(res[i, j, 0]), "vol": float(res[i, j, 1]),
                "sharpe": float(res[i, j, 2]),
                "max_drawdown": float(res[i, j, 3]),
            })
    table = pd.DataFrame(rows).set_index(["lookback", "top_n"])
    return {"results": table, "device": device}


_CUDA_KERNEL = None


def _cuda_kernel():
    """Compile the CUDA sweep kernel once per process (lazy: importing
    numba.cuda and compiling only happen on an explicit GPU request)."""
    global _CUDA_KERNEL
    if _CUDA_KERNEL is not None:
        return _CUDA_KERNEL
    from numba import cuda, float64, int64

    @cuda.jit
    def kernel(P, rets, valid, rb_idx, lookbacks, topns, fees, out):
        gid = cuda.grid(1)
        n_k = topns.shape[0]
        if gid >= lookbacks.shape[0] * n_k:
            return
        lookback = lookbacks[gid // n_k]
        top_k = topns[gid % n_k]
        T = P.shape[0]
        N = P.shape[1]
        n_rb = rb_idx.shape[0]
        scores = cuda.local.array(_MAX_NAMES, dtype=float64)
        chosen = cuda.local.array(_MAX_TOPK, dtype=int64)
        held = cuda.local.array(_MAX_TOPK, dtype=int64)
        val = cuda.local.array(_MAX_TOPK, dtype=float64)
        n_held = 0
        cash = 1.0
        prev = 1.0
        first = 1.0
        peak = 1.0
        mdd = 0.0
        rsum = 0.0
        rsq = 0.0
        r = 0
        for t in range(T):
            eq = prev
            if t > 0:
                eq = cash
                for k in range(n_held):
                    j = held[k]
                    if valid[t, j]:
                        val[k] *= 1.0 + float64(rets[t, j])
                    eq += val[k]
            while r < n_rb and rb_idx[r] < t:
                r += 1
            if r < n_rb and rb_idx[r] == t:
                if t < T - 1 and t >= lookback:
                    base = t - lookback
                    for j in range(N):
                        if valid[t, j] and valid[base, j]:
                            scores[j] = float64(P[t, j]) / float64(P[base, j]) - 1.0
                        else:
                            scores[j] = -math.inf
                    taken = 0
                    for _ in range(top_k):
                        best = -math.inf
                        bi = -1
                        for j in range(N):
                            if scores[j] > best:
                                best = scores[j]
                                bi = j
                        if bi < 0:
                            break
                        chosen[taken] = bi
                        taken += 1
                        scores[bi] = -math.inf
                    if taken > 0:
                        target = 1.0 / taken
                        traded = 0.0
                        for k in range(n_held):
                            w_old = val[k] / eq if eq != 0.0 else 0.0
                            keep = False
                            for c in range(taken):
                                if chosen[c] == held[k]:
                                    keep = True
                                    break
                            traded += abs((target if keep else 0.0) - w_old)
                        for c in range(taken):
                            new = True
                            for k in range(n_held):
                                if held[k] == chosen[c]:
                                    new = False
                                    break
                            if new:
                                traded += target
                        eq = eq * (1.0 - fees * traded)
                        for c in range(taken):
                            held[c] = chosen[c]
                            val[c] = eq * target
                        n_held = taken
                        cash = 0.0
                r += 1
            if t == 0:
                first = eq
                peak = eq
            else:
                d = eq / prev - 1.0
                rsum += d
                rsq += d * d
            if eq > peak:
                peak = eq
            dd = eq / peak - 1.0
            if dd < mdd:
                mdd = dd
            prev = eq
        n = T - 1
        total = prev / first
        out[gid, 0] = total ** (252.0 / T) - 1.0 if total > 0 else math.nan
        mean = rsum / n
        var = (rsq - n * mean * mean) / (n - 1) if n > 1 else 0.0
        if var < 0.0:
            var = 0.0
        sd = math.sqrt(var)
        out[gid, 1] = sd * math.sqrt(252.0)
        out[gid, 2] = mean / sd * math.sqrt(252.0) if sd > 0 else math.nan
        out[gid, 3] = mdd

    _CUDA_KERNEL = kernel
    return kernel


def _run_cuda(P, rets, valid, rb, lb, kn, fees):
    """GPU grid evaluation (float32 inputs, float64 accumulation)."""
    from numba import cuda

    kernel = _cuda_kernel()
    n_l, n_k = lb.shape[0], kn.shape[0]
    P32 = np.where(np.isfinite(P), P, 0.0).astype(np.float32)
    d_P = cuda.to_device(np.ascontiguousarray(P32))
    d_rets = cuda.to_device(np.ascontiguousarray(rets.astype(np.float32)))
    d_valid = cuda.to_device(np.ascontiguousarray(valid))
    d_rb = cuda.to_device(rb.astype(np.int64))
    d_lb = cuda.to_device(lb.astype(np.int64))
    d_kn = cuda.to_device(kn.astype(np.int64))
    res = cuda.device_array((n_l * n_k, 4), dtype=np.float64)
    threads = 64
    blocks = (n_l * n_k + threads - 1) // threads
    kernel[blocks, threads](d_P, d_rets, d_valid, d_rb, d_lb, d_kn,
                            np.float64(fees), res)
    cuda.synchronize()
    return res.copy_to_host().reshape(n_l, n_k, 4)
