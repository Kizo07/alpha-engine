# F17 — momentum backtest divergence across engines (investigation)

Investigation only; no production code changed. Reproduced with
`tests/golden/f17_investigate.py` (frozen store `data_golden`, uv env, ~8 s);
the script needs vectorbt, which v2 P3a removed, so it was deleted with it
-- recover it from git (`git show 3d1f140:tests/golden/f17_investigate.py`)
in an env that still has vectorbt.

Setup: cross-sectional momentum, lookback 126, top 20, monthly (`ME`)
rebalance, start 2015-01-01, snapshot basis (current 503 constituents),
fees 5 bps. Window 2015-01-01 .. 2026-11-13, 3016 rows; the first rebalance
with a defined 126-day score is 2015-07-31.

## Results

| Engine | CAGR | Sharpe | MaxDD | Total return | Notes |
|---|---|---|---|---|---|
| `vectorbt_runner.run_cross_sectional_momentum` (MCP `run_momentum_backtest`, CLI `demo`, backtest reports) | **58.0 %** | 1.14 | −45.9 % | 237.9× | holds **at most 1 name** |
| `run_weighted(prices, runner weights, fees)` | 38.65 % | 1.23 | −36.9 % | 49.0× | constant 1/N, fee as mean-turnover drag |
| `run_weighted(..., fees=0)` | 39.28 % | 1.25 | −36.9 % | 51.7× | |
| `kernels.run_sweep` (CPU, 126/20) | 41.66 % | 1.28 | −36.9 % | — | no fees; CAGR over invested days only |
| Hand A: constant 1/N, no fee | 39.28 % (41.66 % invested-days) | 1.25 | −36.9 % | 51.7× | equals `run_weighted` no-fee and the kernel exactly |
| Hand A: constant 1/N, 5 bps on \|Δw\| | 38.66 % | 1.23 | −36.9 % | 49.0× | |
| Hand B: equal weight at rebalance, drift between, no fee | 38.13 % | 1.22 | −36.9 % | 46.7× | |
| **Hand B: equal weight at rebalance, drift between, 5 bps on traded notional** | **37.49 %** (39.75 % invested-days) | 1.20 | −36.9 % | 44.2× | **reference** |
| vectorbt `from_orders(size_type="targetpercent", call_seq="auto")` on the same schedule | 37.50 % | 1.20 | −36.9 % | 44.2× | independent confirmation of Hand B |

The selection itself is not the problem: the runner's exported weights pick
the same 20 names as the hand reference on 100 % of rebalance dates, and all
engines use the same timing (decide on the close of the last trading day of
the month, earn from the next session through the next rebalance session
inclusive).

## Mechanism

### 1. vectorbt runner is a single-stock strategy, not equal-weight top-N

`src/alpha_engine/backtest/vectorbt_runner.py:91-102`:

```python
pf = vbt.Portfolio.from_signals(close=close, entries=entries, exits=exits,
    size=np.inf, cash_sharing=True, fees=fees, freq="1D", group_by=True,
    init_cash=1_000_000, log=False)
```

* `size=np.inf` means "buy as much as available cash allows" per entry
  order. With `cash_sharing=True, group_by=True` all columns share one cash
  pool and orders are processed in column (alphabetical) order. The first
  selected ticker in column order spends all the cash; the other 19 entry
  orders find zero cash and are silently skipped. On 2015-07-31 the 20
  selected names were funded as `{"AMZN": 999,500.25}` — everything into
  AMZN, the alphabetically first one.
* Entries for a name already held are ignored (`accumulate=False`), and
  exits are only signalled for names dropped from the top 20
  (`vectorbt_runner.py:72-74`). So the single position is held until it
  falls out of the top 20; its proceeds then go to whichever new entry is
  first in column order.
* Measured over the 2870 sessions after the first rebalance: names held
  min 0 / median 1 / **max 1**, largest position = 100 % of the book on
  2825 sessions, 79 orders in 11 years (a rebalanced equal-weight top-20 book
  places on the order of a hundred-plus orders per year). The intended weights the function *exports*
  (`vectorbt_runner.py:80-82`, median 20 names) are never what the equity
  curve trades.
* The 58 % CAGR (and the PIT-from-2010 run reaching $1M → ~$1.2B, golden
  case `mcp.run_momentum_backtest.pit_2010`) is the luck of a concentrated
  one-name momentum chain, not the strategy the
  docstrings describe ("buy the top_n tickers ..., equal weight").
* The reported `turnover` (0.0356/day) is computed from the exported
  weights, so it describes a different portfolio than the equity curve.

### 2. `run_weighted` vs the kernel: same strategy, different accounting

Both hold constant 1/N weights between rebalances (no intra-month drift) and
use identical timing (`run_weighted`: `weights.shift(1)`,
`vectorbt_runner.py:137`; kernel: `t in range(t0 + 1, t1)` with
`t1 = rb[r+1] + 1`, `kernels.py:61,85`). With fees off, `run_weighted`
equals Hand A to the last digit (total return 51.7186×). The 3-point gap to
the kernel is entirely accounting:

* **CAGR denominator.** `metrics.cagr` annualises over `len(equity)/252`
  of the full window, including the ~6-month warm-up before the first
  rebalance (`metrics.py:50-58`). The kernel counts only invested days
  (`n_days`, `kernels.py:98,106`). Hand A over invested days = 41.6608 %,
  identical to the kernel's 41.6608 %; over the full window = 39.28 %.
* **Fees.** The kernel charges none. `run_weighted` subtracts
  `mean_daily_turnover × fees` from *every* day (`vectorbt_runner.py:138-139`)
  — the same total cost spread evenly, rather than charged on rebalance
  days (38.65 % vs 38.66 % for exact per-rebalance costs: negligible here).
* Minor: `run_weighted` returns its equity rounded to 2 decimals on a 1.0
  base (`.round(2)`, `vectorbt_runner.py:143`), so the exported curve has
  ~0.5 % quantisation error early on (metrics are computed before rounding
  and are unaffected). The kernel also uses `fastmath=True` and population
  variance (`ssq/n - mean²`) for vol/Sharpe; immaterial at this precision.

### 3. Constant-weight vs drift

Neither `run_weighted` nor the kernel models drift: they rebalance back to
1/N every day. A real equal-weight top-N book is set to 1/N at each monthly
rebalance and drifts until the next (Hand B; confirmed by vectorbt
`from_orders(..., size_type="targetpercent")`). Here drift costs ~1.2 pt of
CAGR (38.13 % vs 39.28 % without fees).

## Correct reference number

Equal-weight top-20 by 126-day momentum, monthly rebalance on the close,
buy-and-hold drift between rebalances, 5 bps on traded notional, snapshot
universe, 2015-01-01 .. 2026-11-13, CAGR under the engine's
`performance_report` convention (full window, `len/252` years):

**CAGR ≈ 37.5 %** (Sharpe 1.20, max drawdown −36.9 %, 44.2× total return;
39.75 % if annualised over invested days only).

If the unified engine keeps the constant-weight (daily re-levelled)
convention of `run_weighted`/kernels, the matching figure is 38.66 % (with
fees). Choose one convention explicitly when F17 is fixed: the owner-approved
semantics is "equal-weight top-N", and Hand B is the standard reading. The
intended-diff register entry `F17-momentum-runner-equal-weight`
(`tests/golden/INTENDED_DIFFS.yaml`) covers the resulting changes to the
momentum backtest, `demo`, and backtest-report golden cases.

## Related observations (not fixed; recorded in the corpus)

* `cross_section_returns(days=N)` ignores the horizon: it always compares the
  last two store dates and labels the result `ret_Nd`
  (`mcp.cross_section_returns.filtered_latest`).
* `cross_section_returns(date=..., universe=...)` fails with a DuckDB
  parameter-count error (the ticker filter is inlined twice but bound once;
  `mcp.cross_section_returns.filtered_dated`).
* `optimize_skfolio` raises `TypeError: objective_function must be of type
  ObjectiveFunction` in **both** envs (skfolio 0.20.2 and 1.0.5;
  `lib.optimize_skfolio.store_10`).
* `run_factor_analysis(sector_neutralize=True, universe_basis="snapshot")`
  fails with "groups missing tickers" for names without a snapshot sector.
* `ml_signal_scores` splits `features` on commas, so DSL expressions with
  function arguments (`@mavg(CLOSE, 1y)`) cannot be used as features.
* `risk_decompose` with both `holdings_uri` and `returns_uri` silently uses
  the holdings (exclusivity is caller-guaranteed, not enforced).
* `alpha-engine factors list` row order is non-deterministic for factor ids
  that exist at two frequencies (`ORDER BY 1` only).
