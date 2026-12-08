# Golden corpus: uv env vs conda env

Recorded 2026-11-17 at HEAD d955070 (plus the `ALPHA_ENGINE_DATA_DIR`
override only), frozen clock 2026-11-17T12:00:00-06:00, frozen store
`data_golden`. Regenerate the table with
`.venv/bin/python tests/golden/envdiff.py` (default tolerances rel 1e-9 /
abs 1e-12, intended-diff register not applied).

| | uv (`.venv`, cron/CLI) | conda (`alpha_engine`, MCP) |
|---|---|---|
| python | 3.13.14 | 3.12.13 |
| plotly / kaleido | 5.24.1 / 0.2.1 | 6.9.0 / 1.4.0 |
| skfolio | 1.0.5 | 0.20.2 |
| fastmcp / mcp | 4.0.5 / 2.2.0 | 4.1.0 / 2.3.0 |
| numpy / scipy / cvxpy / polars | 2.5.3 / 1.18.1 / 1.9.3 / 1.44.2 | 2.5.4 / 1.18.0 / 1.9.2 / 1.42.1 |
| full record run | 84 s | 99 s (Chromium per PNG export) |

Both corpora are self-consistent (a second `record.py --check` run in each
env reproduced every case exactly).

## Summary

**140 / 159 cases are identical; 19 differ, all in plotly figure
serialisation or HTML report size.** No numeric engine output differs
between the environments at rel 1e-9: every data read, backtest, sweep
(including CUDA), factor analysis, ML score, optimizer, attribution, risk
model, spark contract payload/error, CLI stdout (except report `size_kb`) and
the full `tools/list` schema (27 tools) are identical. PNG exports have the
same pixel dimensions and QuantFlow text chunks in both envs (pixels not
compared).

| case(s) | #diffs | what differs | magnitude | cause |
|---|---|---|---|---|
| `mcp.chart_bars.basic`, `.signed`, `mcp.chart_fan.basic`, `mcp.chart_fundamentals.aapl`, `lib.viz.distribution_box`, `lib.viz.equity_drawdown`, `lib.viz.event_timeline`, `lib.viz.risk_decomposition` | 2 each | `layout.template.data`: `heatmapgl` entry (plotly 5) vs `scattermap` entry (plotly 6) | structural, default-template only | plotly 6 dropped `heatmapgl` and added `scattermap` to the built-in `plotly` base template that the themed templates extend. Theme colours/fonts identical. |
| `mcp.chart_price.aapl_line_default`, `.msft_candles_window`, `lib.viz.price_technicals` | 6 | template entry as above + 4 × rolling-indicator warm-up values `null` (plotly 5) vs `NaN` (plotly 6) | representation only | plotly 6 serialises numpy arrays as typed `bdata` (NaN kept as NaN); plotly 5 writes JSON `null`. Same numbers. |
| `lib.viz.price_technicals_ohlc`, `lib.viz.rolling_risk` | 4 / 14 | NaN vs `null` in warm-up values | representation only | as above |
| `mcp.render_report.factor_pit_2012`, `.portfolio_full` | 9 | 4 figures × template entry + HTML `size_kb` | size −14 % / −2 % | template + plotly 6 base64 `bdata` arrays in HTML are more compact than plotly 5 decimal lists |
| `mcp.render_report.single_name_png` | 5 | NaN vs `null` in 4 traces + `size_kb` | −15 % | as above |
| `mcp.render_report.backtest_2015_dark`, `cli.report_backtest`, `cli.report_single_name` | 1 | HTML `size_kb` only | −7 % … −13 % | plotly 6 `bdata` encoding |

## Notable non-differences

* `optimize_skfolio` (library API used by other projects) raises
  `TypeError: objective_function must be of type ObjectiveFunction` in
  **both** envs — it is broken independently of the env choice
  (`lib.optimize_skfolio.store_10`).
* `skfolio`-backed HRP in `optimize_portfolio` is identical across 0.20.2 and
  1.0.5.
* Pydantic argument-validation messages are identical (both pydantic 2.13).
* `statsmodels` is installed only in conda; nothing on the recorded surfaces
  needs it.

## Implication for env unification

Moving the MCP server from conda to the uv env changes **no numbers**. The
only observable changes are (a) figure JSON from plotly 5 → 6 if the uv env
is upgraded to plotly 6/kaleido 1 (template entries, NaN encoding, smaller
HTML), or none at all if the MCP simply adopts the uv env's plotly 5/kaleido
0.2.1, and (b) PNG export speed (kaleido 0.2.1 in-process server is much
faster than per-export Chromium; cf. F11). The golden corpus for parity is
`corpus/uv`; if plotly is bumped to 6 in the uv env, the 19 cases above are
the expected diff set (register them in `INTENDED_DIFFS.yaml`, field globs
`result.*figure*.layout.template.data*`, `*.y*`, `*size_kb`).
