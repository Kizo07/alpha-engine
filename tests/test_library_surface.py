"""Library import surface other projects depend on (report-forge,
Concentration_Research v1-v3, concentration-econophysics, quantflow skill).

* every name the pre-v2 ``viz.py`` module exposed stays importable from the
  ``alpha_engine.viz`` facade, and the figure builders stay pure (no I/O);
* ``backtest/metrics.py`` stays loadable by file path (no package imports).
"""
from __future__ import annotations

import ast
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

PKG = ROOT / "src" / "alpha_engine"

# alpha_engine.viz module namespace at 3d1f140 (before the package split)
VIZ_NAMES = """
LEDGER_DARK LEDGER_LIGHT PAGE_CSS QUANTFLOW_DARK QUANTFLOW_LIGHT
QUANTFLOW_THEMES STUDIO_WHITE THEME _DOMAIN_TRACES _EXPORT_LOCK _KALEIDO
_ensure_kaleido_server _flatten_metrics _fmt _heat_labels _kaleido_major
_pal _per_label _rgba _seq_colors _slabel _stamp_png _styled _template_for
_trace_kind _write_image _xval apply_quantflow assemble_report
attribution_bars backtest_report_figs brinson_effects build_report caption
coef_intervals comps_bars corr_heatmap coverage dataframe_table
distribution_box equity_drawdown event_timeline factor_report_figs
figure_digest financials_trend fmt_bps fmt_mult fmt_pct ic_decay ic_series
metrics_markdown metrics_table mix_area portfolio_report_figs price_levels
price_technicals quantflow_template quantile_wealth radar_profile
reports_dir returns_dist risk_decomposition rolling_risk save_figure
scatter_xy scenario_fan seasonality_grid sector_allocation
single_name_report_figs stamp treemap_weights unique_png_path
waterfall_bridge weights_donut
""".split()

# modules of the pure layer may only import these (no config/catalog/os/IO)
PURE_IMPORTS = {"__future__", "datetime", "numpy", "pandas", "plotly"}


def test_viz_facade_complete_and_builders_pure():
    from alpha_engine import viz

    missing = [n for n in VIZ_NAMES if not hasattr(viz, n)]
    assert not missing, f"viz facade lost names: {missing}"
    for n in viz.__all__:
        assert hasattr(viz, n), n

    pure = [PKG / "viz" / "theme.py", PKG / "viz" / "fmt.py",
            *sorted((PKG / "viz" / "figures").glob("*.py"))]
    for path in pure:
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                if node.level:          # package-relative: theme/fmt/figures
                    assert (node.module or "").split(".")[0] in (
                        "", "theme", "fmt", "equity", "exhibits",
                        "portfolio", "tearsheet"), (path.name, node.module)
                    continue
                mods = [node.module or ""]
            elif isinstance(node, ast.Call) and getattr(
                    node.func, "id", None) == "open":
                raise AssertionError(f"{path.name} opens a file")
            else:
                continue
            for m in mods:
                assert m.split(".")[0] in PURE_IMPORTS, (path.name, m)


def test_backtest_metrics_importable_by_path():
    spec = importlib.util.spec_from_file_location(
        "ae_metrics_by_path", PKG / "backtest" / "metrics.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    import pandas as pd
    eq = pd.Series([1.0, 1.1, 1.05, 1.2],
                   index=pd.bdate_range("2024-01-01", periods=4))
    rep = mod.performance_report(eq)
    assert rep["n_days"] == 4 and rep["max_drawdown"] < 0
