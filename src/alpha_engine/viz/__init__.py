"""Research chart builders + HTML report assembler (plotly-based).

``alpha_engine.viz`` is a facade over the package below; every name the
pre-v2 ``viz.py`` module exposed is importable from here (themes,
``apply_quantflow``, ``save_figure``, ``assemble_report``, all builders,
the formatting helpers). Downstream projects (report-forge,
Concentration_Research, concentration-econophysics, the quantflow
quant-desk skill) import it; keep the facade complete.

  * ``viz.theme``     palettes (QUANTFLOW_*, LEDGER_*, STUDIO_WHITE),
                      plotly templates, shared styling, provenance stamp
  * ``viz.fmt``       number formatting (fmt_pct / fmt_bps / fmt_mult)
  * ``viz.figures``   pure figure builders (data in -> Figure out, no I/O)
  * ``viz.render``    PNG export (kaleido, persistent server), HTML report
                      assembly, collision-free artifact names
  * ``viz.reports``   engine-wired reports (load data, run, build, write)

The QUANTFLOW_DARK / QUANTFLOW_LIGHT palettes are the canonical visual
identity shared with report-forge's portfolio themes (gold + teal on
near-black / warm paper). Use apply_quantflow() or theme="quantflow-dark"
so engine charts match flagship reports with no per-run restyling.

Reports are written under <data_dir>/reports by default.
"""
from __future__ import annotations

from . import figures, fmt, render, reports, theme  # noqa: F401
from .figures import *  # noqa: F401,F403
from .figures import __all__ as _FIGURES
from .figures.exhibits import _heat_labels  # noqa: F401
from .figures.portfolio import _per_label  # noqa: F401
from .fmt import (_flatten_metrics, _fmt, _slabel, fmt_bps,  # noqa: F401
                  fmt_mult, fmt_pct)
from .render import (_EXPORT_LOCK, _KALEIDO, PAGE_CSS,  # noqa: F401
                     _ensure_kaleido_server, _kaleido_major, _stamp_png,
                     _write_image, assemble_report, chrome_path,
                     figure_digest, reports_dir, save_figure,
                     unique_png_path)
from .reports import (backtest_report_figs, build_report,  # noqa: F401
                      factor_report_figs, portfolio_report_figs,
                      single_name_report_figs)
from .theme import (_DOMAIN_TRACES, LEDGER_DARK, LEDGER_LIGHT,  # noqa: F401
                    QUANTFLOW_DARK, QUANTFLOW_LIGHT, QUANTFLOW_THEMES,
                    STUDIO_WHITE, THEME, _pal, _rgba, _seq_colors, _styled,
                    _template_for, _trace_kind, _xval, apply_quantflow,
                    caption, quantflow_template, stamp)

__all__ = sorted(_FIGURES + [
    "LEDGER_DARK", "LEDGER_LIGHT", "PAGE_CSS", "QUANTFLOW_DARK",
    "QUANTFLOW_LIGHT", "QUANTFLOW_THEMES", "STUDIO_WHITE", "THEME",
    "apply_quantflow", "assemble_report", "backtest_report_figs",
    "build_report", "caption", "chrome_path", "factor_report_figs",
    "figure_digest", "fmt_bps", "fmt_mult", "fmt_pct",
    "portfolio_report_figs",
    "quantflow_template", "reports_dir", "save_figure",
    "single_name_report_figs", "stamp", "unique_png_path",
])
