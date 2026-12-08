"""Rendering shell: PNG export (kaleido), provenance stamps in the PNG,
collision-free artifact names and the self-contained HTML report page."""
from __future__ import annotations

import hashlib
import html
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

import plotly.graph_objects as go

from ..config import data_dir
from .theme import _trace_kind

PAGE_CSS = """
body { background:#0e1117; color:#c9d1d9; margin:0; padding:24px;
       font-family:Inter,system-ui,-apple-system,sans-serif; }
h1 { font-size:22px; font-weight:600; margin:0 0 4px 4px; }
.chart h2 { font-size:15px; font-weight:600; margin:6px 6px 2px; color:#c9d1d9; }
.meta { color:#8b949e; font-size:12px; margin:0 0 18px 4px; }
.chart { background:#161b22; border:1px solid #30363d; border-radius:10px;
         padding:6px 6px 2px; margin-bottom:20px; }
.intro { font-size:14px; line-height:1.6; max-width:900px; margin:0 0 18px 4px; }
.toc { font-size:13px; line-height:1.8; margin:0 0 20px 4px; padding-left:20px;
       color:#8b949e; }
.toc a { color:#79c0ff; text-decoration:none; }
"""


def save_figure(fig: go.Figure, path: str | Path, width: int = 1400,
                height: int = 800, scale: int = 2,
                caption_text: str | None = None) -> Path:
    """Export a figure to PNG (kaleido) for print reports.

    report-forge PDF/DOCX builds only accept local image files, so every
    exhibit bound for a flagship report goes through here. Returns the path.
    caption_text: optional as-of/source footer burned into the PNG itself
    (e.g. caption(asof, source)) so print exhibits carry provenance even
    when the surrounding prose is trimmed.

    Sizing — type is scaled for print: a 4-bar comparison never needs
    half a page, but its labels must survive it. Export tiers (layout
    width x height px @scale=2; fonts are sized for these widths, so
    shrinking the layout without shrinking the embed is what keeps type
    legible): hero/technicals/fan (multi-panel): 1500x750; standard
    single chart: 1000x650; compact (<=12 bars, donuts, single-series):
    800x520. Embed tiers in the .qmd to match: hero width=100%, standard
    width=85%, compact width=70% (or pair two compacts in
    ::: {layout-ncol=2} at width=100% of the column). Never stack more
    than two width=100% figures without intervening prose.
    """
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if caption_text:
        try:
            ink = fig.layout.font.color or "#8b949e"
        except (AttributeError, TypeError):
            ink = "#8b949e"
        # The burned-in caption needs its own clear band BELOW the x-axis
        # label zone. With the stock b=70 margin the annotation at paper
        # y<-0.05 lands inside the tick labels (15-25px gap at scale 2 =
        # ~2pt in print: reads as overlap). Reserve a 150px bottom band
        # and anchor the caption 14px above the canvas edge so clearance
        # to the axis labels is guaranteed >= ~40 layout px on every tier.
        t_cur = fig.layout.margin.t if fig.layout.margin.t is not None else 88
        b_new = max(fig.layout.margin.b or 70, 150)
        fig.update_layout(margin=dict(b=b_new))
        plot_h = max(height - t_cur - b_new, 100)
        fig.add_annotation(text=caption_text, xref="paper", yref="paper",
                           x=0.0, y=-(b_new - 14) / plot_h, yanchor="bottom",
                           showarrow=False, xanchor="left",
                           font=dict(size=14, color=ink))
    # Write to a private temp file and rename into place: concurrent
    # exports to the same name never expose a half-written PNG.
    tmp = out.with_name(f".{out.stem}.{os.getpid()}.{uuid.uuid4().hex[:8]}"
                        f"{out.suffix or '.png'}")
    try:
        _write_image(fig, tmp, width=width, height=height, scale=scale)
        _stamp_png(fig, tmp)
        os.replace(tmp, out)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return out


# PNG export engine (F11). kaleido>=1 drives a headless Chrome/Chromium
# and launches a fresh browser per write_image unless a persistent sync
# server is running (1.7 s -> ~0.1 s per export), so the first export in a
# process starts one (mathjax off: no CDN fetch; plotly.js comes from the
# installed plotly package). The sync server multiplexes one task/return
# queue, so exports are serialised by a process-wide lock (cheap with a
# warm renderer). kaleido 0.2.x (legacy) keeps its own in-process server.
_EXPORT_LOCK = threading.Lock()
_KALEIDO: dict = {"major": None, "server": False, "browser": None}

# flatpak exports of Chrome/Chromium (not on PATH under their usual names)
_FLATPAK_BROWSERS = (
    "/var/lib/flatpak/exports/bin/com.google.Chrome",
    "~/.local/share/flatpak/exports/bin/com.google.Chrome",
    "/var/lib/flatpak/exports/bin/org.chromium.Chromium",
    "~/.local/share/flatpak/exports/bin/org.chromium.Chromium",
)


def chrome_path() -> str | None:
    """Browser kaleido>=1 renders with, first found: ``BROWSER_PATH``;
    choreographer's own download (``kaleido_get_chrome``, under
    ~/.local/share/choreographer); a Chrome/Chromium on PATH or in its
    typical install location; a flatpak Chrome/Chromium export."""
    if os.environ.get("BROWSER_PATH"):
        return os.environ["BROWSER_PATH"]
    try:
        from choreographer.browsers.chromium import Chromium
        found = Chromium.find_browser(skip_local=False)
    except Exception:  # noqa: BLE001 - discovery is best effort
        found = None
    if found:
        return str(found)
    for cand in _FLATPAK_BROWSERS:
        cand = os.path.expanduser(cand)
        if os.access(cand, os.X_OK):
            return cand
    return None


def _kaleido_major() -> int:
    if _KALEIDO["major"] is None:
        try:
            from importlib.metadata import version
            _KALEIDO["major"] = int(version("kaleido").split(".")[0])
        except Exception:  # noqa: BLE001 - unknown -> legacy behaviour
            _KALEIDO["major"] = 0
    return int(_KALEIDO["major"])


def _ensure_kaleido_server() -> None:
    """kaleido>=1: start the persistent sync server once per process."""
    if _KALEIDO["server"] or _kaleido_major() < 1:
        return
    browser = chrome_path()
    if browser is None:
        raise RuntimeError(
            "PNG export needs Chrome or Chromium (kaleido>=1): install one, "
            "set BROWSER_PATH, or run `kaleido_get_chrome`")
    import warnings

    import kaleido
    # plotly always forwards its kaleido options; with the shared server
    # they are ignored by design, so the per-export warning is noise
    warnings.filterwarnings(
        "ignore", message="The kopts argument is ignored if using a server",
        category=UserWarning)
    try:
        kaleido.start_sync_server(silence_warnings=True, mathjax=False,
                                  path=browser, enable_extensions=False)
        _KALEIDO.update(server=True, browser=browser)
    except Exception:  # noqa: BLE001 - fall back to per-export launch
        _KALEIDO["server"] = False


def stop_kaleido_server() -> None:
    """Close this process's persistent browser (daemon shutdown)."""
    if not _KALEIDO["server"]:
        return
    try:
        import kaleido
        kaleido.stop_sync_server(silence_warnings=True)
    except Exception:  # noqa: BLE001 - best effort at exit
        pass
    _KALEIDO["server"] = False


def _write_image(fig: go.Figure, out: Path, width: int, height: int,
                 scale: int) -> None:
    # forked daemon workers: the daemon's one persistent browser renders
    # (alpha_engine.render_service); None -> render in this process
    from ..render_service import render_png
    png = render_png(fig.to_json(), width, height, scale)
    if png is not None:
        out.write_bytes(png)
        return
    with _EXPORT_LOCK:
        _ensure_kaleido_server()
        fig.write_image(str(out), width=width, height=height, scale=scale)


def render_png_bytes(fig: go.Figure | dict, width: int, height: int,
                     scale: float) -> bytes:
    """PNG bytes of a figure (or its JSON dict) on this process's
    persistent renderer (the shared-renderer side of ``_write_image``)."""
    import plotly.io as pio
    with _EXPORT_LOCK:
        _ensure_kaleido_server()
        return pio.to_image(fig, format="png", width=width, height=height,
                            scale=scale, validate=False)


def figure_digest(fig: go.Figure, *extra) -> str:
    """Short content hash of a figure (+ export params) for file names."""
    h = hashlib.sha256(fig.to_json().encode("utf-8"))
    for x in extra:
        h.update(b"\x00" + str(x).encode("utf-8"))
    return h.hexdigest()[:12]


def unique_png_path(directory: str | Path, stem: str, fig: go.Figure,
                    *extra) -> Path:
    """`<dir>/<stem>-<content hash>.png`: concurrent exports of different
    figures under the same stem never overwrite each other (F18)."""
    return Path(directory) / f"{stem}-{figure_digest(fig, *extra)}.png"


def _stamp_png(fig: go.Figure, out: Path) -> None:
    try:
        # Traceability stamp for downstream gates (report-forge variety
        # check): PNG text chunks naming the trace kinds + page paper.
        # Best-effort — a stamp failure must never fail the export.
        from PIL import Image as _PILImage
        from PIL.PngImagePlugin import PngInfo as _PngInfo
        _img = _PILImage.open(out)
        _meta = _PngInfo()
        for _k, _v in dict(_img.info).items():
            try:
                _meta.add_text(str(_k), str(_v))
            except Exception:
                pass
        _traces = sorted({_trace_kind(t) for t in fig.data})
        _meta.add_text("QuantFlow-Traces", ",".join(_traces))
        try:
            _meta.add_text("QuantFlow-Paper",
                           str(fig.layout.paper_bgcolor or ""))
        except Exception:
            pass
        _img.save(str(out), pnginfo=_meta)
    except Exception:
        pass


# ------------------------------------------------------------------ #
# report assembly
# ------------------------------------------------------------------ #
def reports_dir(cfg: dict | None = None) -> Path:
    d = data_dir(cfg) / "reports"
    d.mkdir(parents=True, exist_ok=True)
    return d


def assemble_report(figs: list[tuple[str, go.Figure]], out_path: Path,
                    title: str, meta: dict | None = None,
                    offline: bool = False,
                    intro: str | None = None) -> Path:
    """Write figures into one self-contained HTML page.

    offline=True inlines the full plotly.js bundle (~3.5 MB) so the file
    renders without internet; default uses the CDN to keep files small.
    intro: optional plain-text paragraph under the header (the report's
    narrative lead-in). A contents list links to each figure.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    meta_html = ""
    if meta:
        meta_html = " · ".join(f"{k}: {v}" for k, v in meta.items())
    parts = [
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        f"<title>{title}</title><style>{PAGE_CSS}</style></head><body>",
        f"<h1>{title}</h1><p class='meta'>alpha_engine · {stamp}"
        + (f" · {meta_html}" if meta_html else "") + "</p>",
    ]
    if intro:
        parts.append(f"<p class='intro'>{html.escape(str(intro))}</p>")
    n = len(figs)
    slugs = ["".join(c if c.isalnum() or c in "-_" else "-"
                     for c in str(name).strip().lower()) or f"fig-{i}"
             for i, (name, _) in enumerate(figs)]
    if n > 1:
        toc = "".join(
            f"<li><a href='#{slug}'>{i + 1}. "
            f"{html.escape(str(name))}</a></li>"
            for i, ((name, _), slug) in enumerate(zip(figs, slugs)))
        parts.append(f"<ul class='toc'>{toc}</ul>")
    for i, ((name, fig), slug) in enumerate(zip(figs, slugs)):
        parts.append(f"<div class='chart'><h2 id='{slug}'>{name}</h2>")
        parts.append(fig.to_html(full_html=False,
                                 include_plotlyjs=("inline" if offline else "cdn")
                                 if i == 0 else False,
                                 config={"displaylogo": False}))
        parts.append("</div>")
    parts.append("</body></html>")
    # temp file + rename: a concurrent reader never sees a partial page
    tmp = out_path.with_name(
        f".{out_path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_text("".join(parts), encoding="utf-8")
        os.replace(tmp, out_path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return out_path
