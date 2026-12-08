"""TDD: granular chart builders over MCP so agents never hand-roll
matplotlib for flagship exhibits (2026-09-13: 5 unthemed matplotlib
PNGs landed in a report instead).

chart_bars: JSON-driven sorted bars (betas, levels, scenarios).
chart_fundamentals: server-side LSE statement bars for one symbol.
chart_fan: bear/base/bull projection fan from JSON arrays.
All exports go through viz.save_figure (theme + provenance stamp).
"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.localdata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _call(tool, args):
    import alpha_engine.mcp_server as m

    async def call():
        return await m.mcp.call_tool(tool, args)

    return asyncio.run(call()).content[0].text


def _assert_stamped_png(payload, key="path"):
    from PIL import Image

    p = Path(payload[key])
    assert p.exists() and p.suffix == ".png" and p.stat().st_size > 15000
    assert Image.open(p).info.get("QuantFlow-Traces"), \
        "PNG lacks the engine provenance stamp"


def test_chart_bars_sorted_bars():
    payload = json.loads(_call("chart_bars", {
        "title": "Factor betas", "labels": ["mkt", "hml", "smb"],
        "values": [1.12, -0.32, -0.14]}))
    assert payload["bars"] == 3
    _assert_stamped_png(payload)


def test_chart_bars_rejects_mismatched_lengths():
    """A labels/values length mismatch raises (2026-09: Exhibit 1
    shipped 21 bars against 11 ticker labels — a returned string is
    too easy for agents to ignore, so the tool raises instead)."""
    from fastmcp.exceptions import ToolError

    with pytest.raises(ToolError, match="equal length"):
        _call("chart_bars",
              {"title": "x", "labels": ["a"], "values": [1.0, 2.0]})
    with pytest.raises(ToolError, match="1 labels, 2 values"):
        _call("chart_bars",
              {"title": "x", "labels": ["a"], "values": [1.0, 2.0]})


def test_chart_bars_mismatch_raises_direct_call():
    import alpha_engine.mcp_server as m

    with pytest.raises(ValueError, match="equal length"):
        m.chart_bars("x", ["a", "b"], [1.0])
    with pytest.raises(ValueError, match="2 labels, 1 values"):
        m.chart_bars("x", ["a", "b"], [1.0])


def test_chart_bars_rejects_duplicate_labels():
    """Duplicate labels raise naming the repeats (2026-09: the mapping
    was a dict comprehension, so dupes silently collapsed to one bar
    with last-value-wins — fail fast like the length mismatch)."""
    from fastmcp.exceptions import ToolError

    with pytest.raises(ToolError, match="duplicate labels"):
        _call("chart_bars",
              {"title": "x", "labels": ["a", "a", "b"],
               "values": [1.0, 2.0, 3.0]})
    with pytest.raises(ToolError, match="duplicate labels: a"):
        _call("chart_bars",
              {"title": "x", "labels": ["a", "a", "b"],
               "values": [1.0, 2.0, 3.0]})


def test_chart_bars_duplicates_raise_direct_call():
    import alpha_engine.mcp_server as m

    with pytest.raises(ValueError, match="must be unique"):
        m.chart_bars("x", ["a", "a", "b"], [1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="duplicate labels: a, b"):
        m.chart_bars("x", ["a", "b", "a", "b"], [1.0, 2.0, 3.0, 4.0])


def test_chart_fundamentals_aapl():
    payload = json.loads(_call("chart_fundamentals", {"symbol": "AAPL"}))
    assert payload["symbol"] == "AAPL"
    assert payload["metrics"], "expected statement metrics"
    _assert_stamped_png(payload)


def test_chart_fan_bear_base_bull():
    payload = json.loads(_call("chart_fan", {
        "title": "Scenario fan",
        "labels": ["2026", "2027"],
        "bear": [332.0, 265.0], "base": [332.0, 390.0],
        "bull": [332.0, 420.0]}))
    assert payload["paths"] == 3
    _assert_stamped_png(payload)


def test_chart_export_survives_missing_tmpdir(monkeypatch, tmp_path):
    """Chromium (kaleido) dies when TMPDIR does not exist — the harness
    points it at a per-thread workspace dir that may not exist yet
    (2026-09-13: every builder failed in-harness, agent fell back to
    matplotlib). Export must ensure the dir first.

    Runs in a subprocess: a fresh server process with TMPDIR missing
    from the start, exactly the harness-spawn shape (in-process, the
    browser singleton opened by earlier tests would mask it).

    NOTE: the missing dir is deliberately LONG (>50 chars): harness
    thread-workspace tmp dirs break Chromium's ~108-char singleton
    socket path, and the export must survive that too (short stable
    tmp swap). A short path would pass for the wrong reason.
    """
    import json
    import os
    import shutil
    import subprocess
    import sys
    import textwrap

    missing = (f"/tmp/lse-chart-tmp-{os.getpid()}-with-a-deliberately-"
                 "long-suffix-to-trip-chrome-sockets")
    assert not os.path.exists(missing)
    env = dict(os.environ, TMPDIR=missing,
               PATH=str(ROOT / ".venv" / "bin") + ":"
                    + os.environ.get("PATH", ""),
               ALPHA_ENGINE_SRC=str(ROOT / "src"))
    driver = tmp_path / "chart_driver.py"
    driver.write_text(textwrap.dedent("""\
        import asyncio
        import os
        import sys
        sys.path.insert(0, os.environ["ALPHA_ENGINE_SRC"])
        import alpha_engine.mcp_server as m
        from fastmcp import Client


        async def go():
            async with Client(m.mcp) as c:
                r = await c.call_tool('chart_bars', {
                    'title': 'T', 'labels': ['a', 'b'],
                    'values': [1.0, 2.0]})
                print(r.content[0].text)


        asyncio.run(go())
        """))
    try:
        proc = subprocess.run([sys.executable, str(driver)],
                              capture_output=True, text=True, env=env,
                              timeout=300)
        assert proc.returncode == 0, proc.stderr[-1500:]
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
    finally:
        shutil.rmtree(missing, ignore_errors=True)
    _assert_stamped_png(payload)
    Path(payload["path"]).unlink()


def test_chart_fundamentals_unknown_symbol_reports_no_data():
    assert "No LSE data" in _call("chart_fundamentals",
                                  {"symbol": "ZZZ_NOT_A_TICKER"})


def test_concurrent_chart_exports_all_succeed():
    """Parallel exports must not race Chromium launches (2026-09-13:
    five concurrent builder calls in-harness all died with 'browser
    seemed to close immediately'; exports serialize process-wide)."""
    import threading

    results, errors = [], []

    def one(i):
        try:
            payload = json.loads(_call("chart_bars", {
                "title": f"Race {i}", "labels": ["a", "b"],
                "values": [float(i), float(i + 1)]}))
            results.append(payload["path"])
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=one, args=(i,)) for i in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=600)
        assert not t.is_alive()
    assert not errors, errors
    assert len(results) == 3
    for p in results:
        assert Path(p).exists()
        Path(p).unlink()
