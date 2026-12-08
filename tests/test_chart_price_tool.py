"""TDD: chart_price — the most-requested exhibit (price line/candles
+ volume + RSI) as a light single-PNG tool. render_report single_name
covers this inside a full HTML tearsheet; agents reaching for quick
price charts defaulted to bars/chart_bars instead, hence 12 bar calls
in the 2026-09-13 v6 run."""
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


def test_chart_price_line_png():
    from PIL import Image

    payload = json.loads(_call("chart_price", {"symbol": "AAPL",
                                               "start": "2024-01-01",
                                               "end": "2024-12-31"}))
    assert payload["symbol"] == "AAPL"
    assert payload["style"] == "line"
    assert payload["rows"] > 200
    p = Path(payload["path"])
    assert p.exists() and p.stat().st_size > 20000
    assert Image.open(p).info.get("QuantFlow-Traces")
    p.unlink()


def test_chart_price_candles_png():
    payload = json.loads(_call("chart_price", {"symbol": "AAPL",
                                               "start": "2024-06-01",
                                               "end": "2024-06-30",
                                               "style": "candles"}))
    assert payload["style"] == "candles"
    assert Path(payload["path"]).exists()
    Path(payload["path"]).unlink()


def test_chart_price_rejects_bad_style():
    assert "line|candles" in _call("chart_price", {"symbol": "AAPL",
                                                   "style": "3d-pie"})


def test_chart_price_unknown_symbol_reports_no_data():
    assert "No local data" in _call("chart_price",
                                    {"symbol": "ZZZ_NOT_A_TICKER"})
