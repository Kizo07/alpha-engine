"""TDD: cross_section tool contract tests.

cross_section_returns must:
- return a JSON object (string) with as_of, universe size, per-ticker 1d returns
- support an explicit `date` (default = latest common date)
- fail soft (error key) when the store is empty
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.localdata

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def test_cross_section_returns_contract():
    import asyncio

    import alpha_engine.mcp_server as m

    async def call():
        return await m.mcp.call_tool("cross_section_returns", {"days": 1})

    result = asyncio.run(call())
    text = result.content[0].text
    payload = json.loads(text)

    assert "as_of" in payload
    assert payload["as_of"] >= "2026-08-28"  # latest date in the store; grows with refreshes
    assert payload["n_stocks"] > 400
    assert len(payload["returns"]) == payload["n_stocks"]
    r0 = payload["returns"][0]
    assert {"ticker", "ret_1d"} <= set(r0)
    assert isinstance(r0["ret_1d"], float)
    assert "gini" in payload  # freebie stat the tool computes


def test_cross_section_returns_specific_date():
    import asyncio

    import alpha_engine.mcp_server as m

    async def call():
        return await m.mcp.call_tool(
            "cross_section_returns", {"days": 1, "date": "2026-08-27"})

    result = asyncio.run(call())
    payload = json.loads(result.content[0].text)
    assert payload["as_of"] == "2026-08-27"
    assert payload["n_stocks"] > 400
