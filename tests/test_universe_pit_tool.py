"""TDD: universe_members_as_of MCP tool contract.

Point-in-time membership must come from the historical intervals table,
never the current snapshot — ENRNQ (Enron) must be present mid-2001 and
absent after its removal.
"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.localdata

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def _call(as_of):
    import alpha_engine.mcp_server as m

    async def call():
        return await m.mcp.call_tool("universe_members_as_of",
                                     {"as_of": as_of} if as_of else {})
    result = asyncio.run(call())
    return json.loads(result.content[0].text)


def test_members_as_of_historical():
    payload = _call("2001-06-01")
    assert payload["universe"] == "sp500-pit"
    assert payload["n"] > 400
    assert "ENRNQ" in payload["tickers"]
    assert "AAPL" in payload["tickers"]


def test_members_as_of_removed_later():
    payload = _call("2003-06-01")
    assert "ENRNQ" not in payload["tickers"]
