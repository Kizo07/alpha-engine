"""ops.jsonl: one line per MCP tool call, never breaking the call."""
import asyncio
import json

from fastmcp import Client


def _calls(server):
    async def go():
        async with Client(server) as c:
            ok = await asyncio.gather(*[
                c.call_tool_mcp(name="get_factor_history",
                                arguments={"factors": " , "})
                for _ in range(5)])
            bad = await c.call_tool_mcp(name="get_latest_quotes",
                                        arguments={"symbols": 5})
            return ok, bad
    return asyncio.run(go())


def test_ops_log_lines_and_failure_isolation(tmp_path, monkeypatch):
    from alpha_engine.mcp_server import mcp

    log = tmp_path / "ops.jsonl"
    monkeypatch.setenv("ALPHA_ENGINE_OPS_LOG", str(log))
    ok, bad = _calls(mcp)
    assert all(not r.is_error for r in ok) and bad.is_error
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(rows) == 6
    assert {r["tool"] for r in rows} == {"get_factor_history",
                                         "get_latest_quotes"}
    assert len({r["params_hash"] for r in rows
                if r["tool"] == "get_factor_history"}) == 1
    failed = [r for r in rows if not r["ok"]]
    assert len(failed) == 1 and failed[0]["error_kind"]
    assert all(r["duration_ms"] >= 0 and r["maxrss_mb"] > 0 and r["pid"]
               for r in rows)

    # an unwritable log location must not affect tool results
    monkeypatch.setenv("ALPHA_ENGINE_OPS_LOG", str(tmp_path))  # a directory
    ok2, _ = _calls(mcp)
    assert [r.content[0].text for r in ok2] == [r.content[0].text for r in ok]
