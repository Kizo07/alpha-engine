"""Op registry contract (v2 P2): one generated test over every ``@op``,
plus the dataset ``schema_hash`` invariant.

``test_every_op_contract`` checks, for every registered op: its example
validates against the request model; the MCP tool generated from it has
the op's name, docstring and a signature mirroring the request model; the
daemon's admission class, timeout and cache policy are the registry's;
profiles filter ``tools/list`` and refuse foreign tools. With the frozen
golden snapshot present (``data_golden/``) every non-write example is then
run through the MCP surface on a reflink clone and its answer validated
against the op's response model, and each historical error rendering
(plain string, PIT JSON, raised contract error) is checked to carry
``_meta.alpha_engine.error_kind`` with its text unchanged.
"""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _call(mcp, name: str, args: dict):
    from fastmcp import Client

    async def go():
        async with Client(mcp) as c:
            return await c.call_tool_mcp(name=name, arguments=args)
    return asyncio.run(go())


def _list(mcp):
    from fastmcp import Client

    async def go():
        async with Client(mcp) as c:
            return await c.list_tools_mcp()
    return asyncio.run(go()).tools


def _kind(res) -> str | None:
    meta = getattr(res, "meta", None) or {}
    return (meta.get("alpha_engine") or {}).get("error_kind")


def test_every_op_contract(monkeypatch):
    from alpha_engine import daemon, mcp_server
    from alpha_engine.core import registry
    from alpha_engine.core.ontology import PROFILES, ErrorKind
    from alpha_engine.ops.mcp import run_text
    from alpha_engine.result_cache import ResultCache

    monkeypatch.setenv("ALPHA_ENGINE_OPS_LOG", "off")
    monkeypatch.delenv("ALPHA_ENGINE_PROFILE", raising=False)
    specs = registry.all_ops()
    tools = {t.name: t for t in _list(mcp_server.mcp)}
    assert sorted(tools) == sorted(s.name for s in specs)
    conf = daemon.daemon_config({"daemon": {}})
    for spec in specs:
        # request model <-> example <-> generated tool schema
        spec.request.model_validate(spec.example)
        tool = tools[spec.name]
        assert tool.description, spec.name
        props = tool.input_schema.get("properties", {})
        assert list(props) == list(spec.request.model_fields), spec.name
        assert sorted(tool.input_schema.get("required", [])) == sorted(
            n for n, f in spec.request.model_fields.items()
            if f.is_required()), spec.name
        assert spec.profiles and spec.profiles <= set(PROFILES), spec.name
        # daemon admission / cache policy come from the registry
        assert daemon.tool_class(spec.name) == spec.cost
        assert daemon.tool_timeout(spec.name, conf) == spec.timeout(
            conf["timeouts_s"])
        assert ResultCache.cacheable(spec.name) == (
            spec.cacheable and spec.cost != "write")
        if spec.cost == "write":
            assert spec.profiles == {"admin"}, spec.name
    assert registry.write_ops() == {"refresh_data"}

    # declared `pit` policies are enforced by the adapter at runtime (P3)
    from alpha_engine.core.ontology import OpError
    mom = registry.get("run_momentum_backtest")
    pit_req = mom.request.model_validate({})
    snap_req = mom.request.model_validate({"universe_basis": "snapshot"})
    ok = json.dumps({"metrics": {}, "universe_basis": "sp500-pit"})
    assert registry.enforce_pit(mom, pit_req, ok) == ok
    for req, text in ((pit_req, {"universe_basis": "snapshot-fallback"}),
                      (pit_req, {"metrics": {}}),          # unstamped
                      (snap_req, {"universe_basis": "sp500-pit"})):
        with pytest.raises(OpError) as ei:
            registry.enforce_pit(mom, req, json.dumps(text))
        assert ei.value.kind is ErrorKind.INTERNAL
    roster = registry.get("universe_members_as_of")
    fixed = json.loads(registry.enforce_pit(
        roster, roster.request.model_validate({}),
        json.dumps({"universe_basis": "snapshot-fallback", "n": 1})))
    assert fixed["warning"] == registry.FALLBACK_WARNING

    # profiles: research hides write ops and refuses them as unknown
    monkeypatch.setenv("ALPHA_ENGINE_PROFILE", "research")
    listed = {t.name for t in _list(mcp_server.mcp)}
    assert listed == set(registry.names("research"))
    assert "refresh_data" not in listed and "describe" in listed
    res = _call(mcp_server.mcp, "refresh_data", {"symbols": "AAPL"})
    assert res.is_error and "Unknown tool" in res.content[0].text
    monkeypatch.delenv("ALPHA_ENGINE_PROFILE")

    from golden import harness
    if not harness.golden_snapshot_ready():
        pytest.skip("data_golden/ not frozen: example execution skipped")
    ws = harness.Workspace("contract")
    try:
        ws.reset()
        for spec in specs:
            if spec.cost == "write":
                continue
            res = _call(mcp_server.mcp, spec.name, spec.example)
            text = res.content[0].text
            assert not res.is_error and _kind(res) is None, (spec.name, text)
            registry.validate_response(spec, text)
            prov = res.meta["alpha_engine"]["provenance"]   # KB projection
            assert prov["op"] == spec.name and prov["snapshot_id"], spec.name
        # every historical error shape keeps its text and gains a kind
        cases = [
            ("get_price_history", {"symbol": "NOPE"}, ErrorKind.NOT_FOUND,
             False),
            ("run_momentum_backtest", {"start": "1980-01-02"},
             ErrorKind.PIT_UNCOVERED, False),
            ("causal_test", {"episode_id": "e", "targets": ["AAPL"]},
             ErrorKind.CONTRACT_VIOLATION, True),
            ("get_latest_quotes", {"symbols": 1}, ErrorKind.INVALID_PARAM,
             True),
        ]
        for name, args, kind, raised in cases:
            res = _call(mcp_server.mcp, name, args)
            assert bool(res.is_error) == raised, name
            assert _kind(res) == kind.value, (name, res)
            if not raised:
                spec = registry.get(name)
                assert res.content[0].text == run_text(spec, args)
                if kind is ErrorKind.PIT_UNCOVERED:
                    doc = json.loads(res.content[0].text)
                    assert doc["pit_available"] is False
            elif name == "causal_test":
                assert res.content[0].text.startswith(
                    "Error calling tool 'causal_test': need >= 2")
    finally:
        ws.close()


def test_dataset_schema_hashes_unchanged():
    """Every dataset spec's ``schema_hash`` equals its P0 value (the KB /
    manifest contract); a deliberate schema change must update the
    fixture together with the spec version."""
    from alpha_engine.dataset_manifest import schema_hash
    from alpha_engine.datasets import load_dataset_specs

    expected = json.loads((ROOT / "tests" / "schema_hashes_p0.json")
                          .read_text())
    actual = {n: schema_hash(s) for n, s in load_dataset_specs().items()}
    assert actual == expected
